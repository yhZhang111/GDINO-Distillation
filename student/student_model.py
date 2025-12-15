import torch
import torch.nn as nn
import torch.nn.functional as F

from groundingdino.util.misc import (
    NestedTensor,
    nested_tensor_from_tensor_list,
    inverse_sigmoid
)
from groundingdino.models.registry import MODULE_BUILD_FUNCS

from .backbone import build_student_vision_backbone, build_student_text_backbone
from .fusion_BiAttention import build_student_fusion_biattention
from .decoder import build_student_decoder

class MLP(nn.Module):
    def __init__(self, input_dim, hidden_dim, output_dim, num_layers):
        super().__init__()
        self.num_layers = num_layers
        h = [hidden_dim]*(num_layers-1)
        self.layers = nn.ModuleList(
            nn.Linear(n,k) for n,k in zip([input_dim]+h, h+[output_dim])
        )

    def forward(self, x):
        for i, layer in enumerate(self.layers):
            x = F.relu(layer(x)) if i<self.num_layers -1 else layer(x)
        return x
    
class StudentModel(nn.Module):
    def __init__(
        self,
        backbone,
        text_backbone,
        fusion_module,
        decoder,
        num_queries,
        hidden_dim,
        text_input_dim=768,
        aux_loss=False,
    ):
        super().__init__()
        self.backbone = backbone
        self.text_backbone = text_backbone
        self.fusion_module = fusion_module
        self.decoder = decoder

        self.num_queries = num_queries
        self.hidden_dim = hidden_dim
        self.aux_loss = aux_loss

        # object query
        self.query_embed = nn.Embedding(num_queries, hidden_dim)

        # projection layers, 这里假设backbone已经完成
        self.text_proj = nn.Linear(text_input_dim, hidden_dim)

        # prediction heads
        self.class_embed = nn.Linear(hidden_dim, hidden_dim)
        self.box_head = MLP(hidden_dim, hidden_dim, 4, 3)

        # params init
        self.class_embed.bias.data = torch.ones(hidden_dim) * -4.6 # 类似focal loss的技巧(???)
        nn.init.constant_(self.box_head.layers[-1].weight.data, 0)
        nn.init.constant_(self.box_head.layers[-1].bias.data, 0)

        nn.init.xavier_uniform_(self.text_proj.weight)
        nn.init.constant_(self.text_proj.bias, 0)

    def forward(self, samples: NestedTensor, input_ids, attention_mask, token_type_ids=None, targets=None):
        """
        Args:
            samples: NestedTensor [Batch, 3, H, W] (Images)
            input_ids: [Batch, Seq_Len] (BERT Token IDs)
            attention_mask: [Batch, Seq_Len] (BERT Mask)
            targets: (Optional) Ground Truth for training (not used in forward logic generally)
        Returns:
            out: Dict containing:
                 - 'pred_logits': [Batch, Num_Queries, Num_Classes]
                 - 'pred_boxes': [Batch, Num_Queries, 4]
                 - 'fusion_features': [Batch, H*W, Dim] (distillation)
                 - 'decoder_hidden_states': [Num_Layers, Batch, Num_Queries, Dim] (distillation)
        """

        features, pos = self.backbone(samples)
        src_nested = features[-1] # select the deepest feature
        src, mask = src_nested.decompose()

        # flatten
        bs, c, h, w = src.shape
        src = src.flatten(2).permute(0,2,1) # bs, c, w*h
        mask_flatten = mask.flatten(1) # bs, w*h 

        fusion_key_padding_mask = ~mask_flatten 
        pos_embed = pos[2].flatten(2).permute(0,2,1) #形状和src是一样的

        text_features = self.text_backbone(input_ids, attention_mask, token_type_ids)
        text_features = self.text_proj(text_features)

        src_fused, text_fused = self.fusion_module(
            v = src + pos_embed,
            l = text_features,
            attention_mask_v=fusion_key_padding_mask,
            attention_mask_l=attention_mask.bool() # BERT mask (1=Valid)
        )

        query_embed = self.query_embed.weight.unsqueeze(0).repeat(bs, 1, 1) # bs n_query, C
        # hs:[n_layers, B, n_query, c]
        hs = self.decoder(
            tgt = query_embed,
            memory = src_fused,
            memory_key_padding_mask = mask_flatten,
            tgt_key_padding_mask=None,
            pos=pos_embed
        )

        output_class = []
        output_box = []

        # 对decoder的每一层输出都计算预测
        for layer_out in hs:
            layer_coord = self.box_head(layer_out).sigmoid()
            output_box.append(layer_coord)

            # class prediction is contrastive
            layer_class = torch.einsum('bqc,btc->bqt', self.class_embed(layer_out), text_fused)
            output_class.append(layer_class)

        output_class = torch.stack(output_class)
        output_box = torch.stack(output_box)

        out = {
            'pred_logits': output_class[-1], # Final Layer
            'pred_boxes': output_box[-1],  # Final Layer
            # --- Auxiliary Outputs for Distillation ---
            'fusion_output_v': src_fused,     # 图像融合特征 (对应 hook: encoder output)
            'fusion_output_l': text_fused,    # 文本融合特征
            'decoder_hidden_states': hs,      # 所有层 Decoder 隐状态 (对应 hook: decoder hs)
            'all_logits': output_class,      # 所有层 Logits (用于层间蒸馏)
            'all_boxes': output_box,        # 所有层 Boxes
            'fusion_mask': fusion_key_padding_mask
        }

        if self.aux_loss:
            out['aux_outputs'] = self._set_aux_loss(output_class, output_box)

        return out
    
    @torch.jit.unused
    def _set_aux_loss(self, output_class, output_box):
        # 打包除最后一层外的所有层输出，用于 DETR 风格的 Loss 计算
        return [
            {'pred_logits': a, 'pred_boxes': b}
            for a, b in zip(output_class[:-1], output_box[:-1])
        ]
    
@MODULE_BUILD_FUNCS.registe_with_name(module_name='student_model')
def build_student_model(args):
    backbone = build_student_vision_backbone(args)
    text_backbone = build_student_text_backbone(args)
    fusion_module = build_student_fusion_biattention(args)
    decoder = build_student_decoder(args)

    text_dim = getattr(args, 'text_input_dim', 768)

    model = StudentModel(
        backbone=backbone,
        text_backbone=text_backbone,
        fusion_module=fusion_module,
        decoder=decoder,
        num_queries=getattr(args, 'num_queries', 900),
        hidden_dim=getattr(args, 'hidden_dim', 256),
        text_input_dim=text_dim,
        aux_loss=True
    )

    return model