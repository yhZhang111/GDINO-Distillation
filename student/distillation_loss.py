import torch
import torch.nn as nn
import torch.nn.functional as F
from groundingdino.util.box_ops import box_cxcywh_to_xyxy, generalized_box_iou

class DistillationLoss(nn.Module):
    def __init__(
        self, 
        weight_fusion=0.0,
        weight_decoder=0.0,
        weight_logits=0.0,
        weight_boxes=0.0,
        temperature=2.0,
        box_score_thresh=0.5,
    ):
        super().__init__()
        """
        args:
            weight_fusion: fusion层蒸馏权重
            weight_decoder: decoder隐状态蒸馏权重
            weight_logits
            weight_boxes
            temperature: KL temperature
            box_score_thresh: box蒸馏的置信度
        """
        self.weight_fusion = weight_fusion
        self.weight_decoder = weight_decoder
        self.weight_logits = weight_logits
        self.weight_boxes = weight_boxes
        self.temperature = temperature
        self.box_score_thresh = box_score_thresh

    def forward(self, student_outputs, teacher_outputs, fusion_mask=None):
        """
        Args:
            student_outputs (dict): Student 模型的输出字典
            teacher_outputs (dict): Teacher 模型的输出字典
            fusion_mask (Tensor, optional): [Batch, Len] (1=Valid, 0=Padding), 用于 Fusion Loss
        
        Returns:
            losses (dict): 包含各个分项 Loss 的字典
        """
        losses = {}

        # 1. fusion layer loss
        if self.weight_fusion >0:
            # batch, len, dim
            s_feat = student_outputs['fusion_output_v']
            t_feat = teacher_outputs['fusion_output_v'] # teacher在distillation中不更新

            if fusion_mask is not None:
                # batch,len --> batch,len,dim
                mask_expanded = fusion_mask.unsqueeze(-1).expand_as(s_feat)
                # MSE (since padding, use sum not mean for stable)
                mse_loss = F.mse_loss(s_feat, t_feat, reduction='none') # reduction 使用none，不会改变形状
                # print(f'mse_loss shape: {mse_loss.shape}')

                # mask
                loss_fusion = (mse_loss * mask_expanded).sum() / (mask_expanded.sum() + 1e-6)
            else:
                loss_fusion = F.mse_loss(s_feat, t_feat)

            losses['loss_distill_fusion'] = loss_fusion * self.weight_fusion

        # 2.decoder layer loss
        if self.weight_decoder>0:
            # n_layers, bs, n_queries, dim
            s_hs = student_outputs['decoder_hidden_states']
            t_hs = teacher_outputs['decoder_hidden_states'].detach()

            # assume the feature is aligned
            if s_hs.shape[0] != t_hs.shape[0]:
                # 层数不统一时，取teacher中的后面层次
                t_hs = t_hs[-s_hs.shape[0]:]

            loss_decoder = F.mse_loss(s_hs, t_hs)
            losses['loss_distill_decoder'] = loss_decoder * self.weight_decoder

        # 3. prediction loss (logit and boxes)
        if self.weight_logits>0 or self.weight_boxes>0:
            s_logits = student_outputs['pred_logits']
            s_boxes = student_outputs['pred_boxes']
            t_logits = teacher_outputs['pred_logits'].detach()
            t_boxes = teacher_outputs['pred_boxes'].detach()

            # 1) logits distillation using KL divergence
            if self.weight_logits>0:
                # bs, n_queries, n_class
                s_log_probs = F.log_softmax(s_logits / self.temperature, dim = -1)
                t_probs = F.softmax(t_logits / self.temperature, dim=-1)
                loss_kl = F.kl_div(s_log_probs, t_probs, reduction='batchmean')

                # using T^2 to keep the grad the same
                losses['loss_distill_logits'] = loss_kl * (self.temperature **2) * self.weight_logits
            # 2) box distillation using L1+GIoU
            if self.weight_boxes > 0:
                t_scores = t_logits.sigmoid().max(dim=-1)[0]
                # print(f't_logits shape: {t_logits.shape}')
                # print(f't_scores shape: {t_scores.shape}')

                # get mask
                fg_mask = t_scores > self.box_score_thresh
                # print(fg_mask.shape)
                num_fg = fg_mask.sum()
                if num_fg>0:
                    # print(f's_boxes shape: {s_boxes.shape}')
                    # print(f't_boxes shape: {t_boxes.shape}')
                    s_boxes_fg = s_boxes[fg_mask] # 被索引的维度会展平，未被索引的维度会保留
                    t_boxes_fg = t_boxes[fg_mask]
                    # print(f's_boxes_fg shape: {s_boxes_fg.shape}')
                    # print(f't_boxes_fg shape: {t_boxes_fg.shape}')

                    # L1 loss
                    loss_l1 = F.l1_loss(s_boxes_fg, t_boxes_fg, reduction='mean')
                    # GIoU loss
                    s_xyxy = box_cxcywh_to_xyxy(s_boxes_fg)
                    t_xyxy = box_cxcywh_to_xyxy(t_boxes_fg)
                    loss_giou = 1-torch.diag(generalized_box_iou(s_xyxy, t_xyxy))
                    loss_giou = loss_giou.mean()

                    losses['loss_distill_boxes'] = (loss_l1 + loss_giou) * self.weight_boxes
                else:
                    losses['loss_distill_boxes'] = s_boxes.sum() * 0
        
        return losses