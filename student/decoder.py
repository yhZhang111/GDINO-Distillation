import torch
import torch.nn as nn
import torch.nn.functional as F
from groundingdino.models.registry import MODULE_BUILD_FUNCS
from groundingdino.models.GroundingDINO.utils import _get_clones

class StudentDecoderLayer(nn.Module):
    """standard transformer decoder with pre-norm"""
    def __init__(
        self, 
        d_model, 
        nhead, 
        dim_feedforward=2048, 
        dropout=0.1, 
        activation="relu",
        normalize_before=True
    ):
        super().__init__()
        self.d_model = d_model
        self.normalize_before = normalize_before

        # self attn
        self.self_attn = nn.MultiheadAttention(d_model, nhead, dropout, batch_first=True)
        self.dropout1 = nn.Dropout(dropout)
        self.norm1 = nn.LayerNorm(d_model)

        # cross attention
        self.cross_attn = nn.MultiheadAttention(d_model, nhead, dropout, batch_first=True)
        self.dropout2 = nn.Dropout(dropout)
        self.norm2 = nn.LayerNorm(d_model)

        # FFN
        self.linear1 = nn.Linear(d_model, dim_feedforward)
        self.activation = self._get_activation_fn(activation)
        self.dropout3 = nn.Dropout(dropout)
        self.linear2 = nn.Linear(dim_feedforward, d_model)
        self.dropout4 = nn.Dropout(dropout)
        self.norm3 = nn.LayerNorm(d_model)

    def _get_activation_fn(self, activation):
        if activation =='relu':
            return F.relu
        elif activation =='gelu':
            return F.gelu
        elif activation =='glu':
            return F.glu
        raise RuntimeError(f"activation {activation} not supported")
    
    def with_pos_embed(self, tensor, pos):
        return tensor if pos is None else tensor + pos
    
    def forward(
        self, 
        tgt, 
        memory,
        tgt_mask=None,
        memory_mask=None,
        tgt_key_padding_mask=None,
        memory_key_padding_mask=None,
        query_pos=None,
        pos=None
    ):
        """
            tgt: [Batch, Num_Queries, Dim]
            memory: [Batch, Seq_Len, Dim] (Fused Image Features)
            query_pos: [Batch, Num_Queries, Dim] (Query Positional Encoding)
            pos: [Batch, Seq_Len, Dim] (Image Positional Encoding)
        """
        #  query self attn
        tgt2 = self.norm1(tgt)
        q=k=self.with_pos_embed(tgt2, query_pos)
        tgt2, _ = self.self_attn(
            query=q,
            key=k,
            value=tgt2,
            attn_mask=tgt_mask,
            key_padding_mask=tgt_key_padding_mask
            # key_padding_mask=None
        ) #nn.MultiheadAttention True表示padding(无效的)
        tgt = tgt + self.dropout1(tgt2)

        # cross attn
        tgt2 = self.norm2(tgt)
        q = self.with_pos_embed(tgt2, query_pos)
        k = self.with_pos_embed(memory, pos)
        tgt2, _ = self.cross_attn(
            query = q,
            key=k,
            value=memory,
            attn_mask=memory_mask,
            key_padding_mask=memory_key_padding_mask
        )
        tgt = tgt + self.dropout2(tgt2)

        # FFN
        tgt2 = self.norm3(tgt)
        tgt2 = self.linear2(self.dropout3(self.activation(self.linear1(tgt2))))
        tgt = tgt + self.dropout4(tgt2)

        return tgt
    
class StudentDecoder(nn.Module):
    def __init__(self, decoder_layer, num_layers, norm=None, return_intermediate=True):
        super().__init__()
        self.layers = _get_clones(decoder_layer, num_layers) # ModuleList
        self.num_layers = num_layers
        self.norm = norm
        self.return_intermediate = return_intermediate

    def forward(
            self, 
            tgt, 
            memory,
            tgt_mask=None,
            memory_mask=None,
            tgt_key_padding_mask=None,
            memory_key_padding_mask=None,
            query_pos=None,
            pos=None
    ):
        output = tgt
        intermediate = []

        for layer in self.layers:
            output = layer(
                output, 
                memory, 
                tgt_mask = tgt_mask,
                memory_mask=memory_mask,
                tgt_key_padding_mask=tgt_key_padding_mask,
                memory_key_padding_mask = memory_key_padding_mask,
                query_pos=query_pos,
                pos=pos
            )
            if self.return_intermediate:
                if self.norm is not None:
                    intermediate.append(self.norm(output))
                else:
                    intermediate.append(output)
        if self.norm is not None:
            output = self.norm(output)
        
        if self.return_intermediate:
            return torch.stack(intermediate)
        
        return output.unsqueeze(0)
    
@MODULE_BUILD_FUNCS.registe_with_name(module_name='student_decoder')
def build_student_decoder(args):
    hidden_dim = getattr(args, 'hidden_dim', 256)
    nheads = getattr(args, 'nheads', 8)
    dim_feedforward = getattr(args, 'dim_feedforward', 2048)
    dropout = getattr(args, 'dropout', 0.1)
    activation = getattr(args, 'transformer_activation', 'relu')
    num_decoder_layers = getattr(args, 'num_decoder_layers', 3) # 默认3层
    pre_norm = getattr(args, 'pre_norm', True)

    decoder_layer = StudentDecoderLayer(
        d_model=hidden_dim,
        nhead=nheads,
        dim_feedforward=dim_feedforward,
        dropout=dropout,
        activation=activation,
        normalize_before=pre_norm
    )

    decoder_norm = nn.LayerNorm(hidden_dim) if pre_norm else None

    decoder = StudentDecoder(
        decoder_layer=decoder_layer,
        num_layers=num_decoder_layers,
        norm=decoder_norm,
        return_intermediate=True
    )
    
    return decoder