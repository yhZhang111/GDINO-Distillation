import torch
import torch.nn as nn
from groundingdino.models.registry import MODULE_BUILD_FUNCS
from .biattention import BiAttentionBlock

class BiAttentionEncoder(nn.Module):
    """pile up bi-attention blocks"""
    def __init__(
        self,
        v_dim,
        l_dim,
        embed_dim,
        num_heads,
        num_layers,
        mlp_ratio=4.0,
        dropout=0.1,
        drop_path=0.0,
        init_values=1e-4
    ):
        super().__init__()
        self.v_dim = v_dim
        self.l_dim = l_dim
        self.num_layers = num_layers
        self.layers = nn.ModuleList()

        # stochastic depth decay rule ??
        dpr = [x.item() for x in torch.linspace(0, drop_path, num_layers)]

        for i in range(num_layers):
            self.layers.append(
                BiAttentionBlock(
                    v_dim=v_dim,
                    l_dim=l_dim,
                    embed_dim=embed_dim,
                    num_heads=num_heads,
                    mlp_ratio=mlp_ratio,
                    dropout=dropout,
                    drop_path=dpr[i],
                    init_values=init_values
                )
            )

        self._reset_parameters()

    def _reset_parameters(self):
        pass # 目前使用子模块自己的初始化

    def forward(self, v, l, attention_mask_v=None, attention_mask_l=None):
        for layer in self.layers:
            v, l = layer(v,l, attention_mask_v, attention_mask_l)
        return v,l

@MODULE_BUILD_FUNCS.registe_with_name(module_name='student_fusion_biattention')
def build_student_fusion_biattention(args):
    hidden_dim = getattr(args, 'hidden_dim', 256)
    text_dim = getattr(args, 'text_dim', hidden_dim)
    nhead = getattr(args, 'nheads', 8)
    num_fusion_layers = getattr(args, 'num_fusion_layers', 3)
    dropout = getattr(args, 'dropout', 0.1)
    dim_ffn = getattr(args, 'dim_ffn', 1024)
    mlp_ratio = dim_ffn / hidden_dim
    drop_path = getattr(args, 'drop_path', 0.1)

    model = BiAttentionEncoder(
        v_dim=hidden_dim,
        l_dim=text_dim,
        embed_dim=hidden_dim,
        num_layers=num_fusion_layers,
        num_heads=nhead,
        mlp_ratio=mlp_ratio,
        dropout=dropout,
        drop_path=drop_path
    )

    return model