from typing import Optional, List, Dict, Any

import torch
import torch.nn as nn
import torch.nn.functional as F

class FusionBlock(nn.Module):
    """
    It applies self-attention over the concatenated sequence
    (image tokens + text tokens), followed by a feed-forward network.

    Args:
        d_model: hidden size of tokens
        nhead: number of attention heads
        dim_feedforward: hidden size of FFN
        dropout: dropout rate
        norm_first: if True, use Pre-LN; else Post-LN
    """
    def __init__(
        self,
        d_model:int,
        nhead:int=8,
        dim_feedforward: int=2048,
        dropout: float=0.1,
        norm_first: bool = True,       
    ):
        super().__init__()
        self.self_attn = nn.MultiheadAttention(
            embed_dim=d_model,
            num_heads=nhead,
            dropout=dropout,
            batch_first=True, # [B,N,C]
        )

        #FFN
        self.linear1 = nn.Linear(d_model, dim_feedforward)
        self.dropout = nn.Dropout(dropout)
        self.linear2 = nn.Linear(dim_feedforward, d_model)
        
        # Layernorm
        self.norm1 = nn.LayerNorm(d_model)
        self.norm2 = nn.LayerNorm(d_model)

        # Dropout for residual connections
        self.dropout1 = nn.Dropout(dropout)
        self.dropout2 = nn.Dropout(dropout)

        self.norm_first = norm_first

    def forward(
            self, 
            x: torch.Tensor,
            key_padding_mask: Optional[torch.Tensor] = None,
    )->torch.Tensor:
        """
        Args:
            x: (B, N, C)
            key_padding_mask: (B, N), True for PAD positions to be ignored

        Returns:
            x: (B, N, C)
        """
        if self.norm_first:
            # pre-LN
            # self attention
            x2 = self.norm1(x)
            x2, _ = self.self_attn(
                x2, x2, x2, key_padding_mask=key_padding_mask, need_weights = False
            )
            x = x+ self.dropout1(x2)

            # FFN
            x2 = self.norm2(x)
            x2 = self.linear2(self.dropout(F.gelu(self.linear1(x2))))
            x = x + self.dropout2(x2)

        else:
            # post-LN
            x2, _ = self.self_attn(
                x, x, x, key_padding_mask = key_padding_mask, need_weights = False
            )
            x = x+self.dropout1(x2)
            x = self.norm1(x)

            # FFN
            x2 = self.linear2(self.dropout(F.gelu(self.linear1(x2))))
            x = x + self.dropout2(x2)
            x = self.norm2(x)
        
        return x
    
    
class FusionTransformer(nn.Module):
    """
    multimodal fusion module based on stacked Transformer encoder blocks.
    - concat features along sequence dimension
    - add learnable modality embedding
    - optionally return intermeidate outputs
    - split back to fused image tokens and text tokens

    Args:
        d_model: hidden size of tokens (must match encoders' output dim or be projected)
        nhead: number of attention heads
        num_layers: number of FusionBlock layers
        dim_feedforward: hidden size of FFN
        dropout: dropout rate
        norm_first: Pre-LN or Post-LN in each block
        out_indices: which layer indices to collect features from, e.g. [1, 3, 5];
                     if None, default to [num_layers - 1]
        add_modality_embedding: whether to add a learnable modality embedding
                                (image vs text) before encoding
        final_norm: whether to add a final LayerNorm on top of the last layer output
    """

    def __init__(
        self,
        d_model: int,
        nhead: int = 8,
        num_layers: int = 4,
        dim_feedforward: int = 2048,
        dropout: float = 0.1,
        norm_first: bool = True,
        out_indices: Optional[List[int]] = None,
        add_modality_embedding: bool = True,
        final_norm: bool = True,
    ):
        super().__init__()

        self.d_model = d_model
        self.num_layers = num_layers

        if out_indices is None:
            self.out_indices = [self.num_layers-1]
        else:
            for idx in out_indices:
                if idx < 0 or idx > self.num_layers:
                    raise ValueError(
                        f"out_indices contains invalid idx={idx}, "
                        f"num_layers={num_layers}"
                    )
            self.out_indices = sorted(set(out_indices))

        self.layers = nn.ModuleList(
            [
                FusionBlock(
                    d_model=d_model,
                    nhead=nhead,
                    dim_feedforward=dim_feedforward,
                    dropout=dropout,
                    norm_first=norm_first
                )
                for _ in range(num_layers)
            ]
        )

        self.add_modality_embedding = add_modality_embedding
        if add_modality_embedding:
            self.modality_embedding = nn.Embedding(2, d_model)
        
        self.final_norm = final_norm
        if final_norm:
            self.norm = nn.LayerNorm(d_model)

    def forward(
            self,
            image_tokens: torch.Tensor,
            text_tokens: torch.Tensor,
            image_padding_mask: Optional[torch.Tensor] = None,
            text_padding_mask: Optional[torch.Tensor] = None,
    ) ->Dict[str, Any]:
        """
        Args:
            image_tokens: (B, Ni, C)
            text_tokens: (B, Nt, C)
            image_padding_mask: (B, Ni), True for PAD positions
            text_padding_mask: (B, Nt), True for PAD positions

        Returns:
            {
              "fused_tokens": (B, Ni+Nt, C),
              "fused_image_tokens": (B, Ni, C),
              "fused_text_tokens": (B, Nt, C),
              "layer_tokens": List[(B, Ni+Nt, C)]  # in order of out_indices
            }
        """
        B, Ni, C = image_tokens.shape
        Bt, Nt, Ct = text_tokens.shape
        assert B==Bt, "image_tokens and text_tokens must have same batch size"
        assert C == Ct, (
            f"image_tokens dim={C}, text_tokens dim={Ct}, "
            "you may need a projection layer before FusionTransformer."
        )

        # concat
        x = torch.cat([image_tokens, text_tokens], dim = 1)
        N = Ni + Nt

        # build padding
        if image_padding_mask is None:
            image_padding_mask = torch.zeros(B, Ni, dtype=torch.bool, device=x.device)
        if text_padding_mask is None:
            text_padding_mask = torch.zeros(B, Nt, dtype=torch.bool, device=x.device)
        key_padding_mask = torch.cat([image_padding_mask, text_padding_mask], dim=1)

        # add modality embedding
        if self.add_modality_embedding:
            modality_ids = torch.cat(
                [
                    torch.zeros(Ni, dtype=torch.long, device=x.device),
                    torch.ones(Nt, dtype=torch.long, device=x.device),
                ],
                dim = 0
            )
            modality_ids = modality_ids.unsqueeze(0).expand(B, N)
            modality_embed = self.modality_embedding(modality_ids)
            x = x + modality_embed

        # fusion
        layer_tokens : List[torch.Tensor] = []
        for layer_idx, layer in enumerate(self.layers):
            x = layer(x, key_padding_mask)

            if layer_idx in self.out_indices:
                layer_tokens.append(x)
        
        if self.final_norm:
            x = self.norm(x)

        fused_tokens = x
        fused_image_tokens = fused_tokens[:, :Ni, :]
        fused_text_tokens = fused_tokens[:, Ni:, :]

        return {
            "fused_tokens": fused_tokens,
            "fused_image_tokens": fused_image_tokens,
            "fused_text_tokens": fused_text_tokens,
            "layer_tokens": layer_tokens,  # aligned with out_indices order
        }