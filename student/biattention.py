import torch
import torch.nn as nn
import torch.nn.functional as F
from timm.models.layers import DropPath, Mlp

def l1norm(X, dim, eps = 1e-8):
    norm = torch.abs(X).sum(dim=dim, keepdim=True)+eps
    x = torch.div(X,norm)
    return X

def l2norm(X, dim, eps = 1e-8):
    norm = torch.pow(X,2).sum(dim=dim, keepdim=True).sqrt()+eps
    X = torch.div(X, norm)
    return X

class BiMultiHeadAttention(nn.Module):
    # 并行的img2text attention 和 text2img attention
    def __init__(self, v_dim, l_dim, embed_dim, num_heads, dropout=0.1, cfg=None):
        super(BiMultiHeadAttention, self).__init__()

        self.embed_dim = embed_dim
        self.num_heads = num_heads
        self.head_dim = embed_dim // num_heads
        self.v_dim = v_dim
        self.l_dim = l_dim

        assert(self.head_dim * self.num_heads == self.embed_dim), f"embed_dim must be divisible by num_heads (got `embed_dim`: {self.embed_dim} and `num_heads`: {self.num_heads})."
        self.scale = self.head_dim**(-0.5)
        self.dropout = dropout

        # Image stream: Image as Q, Text as K & V
        self.v_q_proj = nn.Linear(v_dim, embed_dim)
        self.t_k_proj = nn.Linear(l_dim, embed_dim)
        self.t_v_proj = nn.Linear(l_dim, embed_dim)

        # Text stream: Image as Q, Image as K & V
        self.t_q_proj = nn.Linear(l_dim, embed_dim)
        self.v_k_proj = nn.Linear(v_dim, embed_dim)
        self.v_v_proj = nn.Linear(v_dim, embed_dim)

        # output projection
        self.v_out_proj = nn.Linear(embed_dim, v_dim)
        self.l_out_proj = nn.Linear(embed_dim, l_dim)

        self._reset_parameters()

    def _shape(self, tensor: torch.Tensor, seqlen:int, bs:int):
        return tensor.view(bs, seqlen, self.num_heads, self.head_dim).transpose(1,2).contiguous()

    def _reset_parameters(self):
        # xavior initialization
        for p in self.parameters():
            if p.dim() >1:
                nn.init.xavier_uniform_(p)
    
    def forward(self, v, l, attention_mask_v = None, attention_mask_l = None):
        # v: bs, n_img, dim
        # l: bs, n_text, dim
        # attn_msk_v: bs, n_img
        # attn_msk_l: bs, n_text
        
        bs, v_len, _ = v.size()
        bs, l_len, _ = l.size()
        # input projectin & reshape --> attn --> mask -->softmax & dropout --> *val --> output projection
        # -------------------------------------------------------
        # 1. Image attends to Text (Update Image Features)
        # Q=Image, K=Text, V=Text
        # -------------------------------------------------------
        q_v = self.v_q_proj(v).reshape(bs, v_len, self.num_heads, self.head_dim).transpose(1,2)
        k_l = self.t_k_proj(l).reshape(bs, l_len, self.num_heads, self.head_dim).transpose(1,2)
        v_l = self.t_v_proj(l).reshape(bs, l_len, self.num_heads, self.head_dim).transpose(1,2)

        attn_v = (q_v @ k_l.transpose(-2, -1)) * self.scale # [bs, n_head, len_v, len_l]

        if attention_mask_l is not None:
            mask_l = attention_mask_l[:, None, None, :].to(dtype=torch.bool, device=attn_v.device) # [bs, 1, 1, len_l]
            # print(mask_l)
            attn_v = attn_v.masked_fill(~mask_l, float('-inf'))
        
        attn_v = attn_v.softmax(dim = -1) # softmax不是inplace的 需要导出来
        attn_v = F.dropout(attn_v, p=self.dropout, training=self.training)

        x_v = (attn_v @ v_l).transpose(1,2).reshape(bs, v_len, self.embed_dim)
        x_v = self.v_out_proj(x_v)

        # -------------------------------------------------------
        # 2. Text attends to Image (Update Text Features)
        # Q=Text, K=Image, V=Image
        # -------------------------------------------------------
        q_l = self.t_q_proj(l).reshape(bs, l_len, self.num_heads, self.head_dim).transpose(1,2)
        k_v = self.v_k_proj(v).reshape(bs, v_len, self.num_heads, self.head_dim).transpose(1,2)
        v_v = self.v_v_proj(v).reshape(bs, v_len, self.num_heads, self.head_dim).transpose(1,2)

        attn_l = (q_l @ k_v.transpose(-2,-1))*self.scale #[bs, n_head, l_len, v_len]
        
        if attention_mask_v is not None:
            mask_v = attention_mask_v[:, None, None, :].to(dtype=bool, device=attn_l.device)
            # print(mask_v)
            attn_l = attn_l.masked_fill(~mask_v, float('-inf')) # fill -inf if mask is true

        attn_l = attn_l.softmax(dim=-1)
        attn_l = F.dropout(attn_l, p=self.dropout, training=self.training)

        x_l = (attn_l @ v_v).transpose(1,2).reshape(bs, l_len, self.embed_dim)
        x_l = self.l_out_proj(x_l)

        return x_v, x_l

        
    
class BiAttentionBlock(nn.Module):
    # layernorm --> BiAttention -->droppath(training)
    def __init__(
        self,
        v_dim,
        l_dim,
        embed_dim,
        num_heads,
        mlp_ratio=4.0,
        dropout=0.1,
        drop_path=0.0,
        init_values=1e-4,
    ):
        super(BiAttentionBlock, self).__init__()

        self.norm1_v = nn.LayerNorm(v_dim)
        self.norm1_l = nn.LayerNorm(l_dim)
        self.attn = BiMultiHeadAttention(v_dim=v_dim, l_dim=l_dim, embed_dim=embed_dim, num_heads=num_heads, dropout=dropout)

        self.norm2_v = nn.LayerNorm(v_dim)
        self.ffn_v = Mlp(in_features=v_dim, hidden_features=int(v_dim*mlp_ratio), act_layer=nn.GELU, drop=dropout)
        self.norm2_l = nn.LayerNorm(l_dim)
        self.ffn_l = Mlp(in_features=l_dim, hidden_features=int(l_dim*mlp_ratio), act_layer=nn.GELU, drop=dropout)

        self.drop_path = DropPath(drop_path) if drop_path>0.0 else nn.Identity()

        self.gamma_v_attn = nn.Parameter(init_values*torch.ones(v_dim), requires_grad=True)
        self.gamma_l_attn = nn.Parameter(init_values*torch.ones(l_dim), requires_grad=True)
        self.gamma_v_ffn = nn.Parameter(init_values*torch.ones(v_dim), requires_grad=True)
        self.gamma_l_ffn = nn.Parameter(init_values*torch.ones(l_dim), requires_grad=True)

    def forward(self, v, l, attention_mask_v = None, attention_mask_l = None):
        # Bi-Attn
        delta_v, delta_l = self.attn(
            self.norm1_v(v),
            self.norm1_l(l),
            attention_mask_v,
            attention_mask_l
        )

        # FFN
        v = v + self.drop_path(self.gamma_v_attn * delta_v)
        l = l + self.drop_path(self.gamma_l_attn * delta_l)

        v = v + self.drop_path(self.gamma_v_ffn * self.ffn_v(self.norm2_v(v)))
        l = l + self.drop_path(self.gamma_l_ffn * self.ffn_l(self.norm2_l(l)))

        return v, l