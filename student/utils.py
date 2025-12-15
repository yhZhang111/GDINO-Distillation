import copy
import math

import torch
import torch.nn.functional as F
from torch import Tensor, nn

class MLP(nn.Module):
    """also called FFN"""
    def __init__(
            self,
            input_dim,
            hidden_dim,
            output_dim,
            num_layers
    ):
        super().__init__()
        self.num_layers = num_layers
        h = [hidden_dim] * (num_layers - 1)
        self.layers = nn.ModuleList(
            nn.Linear(n, k) for n, k in zip([input_dim]+h, h+[output_dim])
        )
    
    def forward(self, x):
        for i, layer in enumerate(self.layers):
            x = F.relu(layer(x)) if i<self.num_layers - 1 else layer(x)

        return x
    
class ContrastiveEmbed(nn.Module):
    def __init__(self, max_text_len = 256):
        super().__init__()
        self.max_text_len = max_text_len

    def forward(self, x, text_dict):
        """
        x: features from decoder [B, num_queries, d_model]
        text_dict: Dict:
            'encoded_text': [B, T, d_model]
            'text_token_mask':[B,T], True表有效token，False表padding
        return: new_res [B, num_queries, max_text_len] 每个query对每个文本的相似度
        """

        assert isinstance(text_dict, dict)

        y = text_dict['encoded_text']
        text_token_mask = text_dict["text_token_mask"]

        #similarity
        res = x @ y.transpose(-1, -2)
        res.masked_fill_(~text_token_mask[:, None, :], float('-inf'))

        # padding to max_text_len
        padd_res = torch.full((*res.shape[:-1], self.max_text_len), float('-inf'), device=res.device)
        padd_res[..., : res.shape[-1]] = res

        return padd_res    # shape: [B, Q, max_text_len]