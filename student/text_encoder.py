from typing import List, Optional, Dict, Any

import torch
import torch.nn as nn
from transformers import AutoModel, AutoConfig

class TextEncoderBERT(nn.Module):
    """
    Args:
        model_name: HF model name, e.g. "bert-base-uncased"
        pretrained: whether to load pretrained weights
        out_indices: which layer indices to return in `selected_hidden_states`;
                     BERT has layer0=embeddings, 1..L=transformer layers.
                     If None, only last_hidden_state is returned.
        output_attentions: whether to also return attention maps
        frozen: whether to freeze all encoder parameters
    """

    def __init__(
        self,
        model_name: str = "bert-base-uncased",
        pretrained: bool = True,
        out_indices: Optional[List[int]] = None,
        output_attentions: bool = False,
        frozen: bool = False,
    ):
        super().__init__()

        config = AutoConfig.from_pretrained(model_name)
        config.output_hidden_states = True
        config.output_attentions = output_attentions

        if pretrained:
            self.bert = AutoModel.from_pretrained(model_name, config=config)
        else:
            self.bert = AutoModel.from_config(config)

        self.config = self.bert.config
        self.output_attentions = output_attentions
        num_layers = self.config.num_hidden_layers
        max_index = num_layers

        if out_indices is None:
            self.out_indices = [max_index]
        else:
            for idx in out_indices:
                if idx<0 or idx > max_index:
                    raise ValueError(
                        f"out_indices contains invalid idx={idx}, "
                        f"must be in [0, {max_index}]"
                    )
            self.out_indices = sorted(set(out_indices))

        if frozen:
            for param in self.bert.parameters():
                param.requires_grad = False

    @property
    def hidden_size(self) -> int:
        return self.config.hidden_size
         
    def forward(
        self,
        input_ids: torch.Tensor,
        attention_mask: Optional[torch.Tensor] = None,
        token_type_ids: Optional[torch.Tensor] = None,
    ) -> Dict[str,Any]:
        """
        Args:
            input_ids: (B, L)
            attention_mask: (B, L), optional
            token_type_ids: (B, L), optional

        Returns:
            {
              "last_hidden_state": (B, L, H),
              "cls_token": (B, H),
              "selected_hidden_states": List[(B, L, H)],  # in order of out_indices
              "all_hidden_states": Tuple[(B, L, H), ...],
              "attentions": Optional[Tuple[(B, head, L, L), ...]]
            }
        """
        outputs = self.bert(
            input_ids = input_ids,
            attention_mask=attention_mask,
            token_type_ids=token_type_ids,
            output_hidden_states = True,
            output_attentions = self.output_attentions
        )

        last_hidden = outputs.last_hidden_state # [B,L,H]
        hidden_states = outputs.hidden_states    # tuple of (B, L, H), len = num_layers+1

        selected_hidden_states = [hidden_states[idx] for idx in self.out_indices]

        cls_token = last_hidden[:,0,:]

        result: Dict[str, Any] = {
            "last_hidden_state": last_hidden,
            "cls_token": cls_token,
            "selected_hidden_states": selected_hidden_states,
            "all_hidden_states": hidden_states,
        }

        if self.output_attentions:
            result["attentions"] = outputs.attentions

        return result