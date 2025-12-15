import torch
import torch.nn as nn
from transformers import BertModel, AutoTokenizer
from groundingdino.models.registry import MODULE_BUILD_FUNCS

class BertTextBackbone(nn.Module):
    def __init__(self, model_name = 'bert-base-uncased', freeze = True):
        super().__init__()

        self.bert = BertModel.from_pretrained("/root/autodl-tmp/GroundingDINO/bert-base-uncased/bert")

        if freeze:
            for p in self.bert.parameters():
                p.requires_grad_(False)

    def forward(self, input_ids, attention_mask, token_type_ids=None):
        outputs = self.bert(
            input_ids = input_ids,
            attention_mask = attention_mask,
            token_type_ids = token_type_ids
        )
        # bert 的掩码，1表示有效，0表示屏蔽

        sequence_output = outputs.last_hidden_state
        return sequence_output
    
@MODULE_BUILD_FUNCS.registe_with_name(module_name='student_bert')
def build_student_text_backbone(args):
    model_name = getattr(args, 'text_encoder_type', 'bert-base-uncased')
    model = BertTextBackbone(model_name=model_name, freeze=True)
    return model