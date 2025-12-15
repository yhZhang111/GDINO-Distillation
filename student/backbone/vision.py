import math
import torch
import torch.nn as nn
import torch.nn.functional as F
import torchvision 
from torchvision.models import ResNet50_Weights

# 不用重复造轮子了
from groundingdino.util.misc import NestedTensor
from groundingdino.models.registry import MODULE_BUILD_FUNCS
# from groundingdino.models.GroundingDINO.backbone.position_encoding import PositionEmbeddingSine

class PositionEmbeddingSine(nn.Module):
    """
    本地实现的 Sinusoidal Position Embedding，确保稳定性和可控性。
    """
    def __init__(self, num_pos_feats=64, temperature=10000, normalize=False, scale=None):
        super().__init__()
        self.num_pos_feats = num_pos_feats
        self.temperature = temperature
        self.normalize = normalize
        if scale is not None and normalize is False:
            raise ValueError("normalize should be True if scale is passed")
        if scale is None:
            scale = 2 * math.pi
        self.scale = scale

    def forward(self, tensor_list: NestedTensor):
        x = tensor_list.tensors
        mask = tensor_list.mask
        assert mask is not None
        not_mask = ~mask
        
        # 计算累积坐标 (y, x)
        y_embed = not_mask.cumsum(1, dtype=torch.float32)
        x_embed = not_mask.cumsum(2, dtype=torch.float32)
        
        if self.normalize:
            eps = 1e-6
            y_embed = y_embed / (y_embed[:, -1:, :] + eps) * self.scale
            x_embed = x_embed / (x_embed[:, :, -1:] + eps) * self.scale

        # 生成频率项 dim_t
        dim_t = torch.arange(self.num_pos_feats, dtype=torch.float32, device=x.device)
        dim_t = self.temperature ** (2 * (dim_t // 2) / self.num_pos_feats)

        # 计算 Pos (Broadcasting)
        # x_embed: [B, H, W] -> [B, H, W, 1]
        # dim_t: [C]
        # Result: [B, H, W, C]
        pos_x = x_embed[:, :, :, None] / dim_t
        pos_y = y_embed[:, :, :, None] / dim_t
        
        # Interleave sin/cos
        # stack dim=4: [B, H, W, C/2, 2] -> flatten -> [B, H, W, C]
        pos_x = torch.stack((pos_x[:, :, :, 0::2].sin(), pos_x[:, :, :, 1::2].cos()), dim=4).flatten(3)
        pos_y = torch.stack((pos_y[:, :, :, 0::2].sin(), pos_y[:, :, :, 1::2].cos()), dim=4).flatten(3)
        
        # Concatenate: [B, H, W, C] + [B, H, W, C] -> [B, H, W, 2C]
        # Permute: [B, 2C, H, W]
        pos = torch.cat((pos_y, pos_x), dim=3).permute(0, 3, 1, 2)
        return pos

class ResNet50Backbone(nn.Module):
    """Multi-scale feature layer2, layer3, layer4"""

    def __init__(self, hidden_dim=256, train_backbone=False):
        super().__init__()

        backbone = torchvision.models.resnet50(weights = ResNet50_Weights.IMAGENET1K_V1)

        # layer1: stride 4 (通常不用，太大了)
        # layer2: stride 8,  channels 512
        # layer3: stride 16, channels 1024
        # layer4: stride 32, channels 2048
        self.body = nn.ModuleDict({
            'layer2': backbone.layer2,
            'layer3': backbone.layer3,
            'layer4': backbone.layer4,
        })

        self.input_stem = nn.Sequential(
            backbone.conv1,
            backbone.bn1,
            backbone.relu,
            backbone.maxpool
        )
        self.layer1 = backbone.layer1

        # channel alignment (1x1 conv)
        self.porj_layer2 = nn.Conv2d(512, hidden_dim, kernel_size=1)
        self.porj_layer3 = nn.Conv2d(1024, hidden_dim, kernel_size=1)
        self.porj_layer4 = nn.Conv2d(2048, hidden_dim, kernel_size=1)

        # freeze BN
        for name, param in self.named_parameters():
            if 'bn' in name:
                param.requires_grad_(False)
            
        if not train_backbone:
            for param in self.parameters():
                param.requires_grad_(False)

    def forward(self, tensor_list: NestedTensor):
        """NestedTensor包含图像和mask"""

        xs = tensor_list.tensors

        # pass stem
        x = self.input_stem(xs)
        x = self.layer1(x)

        out = {}

        # pass layers
        x_c3 = self.body['layer2'](x)
        x_c4 = self.body['layer3'](x_c3)
        x_c5 = self.body['layer4'](x_c4)

        m = tensor_list.mask
        assert m is not None

        # mask down sampling ???
        mask_c3 = F.interpolate(m[None].float(), size=x_c3.shape[-2:]).to(torch.bool)[0]
        mask_c4 = F.interpolate(m[None].float(), size=x_c4.shape[-2:]).to(torch.bool)[0]
        mask_c5 = F.interpolate(m[None].float(), size=x_c5.shape[-2:]).to(torch.bool)[0]

        out[0] = NestedTensor(self.porj_layer2(x_c3), mask_c3)
        out[1] = NestedTensor(self.porj_layer3(x_c4), mask_c4)
        out[2] = NestedTensor(self.porj_layer4(x_c5), mask_c5)
        return out
    
class joiner(nn.Sequential):
    """backbone + pos_embedding"""

    def __init__(self, backbone, position_embedding):
        super().__init__(backbone, position_embedding)

    def forward(self, tensor_list:NestedTensor):
        xs = self[0](tensor_list)
        out=[]
        pos=[]
        for name, x in xs.items():
            out.append(x)
            pos.append(self[1](x).to(x.tensors.dtype))

        return out, pos
    
@ MODULE_BUILD_FUNCS.registe_with_name(module_name='student_resnet50')
def build_student_vision_backbone(args):
    """
    factory function
    """
    train_backbone = getattr(args, 'train_backbone', False)
    hidden_dim = getattr(args, 'hidden_dim', 256)
    backbone = ResNet50Backbone(hidden_dim=hidden_dim, train_backbone=train_backbone)
    pos_embedding = PositionEmbeddingSine(num_pos_feats=hidden_dim//2, normalize=True)

    model = joiner(backbone, pos_embedding)
    return model