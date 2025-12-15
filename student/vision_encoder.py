from typing import List, Optional, Dict, Any

import torch
import torch.nn as nn
import timm

class VisionEncoderViT(nn.Module):
    """
    Args:
        model_name: timm ViT model name, e.g. "vit_base_patch16_224"
        pretrained: whether to load ImageNet-pretrained weights
        img_size: input image size (for positional embedding etc.)
        out_indices: which transformer block indices to return features from;
                     if None, only last layer tokens are returned in `layer_tokens`
        return_cls_token: whether to separately return the CLS token
        frozen_stages: number of early blocks to freeze (0 = no freeze)
    """
    def __init__(
        self,
        model_name: str = "vit_base_patch16_224",
        pretrained: bool = True,
        img_size: int = 224,
        out_indices: Optional[List[int]] = None,
        return_cls_token: bool = True,
        frozen_stages: int = 0,
    ):
        super().__init__()
        # create ViT backbone from timm
        # num_class = 0 + global_pool="" => keep token sequence
        self.vit = timm.create_model(
            model_name=model_name,
            pretrained=pretrained,
            img_size = img_size,
            global_pool = "", # ？？
        )

        assert hasattr(
            self.vit, 'blocks'
        ), f"Model {model_name} is not a transformer-style ViT in timm."

        self.num_blocks = len(self.vit.blocks)

        if out_indices is None:
            self.out_indices = [self.num_blocks-1]
            # 没指定就输出最后一个blocks的输出
        else:
            for idx in out_indices:
                if idx < 0 or idx >=self.num_blocks:
                    raise ValueError(
                        f"out_indices contains invalid idx={idx}, "
                        f"num_blocks={self.num_blocks}"
                    )
            self.out_indices = sorted(set(out_indices))

        self.return_cls_token = return_cls_token
        self.frozen_stages = frozen_stages

        # hooks for intermediate outputs
        self._feature_hooks: Dict[int, torch.Tensor] = {}

        # register hooks on selected blocks
        self._register_block_hooks()

        # optional freeze
        if self.frozen_stages > 0:
            self._freeze_stages()

    def _make_hook(self, idx:int):
        def hook(module, input, output):
            self._feature_hooks[idx] = output
        
        return hook

    def _register_block_hooks(self):
        for idx in self.out_indices:
            block = self.vit.blocks[idx]
            block.register_forward_hook(self._make_hook(idx))

    def _freeze_stages(self):
        if self.frozen_stages>0:
            for param in self.vit.patch_embed.parameters():
                param.requires_grad = False
            if hasattr(self.vit, "pos_embed"):
                self.vit.pos_embed.requires_grad = False
            if hasattr(self.vit, "cls_token"):
                self.vit.cls_token.requires_grad = False

        for i in range(self.frozen_stages):
            for param in self.vit.blocks[i].parameters():
                param.requires_grad = False
    
    @torch.no_grad()
    def get_num_features(self) -> int:
        # Return token feature dimension (C).
        # duick probe with dummy tensor
        dummy = torch.zeros(1,3,self.vit.patch_embed.img_size[0], self.vit.patch_embed.img_size[1])
        x = self.vit.forward_features(dummy)
        if isinstance(x, torch.Tensor):
            return x.shape[-1]
        else:
            raise RuntimeError("Unsupported forward_features output type.")

    def forward(self, x:torch.Tensor) ->Dict[str, Any]:
        """
        Args:
            x: input images, shape (B, 3, H, W)

        Returns:
            {
              "last_tokens": (B, N, C),
              "layer_tokens": List[(B, N, C)],  # in order of out_indices
              "cls_token": (B, C) or None
            }
        """
        # clear previous hooks
        self._feature_hooks.clear()

        # timm ViT forward_features will:
        #   - patch embed
        #   - add cls token (if exists)
        #   - add pos embed
        #   - pass through all blocks (our hooks catch them)
        #   - return final token sequence
        tokens = self.vit.forward_features(x) # [B,N,C]

        if not isinstance(tokens, torch.Tensor):
            raise RuntimeError(
                "Expected vit.forward_features to return Tensor, "
                f"got {type(tokens)} instead."
            )
        
        # collect intermediate outputs
        layer_tokens = []
        for idx in self.out_indices:
            if idx in self._feature_hooks:
                layer_tokens.append(self._feature_hooks[idx])
            else:
                layer_tokens.append(tokens)
            
        cls_token = None
        if self.return_cls_token:
            cls_token = tokens[:, 0, :]

        return{
            "last_tokens": tokens,      # (B, N, C)
            "layer_tokens": layer_tokens,
            "cls_token": cls_token,
        }