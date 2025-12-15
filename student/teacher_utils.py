import math
import torch
import torch.nn as nn

class FeatureAligner:
    """
    从teacher的多尺度 flatten 特征中切分出特定的stride
    """
    def __init__(self, strides=[8, 16, 32], target_stride=32):
        self.strides = strides
        self.target_stride = target_stride

        if target_stride not in strides:
            raise ValueError(f"Target stride {target_stride} not found in teacher strides {strides}")

    def _get_feature_shapes(self, img_h, img_w):
        """根据输入图像尺寸和stride计算每一层的h,w"""
        shapes = []
        for s in self.strides:
            h = math.ceil(img_h / s)
            w = math.ceil(img_w / s)
            shapes.append((h, w))
        return shapes

    def slice_feature(self, memory, samples):
        """
        Args:
            memory: Teacher 的 Encoder 输出 [Batch, Total_Len, Dim]
            samples: 输入的 NestedTensor，用于获取当前 Batch 的 padded 尺寸
        
        Returns:
            sliced_memory: [Batch, Target_Len, Dim] (仅包含 target_stride 的部分)
        """
        # samples.tensors: [Batch, 3, H, W]
        img_h, img_w = samples.tensors.shape[-2:]

        shapes = self._get_feature_shapes(img_h, img_w)
        start_idx = 0
        target_len = 0
        found=False

        for i, (h,w) in enumerate(shapes):
            feat_len = h*w
            current_stride = self.strides[i]
            if current_stride == self.target_stride:
                target_len = feat_len
                found=True
                break
            
            start_idx +=feat_len
        
        if not found:
            raise RuntimeError("Target stride logic error.")
        
        end_idx = start_idx + target_len
        # 验证 memory 的长度是否匹配预期 (防止 Teacher 配置与预期不符)
        total_len = sum([h*w for h, w in shapes])
        if memory.shape[1] != total_len:
            # 这种情况极少发生，除非 Teacher 的 Backbone 不是标准的 Swin/ResNet 行为
            # 或者 GroundingDINO 内部有些特殊的 Padding 逻辑 (一般不会)
            print(f"Warning: Teacher memory len {memory.shape[1]} != Calculated {total_len}. Slicing may be inaccurate.")

        # slice
        sliced_memory = memory[:, start_idx:end_idx, :]
        return sliced_memory
    
class TeacherWrapper(nn.Module):
    """freeze, hook for fusion memory, decoder hs"""
    def __init__(self, model):
        super().__init__()
        self.model = model
        self.model.eval()

        for param in self.model.parameters():
            param.requires_grad_(False)

        self._intermediate_features = {}

        self._register_hooks()

    def _register_hooks(self):
        # hook 1 encoder output
        def encoder_hook(module, input, output):
            self._intermediate_features['memory'] = output[0]

        # hook 2 decoder output
        def decoder_hook(module, input, output):
            self._intermediate_features['hs'] = output[0]

        self.model.transformer.encoder.register_forward_hook(encoder_hook)
        self.model.transformer.decoder.register_forward_hook(decoder_hook)

    def _slice_memory_smart(self, memory):
        """
        根据 Teacher 实际的 backbone 输出尺寸来切分 memory
        """
        if not hasattr(self.model, 'features') or not self.model.features:
            raise RuntimeError("Teacher model features not found. Ensure unset_image_tensor=False in forward.")
            
        # 获取每一层的真实长度 [Stride 8, Stride 16, Stride 32]
        lengths = []
        for feat in self.model.features:
            t = feat.tensors
            # [B, C, H, W] -> H * W
            lengths.append(t.shape[-2] * t.shape[-1])
            
        # GroundingDINO Memory 拼接顺序: 
        # [Stride 8, Stride 16, Stride 32, (Optional Stride 64)...]
        
        # 我们需要的是 Stride 32 (即第 3 层，Index 2)
        # 所以 start_idx 是前两层 (Stride 8 + Stride 16) 的长度之和
        if len(lengths) < 3:
            raise RuntimeError(f"Teacher backbone only has {len(lengths)} levels, expected at least 3.")

        stride8_len = lengths[0]
        stride16_len = lengths[1]
        stride32_len = lengths[2]
        
        start_idx = stride8_len + stride16_len
        end_idx = start_idx + stride32_len
        
        # 安全检查：确保 memory 足够长 (至少包含到 Stride 32 结束)
        if memory.shape[1] < end_idx:
            raise RuntimeError(f"Teacher memory is too short ({memory.shape[1]}) to contain Stride 32 (ends at {end_idx}).")
            
        # 精确切片，忽略后面可能存在的 Stride 64
        return memory[:, start_idx:end_idx, :]

    def forward(self, samples, captions):
        """GDINO forward and return intermediate feature"""
        self._intermediate_features={}

        with torch.no_grad():
            # 【关键】unset_image_tensor=False
            # 这样 Teacher 推理完后，self.model.features 还会保留，供我们查询尺寸
            outputs = self.model(
                samples=samples,
                captions=captions,
                unset_image_tensor=False 
            )

        # 检查hook是否生效
        if 'memory' not in self._intermediate_features or 'hs' not in self._intermediate_features:
            raise RuntimeError("Teacher hooks failed to capture features. Check model structure.")
        
        t_memory_full = self._intermediate_features['memory']
        t_memory_sliced = self._slice_memory_smart(t_memory_full)
        
        # 用完后手动清理，防止显存泄漏
        self.model.unset_image_tensor()
        
        return_dict = {
            'pred_logits': outputs['pred_logits'],
            'pred_boxes': outputs['pred_boxes'],
            'fusion_output_v': t_memory_sliced, # 尚未切片
            'decoder_hidden_states': self._intermediate_features['hs']
        }
        
        return return_dict