import os
import argparse
import datetime
import json
import random
import time
from pathlib import Path
from tqdm import tqdm

import numpy as np
import torch
from torch.utils.data import DataLoader, DistributedSampler

# --- 导入 GroundingDINO 依赖 ---
import groundingdino.datasets.transforms as T
from groundingdino.util.misc import collate_fn as gd_collate_fn # 备用，但我们自己写了 refcoco collate
from groundingdino.util.utils import slprint, clean_state_dict
from groundingdino.util.slconfig import SLConfig
from groundingdino.models import build_model
from groundingdino.util.logger import setup_logger

# --- 导入我们编写的 Student 模块 ---
from student.student_model import build_student_model
from student.dataset import RefCOCODataset, collate_fn
from student.distillation_loss import DistillationLoss
from student.teacher_utils import TeacherWrapper, FeatureAligner
from student.matcher import HungarianMatcher
from student.criterion import SetCriterion

# --- 假设 GroundingDINO 环境中包含 Criterion 和 Matcher ---
# 如果 import 报错，请确认 GroundingDINO 安装完整

def get_args_parser():
    parser = argparse.ArgumentParser('GroundingDINO Distillation Training', add_help=False)
    
    # --- 路径配置 ---
    parser.add_argument('--config_file', '-c', type=str, required=True, help="Teacher config file path")
    parser.add_argument('--teacher_checkpoint', type=str, required=True, help="Teacher checkpoint path")
    parser.add_argument('--coco_img_path', type=str, required=True, help="COCO images root")
    parser.add_argument('--refcoco_ann_path', type=str, required=True, help="RefCOCO jsonl path")
    parser.add_argument('--output_dir', default='output_distill', help='path to save checkpoints')
    
    # --- 训练参数 ---
    parser.add_argument('--batch_size', default=32, type=int) # 5090 显存很大，可以适当调大
    parser.add_argument('--lr', default=1e-4, type=float)
    parser.add_argument('--weight_decay', default=1e-4, type=float)
    parser.add_argument('--epochs', default=10, type=int)
    parser.add_argument('--lr_drop', default=7, type=int)
    parser.add_argument('--clip_max_norm', default=0.1, type=float, help='gradient clipping max norm')
    parser.add_argument('--save_freq', default=1, type=int, help='save checkpoint frequency (epochs)')
    parser.add_argument('--seed', default=42, type=int)
    parser.add_argument('--num_workers', default=4, type=int)
    parser.add_argument('--resume', default='', help='resume from checkpoint path')

    # --- Student 模型配置 (覆盖默认值) ---
    parser.add_argument('--num_queries', default=900, type=int)
    parser.add_argument('--hidden_dim', default=256, type=int)
    parser.add_argument('--num_fusion_layers', default=3, type=int)
    parser.add_argument('--num_decoder_layers', default=3, type=int)
    parser.add_argument('--text_input_dim', default=768, type=int, help="BERT hidden dim")
    parser.add_argument('--text_encoder_type', default='/root/autodl-tmp/GroundingDINO/bert-base-uncased/bert', type=str)
    parser.add_argument('--train_backbone', default=True, type=bool)

    # --- Loss 权重 ---
    # 蒸馏权重
    parser.add_argument('--dist_w_fusion', default=1.0, type=float)
    parser.add_argument('--dist_w_decoder', default=0.0, type=float) # close
    parser.add_argument('--dist_w_logits', default=0.0, type=float) # close
    parser.add_argument('--dist_w_boxes', default=0.0, type=float) # close
    # GT 监督权重
    parser.add_argument('--gt_w_class', default=2.0, type=float)
    parser.add_argument('--gt_w_bbox', default=5.0, type=float)
    parser.add_argument('--gt_w_giou', default=2.0, type=float)

    return parser

def build_optimizer(model, args):
    """
    构建优化器，严格过滤掉 Backbone 参数
    """
    param_dicts = []
    
    # 需要训练的模块名关键字
    trainable_modules = ["fusion_module", "decoder", "text_proj", "query_embed", "class_embed", "bbox_embed", "backbone"]
    
    for name, p in model.named_parameters():
        if not p.requires_grad:
            continue
            
        # 双重保险：检查名字是否包含在训练列表里
        # Student Backbone (vision/text) 不应包含在内
        is_trainable = any(m in name for m in trainable_modules)
        
        # 排除 vision.body, text_backbone 等
        # if "backbone" in name or "body" in name or "input_stem" in name:
        #     if is_trainable: 
        #         print(f"⚠️ Warning: {name} seems to be in backbone but marked trainable?")
        #     continue

        if is_trainable:
            param_dicts.append({"params": [p], "lr": args.lr})
        else:
            # 其他非 backbone 参数 (如 adapter 等)
            param_dicts.append({"params": [p], "lr": args.lr})
            
    optimizer = torch.optim.AdamW(param_dicts, lr=args.lr, weight_decay=args.weight_decay)
    return optimizer

def save_checkpoint(output_dir, model, optimizer, lr_scheduler, epoch, args):
    """
    保存 Checkpoint
    """
    checkpoint_path = os.path.join(output_dir, f'checkpoint_epoch_{epoch:02d}_withbackbone.pth')
    state = {
        'model': model.state_dict(),
        'optimizer': optimizer.state_dict(),
        'lr_scheduler': lr_scheduler.state_dict(),
        'epoch': epoch,
        'args': args,
    }
    torch.save(state, checkpoint_path)
    print(f"💾 Saved checkpoint to {checkpoint_path}")

def train_one_epoch(
    model, teacher_wrapper, criterion_dist, criterion_gt, 
    data_loader, optimizer, device, epoch, max_norm
):
    model.train()
    criterion_dist.train()
    criterion_gt.train()
    
    # Logging vars
    total_loss_val = 0
    start_time = time.time()
    pbar = tqdm(data_loader, desc=f"Epoch {epoch}", leave=True)
    
    for i, batch in enumerate(pbar):
        # 1. 数据搬运
        samples = batch['samples'].to(device) # NestedTensor
        input_ids = batch['input_ids'].to(device)
        attention_mask = batch['attention_mask'].to(device)
        token_type_ids = batch['token_type_ids'].to(device) if batch['token_type_ids'] is not None else None
        captions = batch['texts']
        
        # 处理 Targets (GT Boxes)
        targets = []
        for t_box in batch['target_boxes']:
            # SetCriterion 需要的 target 格式: 
            # {'boxes': [cx, cy, w, h], 'labels': [0], 'orig_size': ...}
            # RefCOCODataset 已经返回了 cxcywh，这里假设只有一个目标，label=0 (Positive)
            # GroundingDINO 是 OpenSet，Label 处理比较特殊，但这里我们简化为 binary (fg/bg) 或 匹配 Text
            # 为了兼容标准 DETR Criterion，我们需要伪造 labels
            # RefCOCO 是一对一，只有 1 个前景
            targets.append({
                'boxes': t_box.to(device),
                'labels': torch.tensor([0], dtype=torch.long).to(device) # 0 is usually class index
            })

        # 2. Teacher Inference (No Grad)
        with torch.no_grad():
            t_out = teacher_wrapper(
                samples=samples,
                captions=captions
            )

        # 3. 特征对齐 (Feature Alignment)
        # Teacher: [B, Total, C] -> Slice -> [B, 850, C]
        # t_fusion_aligned = feature_aligner.slice_feature(t_out['fusion_output_v'], samples)
        t_out_aligned = t_out
        
        # 构造对齐后的 Teacher Output 用于 Loss 计算
        # t_out_aligned = {
        #     'fusion_output_v': t_fusion_aligned,
        #     'decoder_hidden_states': t_out['decoder_hidden_states'],
        #     'pred_logits': t_out['pred_logits'],
        #     'pred_boxes': t_out['pred_boxes']
        # }

        # 4. Student Inference (With Grad)
        s_out = model(
            samples=samples,
            input_ids=input_ids,
            attention_mask=attention_mask,
            token_type_ids=token_type_ids
        )
        
        # 5. Loss 计算
        # A. 蒸馏 Loss
        # Fusion Mask: Student 模型内部已经处理了 padding mask (True=Valid)，我们可以复用
        # 但 s_out 中没有直接返回 mask，我们需要重新构造一下
        # 简单方法：利用 attention_mask (Text) 无法对齐 Image。
        # 正确方法：使用 samples.mask (0=Valid in NestedTensor logic? No, Nested is bool mask)
        # 在 dataset.py/collate_fn 中: NestedTensor 会生成 mask (True=Padding)
        # DistillationLoss 期望 fusion_mask (1=Valid)
        # 所以: fusion_mask = ~samples.mask.flatten(1)
        # fusion_mask = ~samples.mask.flatten(1)
        fusion_mask = s_out['fusion_mask']
        
        loss_dict_dist = criterion_dist(s_out, t_out_aligned, fusion_mask=fusion_mask)
        weight_dict_dist = {k: 1.0 for k in loss_dict_dist} # 权重已在 criterion 内部乘过
        
        # B. GT Loss (SetCriterion)
        # 注意: SetCriterion 返回的是 dict，包含了 loss_ce, loss_bbox, loss_giou 等
        # GroundingDINO 的 SetCriterion 通常需要 output 中包含 "pred_logits", "pred_boxes"
        loss_dict_gt = criterion_gt(s_out, targets)
        
        # 过滤需要的 GT Loss (bbox, giou, labels/class)
        # 并应用权重
        loss_dict_gt_weighted = {}
        # 简单的权重映射 (硬编码示例，实际应从 args 读取)
        loss_dict_gt_weighted['loss_ce'] = loss_dict_gt.get('loss_ce', 0) * 1.0 # args.gt_w_class
        loss_dict_gt_weighted['loss_bbox'] = loss_dict_gt.get('loss_bbox', 0) * args.gt_w_bbox
        loss_dict_gt_weighted['loss_giou'] = loss_dict_gt.get('loss_giou', 0) * args.gt_w_giou

        # 6. Total Loss
        losses_dist_sum = sum(loss_dict_dist.values())
        losses_gt_sum = sum(loss_dict_gt_weighted.values())
        
        loss = losses_dist_sum + losses_gt_sum

        # 7. Optimizer Step
        optimizer.zero_grad()
        loss.backward()
        if max_norm > 0:
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm)
        optimizer.step()

        # 8. Logging
        total_loss_val += loss.item()
        
        current_lr = optimizer.param_groups[0]['lr']
        pbar.set_postfix({
            'Loss': f"{loss.item():.4f}",
            'Dist': f"{losses_dist_sum.item():.4f}",
            'GT': f"{losses_gt_sum.item():.4f}",
            'LR': f"{current_lr:.1e}"
        })

    avg_loss = total_loss_val / len(data_loader)
    pbar.write(f"Epoch {epoch} finished. Avg Loss: {avg_loss:.4f}")

def main(args):
    # 1. 环境设置
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    seed = args.seed + torch.distributed.get_rank() if torch.distributed.is_initialized() else args.seed
    torch.manual_seed(seed)
    np.random.seed(seed)
    random.seed(seed)
    
    if not os.path.exists(args.output_dir):
        os.makedirs(args.output_dir)

    # 2. 构建 Teacher (GroundingDINO)
    print("🏗️ Building Teacher...")
    teacher_cfg = SLConfig.fromfile(args.config_file)
    teacher_cfg.device = device
    teacher_model = build_model(teacher_cfg)
    
    # 加载权重
    checkpoint = torch.load(args.teacher_checkpoint, map_location='cpu')
    # 处理可能的 'model' key
    if 'model' in checkpoint:
        state_dict = checkpoint['model']
    else:
        state_dict = checkpoint
    # 简单的键值清理 (remove 'module.')
    state_dict = clean_state_dict(state_dict)
    teacher_model.load_state_dict(state_dict, strict=False)
    teacher_model.to(device)
    
    # 包装 Teacher
    teacher_wrapper = TeacherWrapper(teacher_model)
    # feature_aligner = FeatureAligner(strides=[8, 16, 32], target_stride=32)

    # 3. 构建 Student
    print("🏗️ Building Student...")
    student_model = build_student_model(args)
    
    # --- 关键：Query Embed Initialization ---
    # 将 Teacher 的 Query Embedding 复制给 Student
    # print("🔄 Copying Query Embeddings from Teacher -> Student...")
    # with torch.no_grad():
    #     # Teacher: self.query_embed (nn.Embedding(900, 256))
    #     # Student: self.query_embed (nn.Embedding(900, 256))
    #     student_model.query_embed.weight.copy_(teacher_model.query_embed.weight)
    
    student_model.to(device)

    if args.train_backbone == False:
        for n, p in student_model.backbone.named_parameters():
            p.requires_grad = False
    for n, p in student_model.text_backbone.named_parameters():
        p.requires_grad = False
        
    print(f"✅ Student Params to update: {sum(p.numel() for p in student_model.parameters() if p.requires_grad)}")

    # 4. Data Loader
    # 简单使用 GroundingDINO transforms (需要适配 RefCOCO 格式)
    def make_transforms():
        normalize = T.Compose([
            T.ToTensor(),
            T.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225])
        ])
        return T.Compose([
            T.RandomResize([800], max_size=1333),
            normalize,
        ])
        
    from transformers import AutoTokenizer
    tokenizer = AutoTokenizer.from_pretrained(args.text_encoder_type)
    
    dataset_train = RefCOCODataset(
        img_root=args.coco_img_path,
        ann_file=args.refcoco_ann_path,
        tokenizer=tokenizer,
        transforms=make_transforms()
    )
    
    data_loader_train = DataLoader(
        dataset_train,
        batch_size=args.batch_size,
        shuffle=True,
        num_workers=args.num_workers,
        collate_fn=collate_fn,
        drop_last=True
    )

    # 5. Optimizer & LR Scheduler
    optimizer = build_optimizer(student_model, args)
    lr_scheduler = torch.optim.lr_scheduler.StepLR(optimizer, step_size=args.lr_drop, gamma=0.1)

    # checking
    print("\n🔍 Checking Optimizer Parameters...")
    # 1. 统计优化器中的参数总数
    num_opt_params = sum(p.numel() for group in optimizer.param_groups for p in group['params'])
    
    # 2. 检查是否有 backbone 相关的参数被加入
    backbone_in_opt = False
    print("📋 Sample parameters in Optimizer:")
    
    # 我们通过比对内存地址 (id) 来反查参数名
    param_id_to_name = {id(p): n for n, p in student_model.named_parameters()}
    
    count = 0
    for group in optimizer.param_groups:
        for p in group['params']:
            name = param_id_to_name.get(id(p), "Unknown")
            # 打印前 5 个参数作为示例，或者专门打印 backbone 参数
            if "backbone" in name:
                backbone_in_opt = True
                if count < 5: # 只打印前几个防止刷屏
                    print(f"   ✅ Found in Optimizer: {name} (Shape: {list(p.shape)})")
                    count += 1
    
    if backbone_in_opt:
        print(f"🎉 SUCCESS: Backbone parameters are detected in the optimizer!")
    else:
        print(f"⚠️ WARNING: NO backbone parameters found in optimizer! Check 'requires_grad' or build_optimizer logic.")
    
    print(f"   Total params in optimizer: {num_opt_params / 1e6:.2f}M\n")

    # 6. Loss Functions
    # A. Distillation
    criterion_dist = DistillationLoss(
        weight_fusion=args.dist_w_fusion,
        weight_decoder=args.dist_w_decoder,
        weight_logits=args.dist_w_logits,
        weight_boxes=args.dist_w_boxes,
        temperature=2.0,
        box_score_thresh=0.5
    )
    
    # B. GT Supervision (Standard DETR Loss)
    # 简单配置 Matcher 和 WeightDict
    matcher = HungarianMatcher(cost_class=1.0, cost_bbox=5.0, cost_giou=2.0)
    weight_dict = {'loss_ce': 1.0, 'loss_bbox': args.gt_w_bbox, 'loss_giou': args.gt_w_giou}
    
    # 注意: GroundingDINO 的 SetCriterion 参数可能较多，这里按最简配置
    # num_classes: RefCOCO 视为 binary (前景/背景) ? 
    # GroundingDINO 是 text-conditioned，logits 是 binary sigmoid (Nq, L_txt)
    # SetCriterion 内部通常处理 focal loss。这里 num_classes 传 256 (max text len) 或者 实际类别数？
    # 标准 GD 使用 FocalLoss，不需要 num_classes。但初始化 SetCriterion 可能需要。
    # 假设我们只用 box loss 和最基础的 logits loss
    criterion_gt = SetCriterion(
        num_classes=256, # 占位，实际 GD 是 Language-Aware
        matcher=matcher,
        weight_dict=weight_dict,
        eos_coef=0.1,
        losses=['boxes', 'cardinality'] # 暂时不加 labels，因为 GD 的 label loss 比较复杂 (Focal)
        # 如果你想加 labels，需要确保 student 输出格式和 GD SetCriterion 期望的一致
    )
    criterion_gt.to(device)

    # start_epoch = 0
    # if args.resume:
    #     if args.resume.startswith('https'):
    #         checkpoint = torch.hub.load_state_dict_from_url(
    #             args.resume, map_location='cpu', check_hash=True)
    #     else:
    #         print(f"🔄 Resuming from checkpoint: {args.resume}")
    #         checkpoint = torch.load(args.resume, map_location='cpu', weights_only = False)
        
    #     # 1. 恢复模型权重
    #     student_model.load_state_dict(checkpoint['model'])
        
    #     # 2. 恢复优化器状态
    #     if 'optimizer' in checkpoint and optimizer is not None:
    #         optimizer.load_state_dict(checkpoint['optimizer'])
    #         # 确保优化器状态也在正确的设备上
    #         for state in optimizer.state.values():
    #             for k, v in state.items():
    #                 if isinstance(v, torch.Tensor):
    #                     state[k] = v.to(device)
                        
    #     # 3. 恢复调度器状态
    #     if 'lr_scheduler' in checkpoint and lr_scheduler is not None:
    #         lr_scheduler.load_state_dict(checkpoint['lr_scheduler'])
            
    #     # 4. 恢复 Epoch
    #     if 'epoch' in checkpoint:
    #         start_epoch = checkpoint['epoch'] + 1
    #         print(f"⏩ Loaded checkpoint from epoch {checkpoint['epoch']}. Resuming from epoch {start_epoch}.")

    start_epoch = 0
    
    # 场景 A: 真正的 Resume (中途中断，且配置未变)
    # 仅当你确定前后配置完全一致（都解冻了backbone）时使用
    if args.resume and args.train_backbone: 
        print(f"⚠️ NOTE: You are resuming with backbone training enabled.")
        print(f"   Ensure the checkpoint was also trained with backbone enabled, otherwise optimizer load will fail.")
        # ... 原有的 resume 代码 ...

    # 场景 B: 继承权重进行微调 (从冻结 -> 解冻)
    # 我们复用 --resume 参数，但在加载时做特殊处理
    if args.resume:
        print(f"🔄 Loading checkpoint from {args.resume}")
        checkpoint = torch.load(args.resume, map_location='cpu', weights_only=False)
        
        # 1. 总是加载模型权重 (这是兼容的)
        missing, unexpected = student_model.load_state_dict(checkpoint['model'], strict=False)
        print(f"   Model weights loaded. Missing: {len(missing)}, Unexpected: {len(unexpected)}")
        
        # 2. 关键判断：是否加载优化器？
        # 如果你正在从“冻结”切换到“解冻”，则不能加载优化器
        try:
            optimizer.load_state_dict(checkpoint['optimizer'])
            print("   ✅ Optimizer state loaded successfully.")
            
            # 只有优化器加载成功，才恢复 epoch 和 scheduler
            if 'lr_scheduler' in checkpoint and lr_scheduler is not None:
                lr_scheduler.load_state_dict(checkpoint['lr_scheduler'])
            if 'epoch' in checkpoint:
                start_epoch = checkpoint['epoch'] + 1
                
        except (ValueError, RuntimeError) as e:
            print("   ⚠️ WARNING: Optimizer state mismatch. Skipping optimizer/scheduler loading.")
            print("   👉 This is expected if you just unfrozen the backbone.")
            print("   👉 Training will start from Epoch 0 with fresh optimizer state.")
            # 重置 start_epoch，因为这是一次新的训练阶段
            start_epoch = 0

    # 7. Training Loop
    print("🚀 Start Training...")
    start_time = time.time()
    
    for epoch in range(args.epochs):
        train_one_epoch(
            student_model, teacher_wrapper, 
            criterion_dist, criterion_gt,
            data_loader_train, optimizer, device, epoch,
            args.clip_max_norm
        )
        
        lr_scheduler.step()
        
        if epoch % args.save_freq == 0 or epoch == args.epochs - 1:
            save_checkpoint(args.output_dir, student_model, optimizer, lr_scheduler, epoch, args)

    total_time = time.time() - start_time
    print(f"🏁 Training finished in {str(datetime.timedelta(seconds=int(total_time)))}")

if __name__ == '__main__':
    parser = get_args_parser()
    args = parser.parse_args()
    main(args)