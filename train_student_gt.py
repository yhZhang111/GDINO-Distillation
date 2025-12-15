import os
import argparse
import datetime
import random
import time
import torch
import numpy as np
from torch.utils.data import DataLoader
from tqdm import tqdm

# --- 导入 GroundingDINO 依赖 ---
import groundingdino.datasets.transforms as T
from groundingdino.util.misc import collate_fn as gd_collate_fn
from groundingdino.util.utils import clean_state_dict

# --- 导入 Student 模块 (复用) ---
from student.student_model import build_student_model
from student.dataset import RefCOCODataset, collate_fn
# 注意：不再导入 DistillationLoss 和 teacher_utils
from student.matcher import HungarianMatcher
from student.criterion import SetCriterion

def get_args_parser():
    parser = argparse.ArgumentParser('Student GT-Only Training', add_help=False)
    
    # --- 路径配置 (移除 Teacher 相关) ---
    parser.add_argument('--coco_img_path', type=str, required=True, help="COCO images root")
    parser.add_argument('--refcoco_ann_path', type=str, required=True, help="RefCOCO jsonl path")
    parser.add_argument('--output_dir', default='output_student_gt', help='path to save checkpoints')
    parser.add_argument('--resume', default='', help='resume from checkpoint path')
    
    # --- 训练参数 ---
    parser.add_argument('--batch_size', default=4, type=int)
    parser.add_argument('--lr', default=1e-4, type=float)
    parser.add_argument('--weight_decay', default=1e-4, type=float)
    parser.add_argument('--epochs', default=10, type=int)
    parser.add_argument('--lr_drop', default=7, type=int)
    parser.add_argument('--clip_max_norm', default=0.1, type=float)
    parser.add_argument('--save_freq', default=1, type=int)
    parser.add_argument('--seed', default=42, type=int)
    parser.add_argument('--num_workers', default=4, type=int)

    # --- Student 模型配置 ---
    parser.add_argument('--num_queries', default=900, type=int)
    parser.add_argument('--hidden_dim', default=256, type=int)
    parser.add_argument('--num_fusion_layers', default=3, type=int)
    parser.add_argument('--num_decoder_layers', default=3, type=int)
    parser.add_argument('--text_input_dim', default=768, type=int)
    parser.add_argument('--text_encoder_type', default='/root/autodl-tmp/GroundingDINO/bert-base-uncased/bert', type=str)
    
    # --- Backbone 配置 ---
    parser.add_argument('--train_backbone', action='store_true', help="Whether to train the visual backbone")
    
    # --- GT 监督权重 ---
    # 稍微调高一点权重，因为现在是唯一的信号来源
    parser.add_argument('--gt_w_class', default=2.0, type=float)
    parser.add_argument('--gt_w_bbox', default=5.0, type=float)
    parser.add_argument('--gt_w_giou', default=2.0, type=float)

    return parser

def build_optimizer(model, args):
    """
    构建优化器
    如果 args.train_backbone 为 False，则只训练头部和融合层
    """
    param_dicts = []
    
    # 定义需要训练的模块关键字
    trainable_modules = ["fusion_module", "decoder", "text_proj", "query_embed", "class_embed", "bbox_embed"]
    
    for name, p in model.named_parameters():
        if not p.requires_grad:
            continue
            
        # 1. 如果指定了训练 backbone，则放行所有 requires_grad=True 的参数
        if args.train_backbone:
             param_dicts.append({"params": [p], "lr": args.lr})
             continue

        # 2. 如果不训练 backbone (默认冻结)，则只放行白名单模块
        is_trainable_head = any(m in name for m in trainable_modules)
        
        # 再次确认排除 backbone (以防万一)
        is_backbone = "backbone" in name or "body" in name or "input_stem" in name
        
        if is_trainable_head and not is_backbone:
            param_dicts.append({"params": [p], "lr": args.lr})
            
    optimizer = torch.optim.AdamW(param_dicts, lr=args.lr, weight_decay=args.weight_decay)
    return optimizer

def save_checkpoint(output_dir, model, optimizer, lr_scheduler, epoch, args):
    checkpoint_path = os.path.join(output_dir, f'checkpoint_epoch_{epoch:02d}.pth')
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
    model, criterion_gt, 
    data_loader, optimizer, device, epoch, max_norm, 
    gt_weights # 传入权重字典
):
    model.train()
    criterion_gt.train()
    
    total_loss_val = 0
    
    pbar = tqdm(data_loader, desc=f"Epoch {epoch}", leave=True)
    
    for i, batch in enumerate(pbar):
        samples = batch['samples'].to(device)
        input_ids = batch['input_ids'].to(device)
        attention_mask = batch['attention_mask'].to(device)
        token_type_ids = batch['token_type_ids'].to(device) if batch['token_type_ids'] is not None else None
        
        # 构造 Targets
        targets = []
        for t_box in batch['target_boxes']:
            targets.append({
                'boxes': t_box.to(device),
                'labels': torch.tensor([0], dtype=torch.long).to(device)
            })

        # --- Student Forward ---
        s_out = model(
            samples=samples,
            input_ids=input_ids,
            attention_mask=attention_mask,
            token_type_ids=token_type_ids
        )
        
        # --- GT Loss Calculation ---
        loss_dict = criterion_gt(s_out, targets)
        
        # 加权求和
        losses_sum = 0
        loss_log = {}
        
        if 'loss_ce' in loss_dict:
            w_ce = loss_dict['loss_ce'] * gt_weights['loss_ce']
            losses_sum += w_ce
            loss_log['ce'] = loss_dict['loss_ce'].item()
            
        if 'loss_bbox' in loss_dict:
            w_bbox = loss_dict['loss_bbox'] * gt_weights['loss_bbox']
            losses_sum += w_bbox
            loss_log['bbox'] = loss_dict['loss_bbox'].item()
            
        if 'loss_giou' in loss_dict:
            w_giou = loss_dict['loss_giou'] * gt_weights['loss_giou']
            losses_sum += w_giou
            loss_log['giou'] = loss_dict['loss_giou'].item()

        # Optimizer Step
        optimizer.zero_grad()
        losses_sum.backward()
        if max_norm > 0:
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm)
        optimizer.step()

        # Logging
        total_loss_val += losses_sum.item()
        current_lr = optimizer.param_groups[0]['lr']
        
        # 简化 Log 显示
        pbar.set_postfix({
            'Loss': f"{losses_sum.item():.4f}",
            'CE': f"{loss_log.get('ce', 0):.3f}",
            'Box': f"{loss_log.get('bbox', 0):.3f}",
            'GIoU': f"{loss_log.get('giou', 0):.3f}",
            'LR': f"{current_lr:.1e}"
        })

    avg_loss = total_loss_val / len(data_loader)
    pbar.write(f"Epoch {epoch} finished. Avg Loss: {avg_loss:.4f}")

def main(args):
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    seed = args.seed
    torch.manual_seed(seed)
    np.random.seed(seed)
    random.seed(seed)
    
    if not os.path.exists(args.output_dir):
        os.makedirs(args.output_dir)

    # 1. 构建 Student (不加载 Teacher)
    print("🏗️ Building Student Model (GT Only)...")
    model = build_student_model(args)
    model.to(device)

    # 2. 处理 Backbone 冻结逻辑
    # 默认 Student Model 初始化时可能全开了 grad，根据 args 决定是否冻结
    if not args.train_backbone:
        print("❄️ Freezing Vision and Text Backbones...")
        for n, p in model.backbone.named_parameters():
            p.requires_grad = False
        for n, p in model.text_backbone.named_parameters():
            p.requires_grad = False
    else:
        print("🔥 Training Backbones (Fine-tuning)...")
    
    # 打印可训练参数量
    n_parameters = sum(p.numel() for p in model.parameters() if p.requires_grad)
    print(f"✅ Trainable Parameters: {n_parameters / 1e6:.2f}M")

    # 3. Data Loader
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

    # 4. Optimizer & Scheduler
    optimizer = build_optimizer(model, args)
    lr_scheduler = torch.optim.lr_scheduler.StepLR(optimizer, step_size=args.lr_drop, gamma=0.1)

    # 5. Loss & Matcher
    matcher = HungarianMatcher(cost_class=1.0, cost_bbox=5.0, cost_giou=2.0)
    
    # 传递给 SetCriterion 的权重字典 (用于内部逻辑，虽然我们也手动加权了)
    weight_dict = {'loss_ce': args.gt_w_class, 'loss_bbox': args.gt_w_bbox, 'loss_giou': args.gt_w_giou}
    
    criterion_gt = SetCriterion(
        num_classes=256, # 占位
        matcher=matcher,
        weight_dict=weight_dict,
        eos_coef=0.1,
        # 明确指定我们需要计算哪些 Loss
        losses=['labels', 'boxes', 'cardinality'] 
    )
    criterion_gt.to(device)
    
    # 6. Resume Logic
    start_epoch = 0
    if args.resume:
        if os.path.isfile(args.resume):
            print(f"🔄 Resuming from {args.resume}")
            checkpoint = torch.load(args.resume, map_location='cpu')
            model.load_state_dict(checkpoint['model'])
            if 'optimizer' in checkpoint and optimizer is not None:
                optimizer.load_state_dict(checkpoint['optimizer'])
            if 'lr_scheduler' in checkpoint and lr_scheduler is not None:
                lr_scheduler.load_state_dict(checkpoint['lr_scheduler'])
            if 'epoch' in checkpoint:
                start_epoch = checkpoint['epoch'] + 1
        else:
            print(f"⚠️ Checkpoint not found: {args.resume}")

    # 7. Training Loop
    print("🚀 Start Training (GT Only)...")
    start_time = time.time()
    
    for epoch in range(start_epoch, args.epochs):
        # 传递权重给 train_one_epoch
        gt_weights = {
            'loss_ce': args.gt_w_class, 
            'loss_bbox': args.gt_w_bbox, 
            'loss_giou': args.gt_w_giou
        }
        
        train_one_epoch(
            model, criterion_gt, 
            data_loader_train, optimizer, device, epoch,
            args.clip_max_norm, gt_weights
        )
        
        lr_scheduler.step()
        
        if epoch % args.save_freq == 0 or epoch == args.epochs - 1:
            save_checkpoint(args.output_dir, model, optimizer, lr_scheduler, epoch, args)

    total_time = time.time() - start_time
    print(f"🏁 Training finished in {str(datetime.timedelta(seconds=int(total_time)))}")

if __name__ == '__main__':
    parser = get_args_parser()
    args = parser.parse_args()
    main(args)