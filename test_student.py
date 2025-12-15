import argparse
import torch
import numpy as np
from tqdm import tqdm
from torch.utils.data import DataLoader

# --- 依赖项 ---
import groundingdino.datasets.transforms as T
from groundingdino.util.utils import clean_state_dict
from groundingdino.util.box_ops import box_cxcywh_to_xyxy, box_iou

# --- 复用 Student 组件 ---
from student.student_model import build_student_model
from student.dataset import RefCOCODataset, collate_fn
from transformers import AutoTokenizer

def get_args():
    parser = argparse.ArgumentParser("Student Evaluation on RefCOCO")
    
    # --- 路径参数 ---
    parser.add_argument('--checkpoint_path', type=str, required=True, help="Path to student checkpoint (.pth)")
    parser.add_argument('--coco_img_path', type=str, required=True, help="COCO images root")
    parser.add_argument('--refcoco_ann_path', type=str, required=True, help="RefCOCO jsonl path (val)")
    
    # --- 模型参数 (必须与训练时保持一致) ---
    # 默认值我填了之前训练脚本里的设定，如果你改过，这里也要改
    parser.add_argument('--num_queries', default=900, type=int)
    parser.add_argument('--hidden_dim', default=256, type=int)
    parser.add_argument('--num_fusion_layers', default=3, type=int)
    parser.add_argument('--num_decoder_layers', default=3, type=int)
    parser.add_argument('--text_input_dim', default=768, type=int)
    parser.add_argument('--text_encoder_type', default='./bert-base-uncased/bert', type=str)
    
    # --- 运行参数 ---
    parser.add_argument('--batch_size', default=8, type=int)
    parser.add_argument('--num_workers', default=4, type=int)
    parser.add_argument('--device', default='cuda', type=str)
    
    return parser.parse_args()

def load_model(args):
    print(f"🏗️ Loading Student Model from {args.checkpoint_path}...")
    
    # 1. 构建模型结构
    model = build_student_model(args)
    
    # 2. 加载权重
    checkpoint = torch.load(args.checkpoint_path, map_location='cpu', weights_only=False)
    if 'model' in checkpoint:
        state_dict = checkpoint['model']
    else:
        state_dict = checkpoint
        
    # 清理 key (去除 module. 等前缀)
    state_dict = clean_state_dict(state_dict)
    
    # 加载参数 (strict=True 确保结构完全匹配)
    model.load_state_dict(state_dict, strict=True)
    model.to(args.device)
    model.eval()
    
    return model

def make_transforms():
    # 【公平性关键】保持与 Teacher 测试完全一致的预处理
    return T.Compose([
        T.RandomResize([800], max_size=1333),
        T.ToTensor(),
        T.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225])
    ])

@torch.no_grad()
def evaluate(model, data_loader, device):
    correct_count = 0
    total_count = 0
    
    print("🚀 Start Evaluation...")
    pbar = tqdm(data_loader, desc="Evaluating")
    
    for batch in pbar:
        # 1. 准备数据 (Student 需要 input_ids 等)
        samples = batch['samples'].to(device)
        input_ids = batch['input_ids'].to(device)
        attention_mask = batch['attention_mask'].to(device)
        token_type_ids = batch['token_type_ids'].to(device) if batch['token_type_ids'] is not None else None
        
        gt_boxes_list = [t.to(device) for t in batch['target_boxes']]

        # 2. 模型推理
        outputs = model(
            samples=samples,
            input_ids=input_ids,
            attention_mask=attention_mask,
            token_type_ids=token_type_ids
        )
        
        pred_logits = outputs['pred_logits'] # [B, 900, 256] (假设与Teacher对齐) 或 [B, 900, 1]
        pred_boxes = outputs['pred_boxes']   # [B, 900, 4]

        # 3. 后处理
        batch_size = pred_logits.shape[0]
        
        for i in range(batch_size):
            logits = pred_logits[i]
            boxes = pred_boxes[i]
            gt_box = gt_boxes_list[i]

            # 计算置信度
            # 如果是二分类 logits (N, 1)，直接 sigmoid
            # 如果是文本对齐 logits (N, 256)，则 sigmoid().max(-1)
            if logits.shape[-1] == 1:
                probs = logits.sigmoid().squeeze(-1)
            else:
                probs = logits.sigmoid().max(dim=-1)[0]
            
            # Top-1 Selection
            top_score, top_idx = probs.max(dim=0)
            top_box = boxes[top_idx]
            
            # IoU 计算 (XYXY)
            pred_xyxy = box_cxcywh_to_xyxy(top_box.unsqueeze(0))
            gt_xyxy = box_cxcywh_to_xyxy(gt_box)
            
            iou = box_iou(pred_xyxy, gt_xyxy)[0][0].item()
            
            if iou >= 0.5:
                correct_count += 1
            total_count += 1
            
        current_acc = correct_count / total_count * 100
        pbar.set_postfix({"Acc@0.5": f"{current_acc:.2f}%"})

    final_acc = correct_count / total_count * 100
    print(f"\n📊 Student Evaluation Results:")
    print(f"   - Total Samples: {total_count}")
    print(f"   - Correct (IoU>=0.5): {correct_count}")
    print(f"   - Accuracy (Recall@1): {final_acc:.2f}%")

def main():
    args = get_args()
    
    # 1. 加载模型
    model = load_model(args)
    
    # 2. 准备数据 (使用 Validation Set)
    tokenizer = AutoTokenizer.from_pretrained(args.text_encoder_type)
    
    dataset_val = RefCOCODataset(
        img_root=args.coco_img_path, # 指向包含 train2014/val2014 的父目录
        ann_file=args.refcoco_ann_path,
        tokenizer=tokenizer,
        transforms=make_transforms(),
        split='val'
    )
    
    data_loader_val = DataLoader(
        dataset_val,
        batch_size=args.batch_size,
        shuffle=False,
        num_workers=args.num_workers,
        collate_fn=collate_fn
    )
    
    # 3. 执行测试
    evaluate(model, data_loader_val, args.device)

if __name__ == "__main__":
    main()