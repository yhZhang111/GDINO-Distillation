import argparse
import torch
import numpy as np
from tqdm import tqdm
from torch.utils.data import DataLoader

# --- GroundingDINO 依赖 ---
import groundingdino.datasets.transforms as T
from groundingdino.util.slconfig import SLConfig
from groundingdino.models import build_model
from groundingdino.util.utils import clean_state_dict
from groundingdino.util.box_ops import box_cxcywh_to_xyxy, box_iou

# --- 复用我们写好的 Dataset ---
from student.dataset import RefCOCODataset, collate_fn
from transformers import AutoTokenizer

def get_args():
    parser = argparse.ArgumentParser("GroundingDINO Evaluation on RefCOCO")
    
    parser.add_argument('--config_file', type=str, required=True, help="Path to GroundingDINO config (Swin-T)")
    parser.add_argument('--checkpoint_path', type=str, required=True, help="Path to weights (groundingdino_swint_ogc.pth)")
    parser.add_argument('--coco_img_path', type=str, required=True, help="COCO images root")
    parser.add_argument('--refcoco_ann_path', type=str, required=True, help="RefCOCO jsonl path (val/test)")
    
    parser.add_argument('--batch_size', default=8, type=int)
    parser.add_argument('--num_workers', default=4, type=int)
    parser.add_argument('--device', default='cuda', type=str)
    
    return parser.parse_args()

def load_model(args):
    print(f"🏗️ Loading GroundingDINO from {args.checkpoint_path}...")
    cfg = SLConfig.fromfile(args.config_file)
    cfg.device = args.device
    model = build_model(cfg)
    
    checkpoint = torch.load(args.checkpoint_path, map_location='cpu')
    if 'model' in checkpoint:
        state_dict = checkpoint['model']
    else:
        state_dict = checkpoint
        
    model.load_state_dict(clean_state_dict(state_dict), strict=False)
    model.to(args.device)
    model.eval()
    return model

def make_transforms():
    # 测试时的 Transform：保持与训练一致的 Resize 逻辑
    # Resize: 短边 -> 800, 长边不超过 1333
    # Normalize: 标准 ImageNet 参数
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
    # 使用 tqdm 显示进度
    pbar = tqdm(data_loader, desc="Evaluating")
    
    for batch in pbar:
        # 1. 准备数据
        samples = batch['samples'].to(device)
        captions = batch['texts'] # Teacher 需要原始文本
        
        # GroundingDINO 的 transforms 已经把 target_boxes 归一化并转为 CXCYWH
        # 但 batch['target_boxes'] 是一个 List[Tensor]，我们需要处理一下
        gt_boxes_list = [t.to(device) for t in batch['target_boxes']]

        # 2. 模型推理
        outputs = model(samples, captions=captions)
        
        pred_logits = outputs['pred_logits'] # [B, 900, 256]
        pred_boxes = outputs['pred_boxes']   # [B, 900, 4] (Norm CXCYWH)

        # 3. 后处理与评估
        batch_size = pred_logits.shape[0]
        
        for i in range(batch_size):
            # A. 获取第 i 个样本的预测
            logits = pred_logits[i] # [900, 256]
            boxes = pred_boxes[i]   # [900, 4]
            gt_box = gt_boxes_list[i] # [1, 4] (假设 RefCOCO 只有一个目标)
            
            # B. 选择 Top-1 预测框
            # Logits 是 Sigmoid 之前的，先 Sigmoid 转概率
            # 这里的 256 维对应文本的 Tokens。
            # 我们取 max(dim=-1) 代表“该 Query 匹配文本中任意词的最高置信度”
            probs = logits.sigmoid().max(dim=-1)[0] # [900]
            
            # 找到最大概率的索引
            top_score, top_idx = probs.max(dim=0)
            
            top_box = boxes[top_idx] # [4] (Norm CXCYWH)
            
            # C. 计算 IoU
            # 转换 pred 和 gt 为 XYXY 格式 (归一化坐标下直接算即可)
            # unsqueeze(0) 是为了变成 [1, 4] 以匹配 box_iou 输入要求
            pred_xyxy = box_cxcywh_to_xyxy(top_box.unsqueeze(0))
            gt_xyxy = box_cxcywh_to_xyxy(gt_box) # gt_box 本身就是 [1, 4]
            
            iou = box_iou(pred_xyxy, gt_xyxy)[0][0].item()
            
            # D. 统计
            if iou >= 0.5:
                correct_count += 1
            total_count += 1
            
        # 实时更新进度条上的准确率
        current_acc = correct_count / total_count * 100
        pbar.set_postfix({"Acc@0.5": f"{current_acc:.2f}%"})

    final_acc = correct_count / total_count * 100
    print(f"\n📊 Evaluation Results:")
    print(f"   - Total Samples: {total_count}")
    print(f"   - Correct (IoU>=0.5): {correct_count}")
    print(f"   - Accuracy (Recall@1): {final_acc:.2f}%")
    
    return final_acc

def main():
    args = get_args()
    
    # 1. 加载模型
    model = load_model(args)
    
    # 2. 准备数据
    tokenizer = AutoTokenizer.from_pretrained('./bert-base-uncased/bert')
    dataset_val = RefCOCODataset(
        img_root=args.coco_img_path,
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
    
    # 3. 开始测试
    evaluate(model, data_loader_val, args.device)

if __name__ == "__main__":
    main()