import torch
from torch import nn
from scipy.optimize import linear_sum_assignment
from groundingdino.util.box_ops import box_cxcywh_to_xyxy, generalized_box_iou

class HungarianMatcher(nn.Module):
    def __init__(self, cost_class: float = 1, cost_bbox: float = 1, cost_giou: float = 1):
        super().__init__()
        self.cost_class = cost_class
        self.cost_bbox = cost_bbox
        self.cost_giou = cost_giou
        assert cost_class != 0 or cost_bbox != 0 or cost_giou != 0, "all costs cant be 0"

    @torch.no_grad()
    def forward(self, outputs, targets):
        """
        Args:
            outputs: dict with "pred_logits" [B, Nq, C] and "pred_boxes" [B, Nq, 4]
            targets: list of dicts (len=B), each with "labels" and "boxes"
        Returns:
            list of tuples: [(index_i, index_j)] where:
                - index_i is the selected queries indices
                - index_j is the selected targets indices
        """
        bs, num_queries = outputs["pred_logits"].shape[:2]

        # 1. Flatten Batch (将 Batch 展平，统一处理)
        # [B*Nq, C]
        out_prob = outputs["pred_logits"].flatten(0, 1).sigmoid() 
        # [B*Nq, 4]
        out_bbox = outputs["pred_boxes"].flatten(0, 1)  

        # Concat Target Labels and Boxes
        # GroundingDINO 的 labels 比较特殊，这里假设 targets['labels'] 是有效的
        # targets 是一个 list，我们需要把里面的 Tensor 拼起来
        tgt_ids = torch.cat([v["labels"] for v in targets])
        tgt_bbox = torch.cat([v["boxes"] for v in targets])

        # 2. Compute Costs
        # A. Classification Cost (Focal Loss style: alpha=0.25, gamma=2.0)
        # neg_cost_class = (1 - alpha) * (out_prob ** gamma) * (-log(1 - out_prob))
        # pos_cost_class = alpha * ((1 - out_prob) ** gamma) * (-log(out_prob))
        # Cost = pos_cost - neg_cost (approx logic for matching)
        
        # 简化版 Class Cost (直接取对应类别的概率负值，概率越高 Cost 越低)
        # out_prob: [Batch*NumQueries, NumClasses]
        # tgt_ids: [TotalTargets]
        # 我们只关心 target 对应类别的预测概率
        alpha = 0.25
        gamma = 2.0
        neg_cost_class = (1 - alpha) * (out_prob ** gamma) * (-(1 - out_prob + 1e-8).log())
        pos_cost_class = alpha * ((1 - out_prob) ** gamma) * (-(out_prob + 1e-8).log())
        
        # cost_class: [Batch*NumQueries, TotalTargets]
        # 这里的实现略复杂，针对 binary (fg/bg) 或 multiclass
        # 简单起见，假设 out_prob 最后一维就是类别置信度，或者我们取 target 对应 index 的 prob
        # 为了兼容通用性，这里使用完整的 Focal Cost Matrix
        cost_class = pos_cost_class[:, tgt_ids] - neg_cost_class[:, tgt_ids]

        # B. Box L1 Cost
        # L1 distances: [Batch*NumQueries, TotalTargets]
        cost_bbox = torch.cdist(out_bbox, tgt_bbox, p=1)

        # C. GIoU Cost
        # generalized_box_iou returns [N, M] iou matrix
        cost_giou = -generalized_box_iou(box_cxcywh_to_xyxy(out_bbox), box_cxcywh_to_xyxy(tgt_bbox))

        # 3. Final Cost Matrix
        C = self.cost_bbox * cost_bbox + self.cost_class * cost_class + self.cost_giou * cost_giou
        C = C.view(bs, num_queries, -1).cpu()

        # 4. Hungarian Assignment
        sizes = [len(v["boxes"]) for v in targets]
        indices = [linear_sum_assignment(c[i]) for i, c in enumerate(C.split(sizes, -1))]
        
        # 返回匹配索引 [(pred_idx, target_idx), ...]
        return [(torch.as_tensor(i, dtype=torch.int64), torch.as_tensor(j, dtype=torch.int64)) for i, j in indices]