import torch
import torch.nn.functional as F

try:
    from student.distillation_loss import DistillationLoss
except ImportError:
    print("Error: cant find loss module, please make sure the file is correct (student/distillation_loss.py)")
    exit(1)

def test_loss_logic():
    print("🧪 Testing DistillationLoss Logic...")

    # init setting
    bs = 2
    num_queries = 10
    hidden_dim = 256
    seq_len = 50
    num_classes = 30
    student_layers = 3
    teacher_layers = 6

    # dummy data
    # student output
    s_out = {
        'fusion_output_v': torch.randn(bs, seq_len, hidden_dim),
        'decoder_hidden_states': torch.randn(student_layers, bs, num_queries, hidden_dim),
        'pred_logits': torch.randn(bs, num_queries, num_classes), # Logits
        'pred_boxes': torch.rand(bs, num_queries, 4).clamp(0.1, 0.9) # Sigmoid后的坐标
    }

    # Teacher Outputs (Detach状态)
    t_out = {
        'fusion_output_v': torch.randn(bs, seq_len, hidden_dim),
        'decoder_hidden_states': torch.randn(teacher_layers, bs, num_queries, hidden_dim),
        'pred_logits': torch.randn(bs, num_queries, num_classes) * 5, # 放大Logits让分布更尖锐
        'pred_boxes': torch.rand(bs, num_queries, 4).clamp(0.1, 0.9)
    }

    fusion_mask = torch.ones(bs, seq_len)
    fusion_mask[:, seq_len//2:] = 0

    # init loss
    criterion = DistillationLoss(
        weight_fusion=1.0,
        weight_decoder=1.0,
        weight_logits=2.0,
        weight_boxes=5.0,
        temperature=2.0,
        box_score_thresh=0.5
    )

    print("\n🏃 Running Loss Forward...")
    # 手动制造一个高置信度的 Teacher Query，确保触发 Box Loss
    # 将 Teacher 第0个Query的logit设为极大
    t_out['pred_logits'][:, 0, :] = 10.0 

    losses = criterion(s_out, t_out, fusion_mask=fusion_mask)
    print("\n📊 Loss Results:")
    total_loss = 0
    for k, v in losses.items():
        print(f"  - {k}: {v.item():.4f}")
        total_loss += v
        
        # 检查是否出现 NaN 或 Inf
        assert not torch.isnan(v), f"❌ Loss {k} contains NaN!"
        assert not torch.isinf(v), f"❌ Loss {k} contains Inf!"

    print(f"  - Total Loss (Sum): {total_loss.item():.4f}")

    # A. 检查 Decoder 层对齐
    # Student(3) 应该对齐 Teacher(6) 的最后3层
    s_hs = s_out['decoder_hidden_states']
    t_hs_sliced = t_out['decoder_hidden_states'][-student_layers:]
    expected_dec_loss = F.mse_loss(s_hs, t_hs_sliced) * criterion.weight_decoder
    
    real_dec_loss = losses['loss_distill_decoder']
    diff = abs(real_dec_loss.item() - expected_dec_loss.item())
    
    if diff < 1e-5:
        print("  ✅ Decoder Layer Alignment (Student 3 -> Teacher last 3): PASS")
    else:
        print(f"  ❌ Decoder Layer Alignment FAILED! Diff: {diff}")

    # B. 检查 Box Loss 是否被触发 (Teacher有高置信度目标)
    if 'loss_distill_boxes' in losses and losses['loss_distill_boxes'] > 0:
        print("  ✅ Foreground Box Filtering: PASS (Box loss computed)")
    else:
        print("  ⚠️ Foreground Box Filtering: WARNING (Box loss is 0, check threshold logic)")

    print("\n🎉 Loss Module Test Finished!")

if __name__ == '__main__':
    test_loss_logic()