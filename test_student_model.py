import math
import torch
import argparse
from groundingdino.util.misc import NestedTensor

try:
    from student.student_model import build_student_model
except ImportError:
    print("Error: cant find student module, please make sure the file is correct (student/student_model.py)")
    exit(1)

def get_test_args():
    args = argparse.Namespace(
        # basic setting
        hidden_dim = 256,
        num_queries = 900,
        dropout=0.1,

        # backbone
        train_backbone = False,

        # text encoder
        text_encoder_type='bert-base-uncased',

        # fusion
        nheads = 8,
        num_fusion_layers=3,      # 学生模型设为3层
        dim_feedforward=1024,
        drop_path=0.1,

        # decoder
        num_decoder_layers=3,     # 学生模型设为3层
        pre_norm=True,
        transformer_activation='relu',
    )
    return args

def test_pipeline():
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f'using device: {device}')

    # contstruct mdoel
    args = get_test_args()
    print('building Student model...')

    try:
        model = build_student_model(args)
        model.to(device)
        model.train()
        print('Model built successfully.')
    except Exception as e:
        print(f'model build failed: {e}')
        raise e
    
    # data
    print('generating dummy data...')
    bs = 2
    img_h, img_w=800, 1066
    seq_len=30
    
    image_tensor = torch.randn(bs, 3, img_h, img_w).to(device)
    mask = torch.zeros((bs, img_h, img_w), dtype=torch.bool).to(device)
    samples=NestedTensor(image_tensor, mask)

    input_ids=torch.randint(0, 30522, (bs, seq_len)).to(device) # input_ids: [Batch, Seq_Len] (Range: 0~30522)
    attn_mask = torch.ones((bs, seq_len), dtype=torch.long).to(device) # attention_mask: [Batch, Seq_Len] (1=Valid, 0=Padding)
    token_type_ids = torch.zeros((bs, seq_len), dtype=torch.long).to(device) # token_type_ids: [Batch, Seq_Len] (Usually 0 for single sentence)

    # forwarding
    print('running forward pass...')
    try:
        outputs = model(
            samples = samples,
            input_ids = input_ids,
            attention_mask = attn_mask,
            token_type_ids = token_type_ids
        )
        print('forward pass successful.')
    except Exception as e:
        print(f"Forward Pass failed: {e}")
        raise e
    
    # 5. 验证输出维度 (Output Shapes Verification)
    print("\nVerifying Output Shapes:")
    feat_h = math.ceil(img_h / 32)
    feat_w = math.ceil(img_w / 32)
    expected_feat_len = feat_h * feat_w

    # A. 最终预测 (Final Predictions)
    pred_logits = outputs['pred_logits']
    pred_boxes = outputs['pred_boxes']

    print(f"  - pred_logits: {tuple(pred_logits.shape)}")
    assert pred_logits.shape == (bs, args.num_queries, seq_len), \
        f"Shape Mismatch! Expected ({bs}, {args.num_queries}, {seq_len})"
    
    print(f"  - pred_boxes : {tuple(pred_boxes.shape)}")
    assert pred_boxes.shape == (bs, args.num_queries, 4), \
        f"Shape Mismatch! Expected ({bs}, {args.num_queries}, 4)"
    
    # B. 蒸馏用中间特征 (Distillation Features)
    fusion_v = outputs['fusion_output_v']
    decoder_hs = outputs['decoder_hidden_states']

    print(f"  - fusion_output_v (ResNet Stride 32): {tuple(fusion_v.shape)}")
    assert fusion_v.shape == (bs, expected_feat_len, args.hidden_dim), \
        f"Shape Mismatch! Expected ({bs}, {expected_feat_len}, {args.hidden_dim})"
        
    print(f"  - decoder_hidden_states: {tuple(decoder_hs.shape)}")
    assert decoder_hs.shape == (args.num_decoder_layers, bs, args.num_queries, args.hidden_dim), \
        f"Shape Mismatch! Expected ({args.num_decoder_layers}, {bs}, {args.num_queries}, {args.hidden_dim})"

    # C. 辅助预测 (Aux Outputs for Deep Supervision)
    if 'aux_outputs' in outputs:
        print(f"  - aux_outputs len: {len(outputs['aux_outputs'])}")
        assert len(outputs['aux_outputs']) == args.num_decoder_layers - 1, \
            "Aux outputs length mismatch!"

    print("\nTest Passed! Model is ready for training logic implementation.")

if __name__ == '__main__':
    test_pipeline()