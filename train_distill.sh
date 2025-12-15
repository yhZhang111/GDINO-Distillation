python train_distillation.py \
  --config_file /root/autodl-tmp/GroundingDINO/groundingdino/config/GroundingDINO_SwinT_OGC.py \
  --teacher_checkpoint /root/autodl-tmp/GroundingDINO/weights/groundingdino_swint_ogc.pth \
  --coco_img_path /root/autodl-tmp/refcoco/images2014 \
  --refcoco_ann_path /root/autodl-tmp/refcoco/refcoco_hf/train.jsonl \
  --batch_size 4 \
  --epochs 15 \
  --resume /root/autodl-tmp/GroundingDINO/output_distill/checkpoint_epoch_06.pth