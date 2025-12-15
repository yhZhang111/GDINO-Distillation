python test_teacher.py \
  --config_file /root/autodl-tmp/GroundingDINO/groundingdino/config/GroundingDINO_SwinT_OGC.py \
  --checkpoint_path /root/autodl-tmp/GroundingDINO/weights/groundingdino_swint_ogc.pth \
  --coco_img_path /root/autodl-tmp/refcoco/images2014 \
  --refcoco_ann_path /root/autodl-tmp/refcoco/refcoco_hf/validation.jsonl \
  --batch_size 8