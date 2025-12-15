python train_student_gt.py \
  --coco_img_path /root/autodl-tmp/refcoco/images2014/train2014/train2014 \
  --refcoco_ann_path /root/autodl-tmp/refcoco/refcoco_hf/train.jsonl \
  --output_dir output_student_gt \
  --batch_size 16 \
  --epochs 10
#   --resume