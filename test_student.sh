# python test_student.py \
#   --checkpoint_path /root/autodl-tmp/GroundingDINO/output_student_gt/checkpoint_epoch_09.pth \
#   --coco_img_path /root/autodl-tmp/refcoco/images2014 \
#   --refcoco_ann_path /root/autodl-tmp/refcoco/refcoco_hf/validation.jsonl \
#   --batch_size 8

python test_student.py \
  --checkpoint_path /root/autodl-tmp/GroundingDINO/output_distill/checkpoint_epoch_08_withbackbone.pth \
  --coco_img_path /root/autodl-tmp/refcoco/images2014 \
  --refcoco_ann_path /root/autodl-tmp/refcoco/refcoco_hf/validation.jsonl \
  --batch_size 8