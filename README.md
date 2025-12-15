# distillation practice v0
- 手搓的student：resnet50 + bert，fusion部分是Biattention，解码部分采用了detr的learnable query
- student的效果目前比较拉，可能是setting的问题，也可能是训练的epoch太少了(7个)