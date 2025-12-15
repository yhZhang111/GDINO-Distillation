import os
import ast
import json
import torch
from torch.utils.data import Dataset
from PIL import Image
import torchvision.transforms.functional as F
from groundingdino.util.misc import NestedTensor, nested_tensor_from_tensor_list
from transformers import AutoTokenizer
from  tqdm import*

# class RefCOCODataset(Dataset):
#     def __init__(
#             self, 
#             img_root, 
#             ann_file, 
#             tokenizer, 
#             max_tokens=256, 
#             transforms=None,
#             split='train'
#     ):
#         self.img_root = img_root
#         self.tokenizer = tokenizer
#         self.max_tokens = max_tokens
#         self.transforms = transforms

#         self.samples = []
#         print(f"Loading annotations from {ann_file}...")

#         with open(ann_file, 'r') as f:
#             for line in tqdm(f):
#                 try:
#                     entry = ast.literal_eval(line.strip())
#                 except Exception as e:
#                     print(f"Error parsing line: {line[:50]}... Error: {e}")
#                     continue

#                 image_id = entry['image_id']
#                 try:
#                     raw_info = json.loads(entry['raw_image_info'])
#                     width = raw_info['width']
#                     height = raw_info['height']
#                 except:
#                     width, height = None, None
                
#                 bbox_xyxy = entry['bbox']
#                 for sent_entry in entry['sentences']:
#                     text = sent_entry['sent']
#                     self.samples.append({
#                         'image_id': image_id,
#                         'text': text,
#                         'bbox': bbox_xyxy, # XYXY absolute
#                         'width': width,
#                         'height': height
#                     })

#         print(f"Loaded {len(self.samples)} samples after flattening.")

#     def __len__(self):
#         return len(self.samples)

#     def __getitem__(self, index):
#         item = self.samples[index]

#         image_filename = f"COCO_train2014_{item['image_id']:012d}.jpg"
#         if not os.path.exists(os.path.join(self.img_root, image_filename)):
#             image_filename = f"COCO_val2014_{item['image_id']:012d}.jpg"

#         image_path = os.path.join(self.img_root, image_filename)

#         try:
#             image = Image.open(image_path).convert("RGB")
#         except FileNotFoundError:
#             print(f"Warning: Image not found {image_path}. Skipping...")
#             # 简单的容错：随机返回另一个样本
#             return self.__getitem__((index + 1) % len(self))
        
#         w,h = image.size
#         if item['width'] is None:
#             item['width'], item['height'] = w, h

#         target = {
#             "boxes": torch.tensor([item['bbox']], dtype=torch.float32), # [1, 4]
#             # 为了兼容 GroundingDINO transforms，我们需要 orig_size
#             "orig_size": torch.tensor([h, w]), 
#             "size": torch.tensor([h, w])
#         }

#         # apply transform: resize, normalize, convert to tensor
#         if self.transforms is not None:
#             image, target = self.transforms(image, target)

#         # tokenizing
#         caption = item['text']
#         if not caption.strip().endswith("."):
#             caption = caption.strip() + "."
            
#         # tokenizer 会自动添加[CLS]和[SEP]
#         tokenized = self.tokenizer(
#             caption,
#             padding = 'max_length',
#             max_length = self.max_tokens,
#             truncation = True,
#             return_tensors="pt"
#         )

#         return {
#             "image": image,                 # Tensor [3, H, W]
#             "input_ids": tokenized.input_ids.squeeze(0),         # [Max_Len]
#             "attention_mask": tokenized.attention_mask.squeeze(0), # [Max_Len]
#             "token_type_ids": tokenized.token_type_ids.squeeze(0) if 'token_type_ids' in tokenized else None,
#             "target_boxes": target['boxes'], # [1, 4] (CXCYWH Normalized)
#             "text": caption # 原始文本，用于 debug
#         }

class RefCOCODataset(Dataset):
    def __init__(
        self, 
        img_root, 
        ann_file, 
        tokenizer, 
        max_tokens=256, 
        transforms=None,
        split='train'
    ):
        self.img_root = img_root # 这里预期传入 .../refcoco/images2014
        self.tokenizer = tokenizer
        self.max_tokens = max_tokens
        self.transforms = transforms
        
        self.samples = []
        print(f"Loading annotations from {ann_file}...")
        
        with open(ann_file, 'r') as f:
            for line in f:
                try:
                    entry = ast.literal_eval(line.strip())
                except Exception as e:
                    continue
                
                image_id = entry['image_id']
                
                # 尝试解析宽高
                try:
                    raw_info = json.loads(entry['raw_image_info'])
                    width = raw_info['width']
                    height = raw_info['height']
                except:
                    width, height = None, None

                bbox_xyxy = entry['bbox']
                
                for sent_entry in entry['sentences']:
                    text = sent_entry['sent']
                    self.samples.append({
                        'image_id': image_id,
                        'text': text,
                        'bbox': bbox_xyxy,
                        'width': width,
                        'height': height
                    })
        print(f"Loaded {len(self.samples)} samples.")

    def _get_image_path(self, image_id):
        """
        核心修复：自动在 train2014 和 val2014 两个文件夹中搜索图片
        """
        # 可能性 1: 图片在 train2014 文件夹中，且文件名包含 train2014
        # 路径结构: img_root/train2014/train2014/COCO_train2014_xxxxxxxxxxxx.jpg
        path_train = os.path.join(
            self.img_root, 
            "train2014", "train2014", 
            f"COCO_train2014_{image_id:012d}.jpg"
        )

        # 可能性 2: 图片在 val2014 文件夹中，且文件名包含 val2014
        # 路径结构: img_root/val2014/val2014/COCO_val2014_xxxxxxxxxxxx.jpg
        path_val = os.path.join(
            self.img_root, 
            "val2014", "val2014", 
            f"COCO_val2014_{image_id:012d}.jpg"
        )

        # 检查文件是否存在
        if os.path.exists(path_train):
            return path_train
        elif os.path.exists(path_val):
            return path_val
        else:
            # 如果都找不到，打印错误路径帮助调试
            # print(f"Missing: {path_train} OR {path_val}")
            return None

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, idx):
        item = self.samples[idx]
        
        # 使用新的搜索逻辑
        image_path = self._get_image_path(item['image_id'])
        
        if image_path is None:
            # 容错机制：找不到图就跳过，随机换一张 (避免训练/测试中断)
            # print(f"Warning: Image {item['image_id']} not found. Skipping.")
            return self.__getitem__((idx + 1) % len(self))
        
        try:
            image = Image.open(image_path).convert("RGB")
        except Exception as e:
            print(f"Error opening {image_path}: {e}")
            return self.__getitem__((idx + 1) % len(self))

        w, h = image.size
        if item['width'] is None:
            item['width'], item['height'] = w, h

        target = {
            "boxes": torch.tensor([item['bbox']], dtype=torch.float32),
            "orig_size": torch.tensor([h, w]), 
            "size": torch.tensor([h, w])
        }

        if self.transforms is not None:
            image, target = self.transforms(image, target)
        
        caption = item['text']
        if not caption.strip().endswith("."):
            caption = caption.strip() + "."
            
        tokenized = self.tokenizer(
            caption, 
            padding="max_length", 
            max_length=self.max_tokens, 
            truncation=True,
            return_tensors="pt"
        )
        
        return {
            "image": image,
            "input_ids": tokenized.input_ids.squeeze(0),
            "attention_mask": tokenized.attention_mask.squeeze(0),
            "token_type_ids": tokenized.token_type_ids.squeeze(0) if 'token_type_ids' in tokenized else None,
            "target_boxes": target['boxes'],
            "text": caption
        }

def collate_fn(batch):
    # NestedTensor 和变长padding
    batch = list(filter(lambda x: x is not None, batch))
    # images
    images = [x['image'] for x in batch]
    batch_images = nested_tensor_from_tensor_list(images) # nested_tensor_from_tensor_list???

    # text
    input_ids = torch.stack([x['input_ids'] for x in batch])
    attention_mask = torch.stack([x['attention_mask'] for x in batch])
    token_type_ids = torch.stack([x['token_type_ids'] for x in batch]) if batch[0]['token_type_ids'] is not None else None

    # boxes: list of tensors
    target_boxes = [x['target_boxes'] for x in batch]

    texts = [x['text'] for x in batch]

    return {
        "samples": batch_images,         # NestedTensor
        "input_ids": input_ids,
        "attention_mask": attention_mask,
        "token_type_ids": token_type_ids,
        "target_boxes": target_boxes,    # List[Tensor]
        "texts": texts
    }

# simple testing
if __name__ == "__main__":
    import groundingdino.datasets.transforms as T

    def make_transforms():
        normalize = T.Compose([
            T.ToTensor(),
            T.Normalize([485, 0.456, 0.406], [0.229, 0.224, 0.225]),
        ])
        return T.Compose([
            T.RandomResize([800], max_size=1333),
            normalize
        ])
    
    tokenizer = AutoTokenizer.from_pretrained('/root/autodl-tmp/GroundingDINO/bert-base-uncased/bert')

    dataset = RefCOCODataset(
        img_root='/root/autodl-tmp/refcoco/images2014/train2014/train2014',
        ann_file='/root/autodl-tmp/refcoco/refcoco_hf/train.jsonl',
        tokenizer=tokenizer,
        transforms=make_transforms()
    )

    sample = dataset[0]
    print("\n📦 Sample 0 Check:")
    print(f"Image Shape: {sample['image'].shape}")
    print(f"Box (CXCYWH): {sample['target_boxes']}")
    print(f"Text: {sample['text']}")