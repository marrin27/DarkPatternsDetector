import json
import os
from collections import Counter
from PIL import Image
import torch
from torch.utils.data import Dataset
from torchvision import transforms

class DarkPatternRegionDataset(Dataset):
    def __init__(self, json_path, image_root, target_size=(512, 512), augment=False):
        self.image_root = image_root
        self.target_size = target_size
        self.augment = augment

        with open(json_path, "r", encoding="utf-8") as f:
            self.data = json.load(f)

        self.images = self.data["images"]
        self.annotations = self.data["annotations"]

        # Agrupar anotaciones por imagen_id
        self.grouped_annotations = {}
        for ann in self.annotations:
            image_id = ann["image_id"]
            if image_id not in self.grouped_annotations:
                self.grouped_annotations[image_id] = []
            self.grouped_annotations[image_id].append(ann)

        # Transforms base + augmentations opcionales
        self.base_transform = transforms.ToTensor()
        self.augmentations = transforms.Compose([
            transforms.ColorJitter(brightness=0.2, contrast=0.2, saturation=0.2, hue=0.05),
            transforms.RandomHorizontalFlip(p=0.5),
            transforms.RandomApply([transforms.GaussianBlur(3)], p=0.1)
        ]) if augment else None

    def pad_to_fixed_size(self, image):
        w, h = image.size
        target_w, target_h = self.target_size
        new_img = Image.new("RGB", self.target_size, (0, 0, 0))
        left = (target_w - w) // 2
        top = (target_h - h) // 2
        new_img.paste(image, (left, top))
        return new_img, left, top

    def __len__(self):
        return len(self.images)

    def __getitem__(self, idx):
        image_info = self.images[idx]
        image_id = image_info["id"]
        file_name = image_info["file_name"]
        image_path = os.path.join(self.image_root, file_name)

        image = Image.open(image_path).convert("RGB")
        original_w, original_h = image.size

        # Padding a tamaño fijo
        image, pad_left, pad_top = self.pad_to_fixed_size(image)

        # Aplicar augmentations si están habilitadas
        if self.augmentations:
            image = self.augmentations(image)

        image_tensor = self.base_transform(image)

        boxes, labels, texts = [], [], []
        for ann in self.grouped_annotations[image_id]:
            x, y, w, h = ann["bbox"]
            x1 = x + pad_left
            y1 = y + pad_top
            x2 = x1 + w
            y2 = y1 + h
            boxes.append(torch.tensor([x1, y1, x2, y2], dtype=torch.float32))
            labels.append(torch.tensor(ann["category_id"], dtype=torch.int64))
            
            # ✅ Extraer texto asociado a la región
            if "text" in ann:
                texts.append(str(ann["text"]))
            else:
                texts.append("")  # Si no hay texto, al menos incluir cadena vacía

        target = {
            "boxes": torch.stack(boxes),
            "labels": torch.stack(labels),
            "texts": texts  # ✅ Ya definido correctamente
        }


        return image_tensor, target

def get_class_frequencies(dataset):
    counter = Counter()
    for _, target in dataset:
        labels = target["labels"].tolist()
        counter.update(labels)
    total = sum(counter.values())
    freqs = {cls: count / total for cls, count in counter.items()}
    return counter, freqs

def get_stratified_split(dataset, json_path, val_fraction=0.2):
    from sklearn.model_selection import StratifiedShuffleSplit
    with open(json_path, "r", encoding="utf-8") as f:
        data = json.load(f)
    image_id_to_label = {}
    for ann in data["annotations"]:
        image_id = ann["image_id"]
        if image_id not in image_id_to_label:
            image_id_to_label[image_id] = []
        image_id_to_label[image_id].append(ann["category_id"])
    image_ids = []
    labels = []
    for img in data["images"]:
        image_id = img["id"]
        image_ids.append(image_id)
        label_set = image_id_to_label.get(image_id, [])
        majority_class = max(set(label_set), key=label_set.count) if label_set else -1
        labels.append(majority_class)
    sss = StratifiedShuffleSplit(n_splits=1, test_size=val_fraction, random_state=42)
    train_idx, val_idx = next(sss.split(image_ids, labels))
    train_ids = set(image_ids[i] for i in train_idx)
    val_ids = set(image_ids[i] for i in val_idx)
    train_subset = torch.utils.data.Subset(dataset, [i for i, img in enumerate(dataset.images) if img["id"] in train_ids])
    val_subset = torch.utils.data.Subset(dataset, [i for i, img in enumerate(dataset.images) if img["id"] in val_ids])
    return train_subset, val_subset
