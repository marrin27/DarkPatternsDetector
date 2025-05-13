import json
import os
from PIL import Image
import torch
from torch.utils.data import Dataset
from torchvision import transforms
from transformers import BertTokenizer
import torchvision.transforms as T
# Imagenet normalization constants
imagenet_mean = [0.485, 0.456, 0.406]
imagenet_std = [0.229, 0.224, 0.225]


class DarkPatternFullImageDataset(Dataset):
    """
    Dataset para manejar imágenes completas con anotaciones de patrones oscuros.
    """
    def __init__(self, json_path, image_root):
        """
        Inicializa el dataset con las rutas de las imágenes y el archivo JSON de anotaciones.
        """
        super().__init__()
        self.image_root = image_root
        with open(json_path, "r", encoding="utf-8") as f:
            self.data = json.load(f)

        self.image_id_to_filename = {img["id"]: img["file_name"] for img in self.data["images"]}
        self.image_id_to_annots = {}
        for ann in self.data["annotations"]:
            self.image_id_to_annots.setdefault(ann["image_id"], []).append(ann)

        self.image_ids = list(self.image_id_to_filename.keys())

        self.transform = transforms.Compose([
            transforms.ToTensor(),  # mantenemos tamaño original
            transforms.Normalize(mean=imagenet_mean, std=imagenet_std),
        ])

        self.tokenizer = BertTokenizer.from_pretrained(
            "bert-base-multilingual-cased", use_safetensors=False
        )

    def __len__(self):
        """
        Devuelve el número de imágenes en el dataset.
        """
        return len(self.image_ids)

    def __getitem__(self, idx):
        """
        Devuelve una imagen y sus anotaciones correspondientes.
        """
        image_id = self.image_ids[idx]
        filename = self.image_id_to_filename[image_id]
        image_path = os.path.join(self.image_root, filename)

        image = Image.open(image_path).convert("RGB")
        image_tensor = self.transform(image)

        annotations = self.image_id_to_annots.get(image_id, [])

        boxes, labels, texts = [], [], []
        for ann in annotations:
            x, y, w, h = ann["bbox"]
            x1, y1, x2, y2 = x, y, x + w, y + h
            boxes.append([x1, y1, x2, y2])
            labels.append(ann["category_id"])
            texts.append(ann.get("ocr_text", ""))

        target = {
            "boxes": torch.tensor(boxes, dtype=torch.float32),
            "labels": torch.tensor(labels, dtype=torch.long)
        }

        # Ensure texts is a list of strings
        return image_tensor, target, texts
class MultimodalRegionDataset(Dataset):
    """
    Dataset para manejar regiones específicas de imágenes con texto OCR.
    """
    def __init__(self, json_path, image_root, tokenizer):
        """
        Inicializa el dataset con las rutas de las imágenes, anotaciones y un tokenizador.
        """
        self.image_root = image_root
        self.tokenizer = tokenizer

        with open(json_path, "r", encoding="utf-8") as f:
            coco = json.load(f)

        self.id_to_filename = {img["id"]: img["file_name"] for img in coco["images"]}
        self.annotations = coco["annotations"]
        self.image_to_annotations = {}
        for ann in self.annotations:
            img_id = ann["image_id"]
            if img_id not in self.image_to_annotations:
                self.image_to_annotations[img_id] = []
            self.image_to_annotations[img_id].append(ann)

        self.image_ids = list(self.image_to_annotations.keys())

        self.transform = T.Compose([
            T.ToTensor(),
            T.Resize((512, 512), antialias=True)
        ])

    def __len__(self):
        """
        Devuelve el número de imágenes en el dataset.
        """
        return len(self.image_ids)

    def __getitem__(self, idx):
        """
        Devuelve una imagen y sus anotaciones correspondientes.
        """
        img_id = self.image_ids[idx]
        file_name = self.id_to_filename[img_id]
        image_path = os.path.join(self.image_root, file_name)

        image = Image.open(image_path).convert("RGB")
        image = self.transform(image)

        anns = self.image_to_annotations[img_id]
        boxes = []
        labels = []
        ocr_texts = []

        for ann in anns:
            bbox = ann["bbox"]  # formato COCO: [x, y, width, height]
            x, y, w, h = bbox
            boxes.append([x, y, x + w, y + h])
            labels.append(ann["category_id"])
            ocr_texts.append(str(ann.get("ocr_text", "")))

        boxes = torch.tensor(boxes, dtype=torch.float32)
        labels = torch.tensor(labels, dtype=torch.int64)

        # Tokenización por lote
        tokenized = self.tokenizer(ocr_texts, padding="max_length", truncation=True, max_length=64, return_tensors="pt")

        target = {
            "boxes": boxes,
            "labels": labels,
            "input_ids": tokenized["input_ids"],
            "attention_mask": tokenized["attention_mask"]
        }

        return image, target

class DarkPatternRegionDataset(torch.utils.data.Dataset):
    """
    Dataset para manejar imágenes y anotaciones en formato COCO-like.
    """
    def __init__(self, json_path, image_root):
        """
        Inicializa el dataset con las rutas de las imágenes y el archivo JSON de anotaciones.
        """
        with open(json_path, "r", encoding="utf-8") as f:
            data = json.load(f)

        self.image_root = image_root
        self.tokenizer = BertTokenizer.from_pretrained("bert-base-multilingual-cased")
        self.image_id_to_filename = {img["id"]: img["file_name"] for img in data["images"]}

        self.grouped_annotations = {}
        for ann in data["annotations"]:
            image_id = ann["image_id"]
            if image_id not in self.grouped_annotations:
                self.grouped_annotations[image_id] = []
            self.grouped_annotations[image_id].append(ann)

        self.image_ids = list(self.grouped_annotations.keys())

    def __len__(self):
        """
        Devuelve el número de imágenes en el dataset.
        """
        return len(self.image_ids)

    def __getitem__(self, idx):
        """
        Devuelve una imagen y sus anotaciones correspondientes.
        """
        image_id = self.image_ids[idx]
        image_name = self.image_id_to_filename[image_id]
        image_path = os.path.join(self.image_root, image_name)
        image = Image.open(image_path).convert("RGB")
        image_tensor = transforms.ToTensor()(image)

        boxes, labels, texts = [], [], []
        for ann in self.grouped_annotations[image_id]:
            x, y, w, h = ann["bbox"]
            x2 = x + max(w, 1)
            y2 = y + max(h, 1)
            boxes.append(torch.tensor([x, y, x2, y2], dtype=torch.float32))
            labels.append(torch.tensor(ann["category_id"], dtype=torch.int64))
            texts.append(str(ann.get("ocr_text", "")))

        target = {
            "boxes": torch.stack(boxes),
            "labels": torch.stack(labels),
            "texts": texts
        }
        return image_tensor, target