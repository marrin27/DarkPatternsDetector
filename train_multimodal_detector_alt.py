import torch
import torch.nn as nn
from torch.utils.data import DataLoader, random_split
from torchvision.models.detection import fasterrcnn_resnet50_fpn, FasterRCNN_ResNet50_FPN_Weights
from torchvision.models import efficientnet_b0, EfficientNet_B0_Weights
from torchvision.ops import RoIPool
from torchvision.transforms.functional import to_tensor
from transformers import DistilBertTokenizer, DistilBertModel
from PIL import Image
import os, json
from tqdm import tqdm

# === CONFIG ===
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
num_classes = 13
batch_size = 1
epochs = 5
val_fraction = 0.2
image_root = "datasets/fotos_entrenamiento/train_hechos/images"
json_path = "train_darkpatterns_multimodal.json"


# === DATASET COCO-LIKE ===
class DarkPatternRegionDataset(torch.utils.data.Dataset):
    def __init__(self, json_path, image_root):
        with open(json_path, "r", encoding="utf-8") as f:
            data = json.load(f)

        self.image_root = image_root
        self.tokenizer = DistilBertTokenizer.from_pretrained("distilbert-base-uncased")
        self.image_id_to_filename = {img["id"]: img["file_name"] for img in data["images"]}

        self.grouped_annotations = {}
        for ann in data["annotations"]:
            image_id = ann["image_id"]
            if image_id not in self.grouped_annotations:
                self.grouped_annotations[image_id] = []
            self.grouped_annotations[image_id].append(ann)

        self.image_ids = list(self.grouped_annotations.keys())

    def __len__(self):
        return len(self.image_ids)

    def __getitem__(self, idx):
        image_id = self.image_ids[idx]
        image_name = self.image_id_to_filename[image_id]
        image_path = os.path.join(self.image_root, image_name)
        image = Image.open(image_path).convert("RGB")
        image_tensor = to_tensor(image)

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


# === MODELO MULTIMODAL ===
class MultimodalFasterRCNN_EfficientB0(nn.Module):
    def __init__(self, num_classes):
        super().__init__()
        self.detector = fasterrcnn_resnet50_fpn(weights=FasterRCNN_ResNet50_FPN_Weights.DEFAULT)
        self.vision_encoder = efficientnet_b0(weights=EfficientNet_B0_Weights.DEFAULT).features
        self.pool = RoIPool(output_size=(7, 7), spatial_scale=1 / 16)

        self.text_encoder = DistilBertModel.from_pretrained("distilbert-base-uncased")
        self.tokenizer = DistilBertTokenizer.from_pretrained("distilbert-base-uncased")

        self.mm_head = nn.Sequential(
            nn.Linear(1280 + 768, 512),
            nn.ReLU(),
            nn.Linear(512, num_classes)
        )

    def forward(self, images, targets=None):
        if self.training:
            # ENTRENAMIENTO: se entrena el RPN con targets
            _ = self.detector(images, targets)
            images_tensor = torch.stack(images)
            features = self.vision_encoder(images_tensor)
            batch_outputs = []

            for i in range(len(targets)):
                boxes = targets[i]["boxes"]
                if boxes.dim() == 3:
                    boxes = boxes.squeeze(0)
                boxes = boxes.to(device)

                texts = [str(t) for t in targets[i]["texts"]]
                labels = targets[i]["labels"].to(device)

                pooled_feats = self.pool(features[i].unsqueeze(0), [boxes])
                pooled_feats = torch.nn.functional.adaptive_avg_pool2d(pooled_feats, (1, 1)).squeeze(-1).squeeze(-1)

                encoding = self.tokenizer(texts, return_tensors="pt", padding=True, truncation=True)
                encoding = {k: v.to(device) for k, v in encoding.items()}
                text_feats = self.text_encoder(**encoding).last_hidden_state[:, 0, :]

                concat_feats = torch.cat([pooled_feats.to(device), text_feats], dim=1)
                logits = self.mm_head(concat_feats)
                batch_outputs.append((logits, labels))

            return batch_outputs

        else:
            # INFERENCIA: usamos solo RPN para proponer cajas, y clasificamos con la cabeza multimodal
            with torch.no_grad():
                detections = self.detector(images)  # salida con predicciones de cajas
                images_tensor = torch.stack(images)
                features = self.vision_encoder(images_tensor)
                batch_outputs = []

                for i, det in enumerate(detections):
                    boxes = det["boxes"]
                    if boxes.size(0) == 0:
                        continue

                    boxes = boxes.to(device)
                    pooled_feats = self.pool(features[i].unsqueeze(0), [boxes])
                    pooled_feats = torch.nn.functional.adaptive_avg_pool2d(pooled_feats, (1, 1)).squeeze(-1).squeeze(-1)

                    # Creamos un texto dummy por cada box (porque el modelo espera texto aunque no tengamos OCR)
                    dummy_texts = [""] * boxes.size(0)
                    encoding = self.tokenizer(dummy_texts, return_tensors="pt", padding=True, truncation=True)
                    encoding = {k: v.to(device) for k, v in encoding.items()}
                    text_feats = self.text_encoder(**encoding).last_hidden_state[:, 0, :]

                    concat_feats = torch.cat([pooled_feats.to(device), text_feats], dim=1)
                    logits = self.mm_head(concat_feats)

                    batch_outputs.append((logits, {"boxes": boxes.cpu()}))

                return batch_outputs



# === ENTRENAMIENTO ===
if __name__ == "__main__":
    dataset = DarkPatternRegionDataset(json_path, image_root)
    val_size = int(len(dataset) * val_fraction)
    train_size = len(dataset) - val_size
    train_dataset, val_dataset = random_split(dataset, [train_size, val_size])

    train_loader = DataLoader(train_dataset, batch_size=batch_size, shuffle=True)
    val_loader = DataLoader(val_dataset, batch_size=batch_size)

    model = MultimodalFasterRCNN_EfficientB0(num_classes).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=1e-4)
    criterion = nn.CrossEntropyLoss()

    model.train()
    for epoch in range(epochs):
        total_loss = 0
        print(f"\n[Epoch {epoch + 1}/{epochs}] Entrenando...")
        with tqdm(total=len(train_loader), unit="batch") as pbar:
            for images, targets in train_loader:
                if isinstance(images, torch.Tensor) and images.dim() == 4:
                    images = list(images)
                if isinstance(targets, dict):
                    targets = [targets]

                images = [img.to(device) for img in images]

                for t in targets:
                    if t["boxes"].dim() == 3:
                        t["boxes"] = t["boxes"].squeeze(0)
                    if t["labels"].dim() == 2:
                        t["labels"] = t["labels"].squeeze(0)

                optimizer.zero_grad()
                outputs = model(images, targets)

                loss = 0
                for logits, labels in outputs:
                    loss += criterion(logits, labels)

                loss.backward()
                optimizer.step()
                total_loss += loss.item()
                pbar.set_postfix({"Loss": loss.item()})
                pbar.update(1)

        avg_loss = total_loss / len(train_loader)
        print(f"[Epoch {epoch+1}] Loss Promedio: {avg_loss:.4f}")
        if avg_loss < 1:
            print("[INFO] Early stopping por pérdida baja.")
            break

    print("[INFO] Guardando modelo...")
    torch.save(model.state_dict(), "multimodal_frcnn_efficientb0_full.pth")
    print("✓ Modelo guardado como 'multimodal_frcnn_efficientb0_full.pth'")
