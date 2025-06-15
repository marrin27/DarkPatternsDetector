# Entrenamiento con todas las mejoras: AMP, scheduler, loss weighting, fine-tuning parcial, early stopping
import os
import torch
import torch.nn as nn
from torch.utils.data import DataLoader
from tqdm import tqdm
from sklearn.metrics import classification_report, confusion_matrix
import numpy as np
from multimodal_datasets import DarkPatternRegionDataset, get_stratified_split, get_class_frequencies
from multimodal_heads import MultimodalFasterRCNN_EfficientB0

# === CONFIGURACIÓN ===
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
use_amp = torch.cuda.is_available()

# === HIPERPARÁMETROS ===
BATCH_SIZE = 4
EPOCHS = 30
PATIENCE = 5
GRAD_CLIP = 1.0
LEARNING_RATE = 1e-4
SAVE_BEST_MODEL = True
USE_SCHEDULER = True
CHECKPOINT_PATH = "checkpoint_best.pth"
FINAL_MODEL_PATH = "/content/drive/MyDrive/darkpatterns/multimodal_frcnn_efficientb0_full.pth"

# === DATASET ===
image_root = "datasets/fotos_entrenamiento/train_hechos/images"
json_path = "train_darkpatterns_multimodal.json"
dataset = DarkPatternRegionDataset(json_path, image_root, augment=False)

# Filtrar imágenes sin anotaciones
dataset.images = [img for img in dataset.images if img["id"] in dataset.grouped_annotations]

train_dataset, val_dataset = get_stratified_split(dataset, json_path, val_fraction=0.2)

train_loader = DataLoader(train_dataset, batch_size=BATCH_SIZE, shuffle=True,
                          collate_fn=lambda x: list(zip(*x)), pin_memory=True)
val_loader = DataLoader(val_dataset, batch_size=BATCH_SIZE, shuffle=False,
                        collate_fn=lambda x: list(zip(*x)), pin_memory=True)

# === CALCULAR PESOS DE CLASE PARA PÉRDIDA ===
frequencies, _ = get_class_frequencies(train_dataset)
total = sum(frequencies.values())
weights = [total / frequencies[i] if i in frequencies else 1.0 for i in range(15)]
weights_tensor = torch.tensor(weights, dtype=torch.float32, device=device)

# === MODELO ===
model = MultimodalFasterRCNN_EfficientB0(num_classes=15).to(device)

for param in model.text_encoder.parameters():
    param.requires_grad = False

optimizer = torch.optim.AdamW(filter(lambda p: p.requires_grad, model.parameters()), lr=LEARNING_RATE)
criterion = nn.CrossEntropyLoss(weight=weights_tensor)
scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(optimizer, mode='min', factor=0.5, patience=2, verbose=True)
scaler = torch.amp.GradScaler(enabled=use_amp)

# === CARGA DE CHECKPOINT ===
start_epoch = 0
best_val_loss = float("inf")
early_stop_counter = 0
if os.path.exists(CHECKPOINT_PATH):
    print("🔁 Cargando checkpoint previo...")
    checkpoint = torch.load(CHECKPOINT_PATH, map_location=device)
    model.load_state_dict(checkpoint['model_state_dict'])
    optimizer.load_state_dict(checkpoint['optimizer_state_dict'])
    scaler.load_state_dict(checkpoint['scaler_state_dict'])
    start_epoch = checkpoint['epoch'] + 1
    best_val_loss = checkpoint['best_val_loss']
    early_stop_counter = checkpoint['early_stop_counter']

# === ENTRENAMIENTO ===
model.train()
for epoch in range(start_epoch, EPOCHS):
    total_loss = 0
    print(f"\n🟢 [Epoch {epoch + 1}/{EPOCHS}] Entrenando...")
    with tqdm(total=len(train_loader), unit="batch") as pbar:
        for images, targets in train_loader:
            images = [img.to(device) for img in images]
            for t in targets:
                if t["boxes"].dim() == 3:
                    t["boxes"] = t["boxes"].squeeze(0)
                if t["labels"].dim() == 2:
                    t["labels"] = t["labels"].squeeze(0)
                t["boxes"] = t["boxes"].to(device)
                t["labels"] = t["labels"].to(device)

            optimizer.zero_grad()
            with torch.amp.autocast(device_type='cuda', enabled=use_amp):
                outputs = model(images, targets)
                loss = sum(criterion(logits, labels) for logits, labels in outputs)

            scaler.scale(loss).backward()
            scaler.unscale_(optimizer)
            torch.nn.utils.clip_grad_norm_(model.parameters(), GRAD_CLIP)
            scaler.step(optimizer)
            scaler.update()

            total_loss += loss.item()
            pbar.set_postfix({"Loss": loss.item()})
            pbar.update(1)

    avg_loss = total_loss / len(train_loader)
    print(f"[Epoch {epoch + 1}] ➤ Loss Promedio: {avg_loss:.4f}")

    if USE_SCHEDULER:
        scheduler.step(avg_loss)

    if SAVE_BEST_MODEL and avg_loss < best_val_loss:
        best_val_loss = avg_loss
        torch.save({
            'epoch': epoch,
            'model_state_dict': model.state_dict(),
            'optimizer_state_dict': optimizer.state_dict(),
            'scaler_state_dict': scaler.state_dict(),
            'best_val_loss': best_val_loss,
            'early_stop_counter': 0
        }, CHECKPOINT_PATH)
        print("💾 Mejor modelo actualizado y guardado.")
        early_stop_counter = 0
    else:
        early_stop_counter += 1
        print(f"⚠️ Sin mejora. early_stop_counter = {early_stop_counter}")
        if early_stop_counter >= PATIENCE:
            print("🛑 Early stopping activado.")
            break

# === GUARDADO FINAL ===
torch.save(model.state_dict(), FINAL_MODEL_PATH)
print(f"✅ Modelo final guardado en: {FINAL_MODEL_PATH}")

# === EVALUACIÓN FINAL ===
print("\n🔍 Evaluando modelo final sobre conjunto de validación...")
model.load_state_dict(torch.load(FINAL_MODEL_PATH, map_location=device))
model.eval()


from collections import defaultdict
from sklearn.metrics import classification_report, confusion_matrix

y_true, y_pred = [], []

with torch.no_grad():
    for images, targets in tqdm(val_loader, desc="Evaluando"):
        images = [img.to(device) for img in images]
        for t in targets:
            if t["boxes"].dim() == 3:
                t["boxes"] = t["boxes"].squeeze(0)
            if t["labels"].dim() == 2:
                t["labels"] = t["labels"].squeeze(0)
            t["boxes"] = t["boxes"].to(device)
            t["labels"] = t["labels"].to(device)

        model.train()
        with torch.amp.autocast(device_type='cuda', enabled=use_amp):
            outputs = model(images, targets)
        model.eval()

        for logits, labels in outputs:
            preds = torch.argmax(logits, dim=1)
            y_true.extend(labels.cpu().numpy())
            y_pred.extend(preds.cpu().numpy())

print("\n✅ Accuracy global: {:.2f}%".format((np.array(y_true) == np.array(y_pred)).mean() * 100))
print("\n📊 Reporte por clase:")
print(classification_report(y_true, y_pred, digits=3))
print("\n🧩 Matriz de confusión:")
print(confusion_matrix(y_true, y_pred))

