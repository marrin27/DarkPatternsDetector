
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, random_split
from tqdm import tqdm
from multimodal_datasets import DarkPatternRegionDataset
from multimodal_heads import MultimodalFasterRCNN_EfficientB0

# === CONFIGURACIÓN GENERAL ===
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
num_classes = 15
image_root = "datasets/fotos_entrenamiento/train_hechos/nuevos"
#json_path = "train_darkpatterns_multimodal.json"
json_path = "darkpatterns_multimodal_prueba.json"
val_fraction = 0.2

# === HIPERPARÁMETROS EDITABLES ===
BATCH_SIZE = 1
EPOCHS = 10
LEARNING_RATE = 1e-4
PATIENCE = 3
GRAD_CLIP = 1.0
SAVE_BEST_MODEL = True
USE_SCHEDULER = True

# === EVALUACIÓN ===
def evaluate(model, val_loader):
    return 0.0  # dummy

    # model.eval()
    # correct, total = 0, 0
    # with torch.no_grad():
    #     for images, targets in val_loader:
    #         if isinstance(images, torch.Tensor):
    #             images = list(images)

    #         images = [img.to(device) for img in images]
    #         for t in targets:
    #             if t["boxes"].dim() == 3:
    #                 t["boxes"] = t["boxes"].squeeze(0)
    #             if t["labels"].dim() == 2:
    #                 t["labels"] = t["labels"].squeeze(0)

    #         outputs = model(images, targets)
    #         for pair in outputs:
    #             if len(pair) != 2:
    #                 continue
    #             logits, labels = pair
    #             preds = torch.argmax(logits, dim=1)
    #             correct += (preds == labels.to(device)).sum().item()
    #             total += len(labels)

    # model.train()
    # return correct / total if total > 0 else 0.0

# === ENTRENAMIENTO ===
if __name__ == "__main__":
    dataset = DarkPatternRegionDataset(json_path, image_root)
    val_size = int(len(dataset) * val_fraction)
    train_size = len(dataset) - val_size
    train_dataset, val_dataset = random_split(dataset, [train_size, val_size])

    train_loader = DataLoader(train_dataset, batch_size=BATCH_SIZE, shuffle=True, collate_fn=lambda x: list(zip(*x)))
    val_loader = DataLoader(val_dataset, batch_size=BATCH_SIZE, collate_fn=lambda x: list(zip(*x)))

    model = MultimodalFasterRCNN_EfficientB0(num_classes).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=LEARNING_RATE)
    criterion = nn.CrossEntropyLoss()

    if USE_SCHEDULER:
        scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(optimizer, mode="min", patience=2, factor=0.5, verbose=True)

    best_val_loss = float("inf")
    early_stop_counter = 0

    model.train()
    for epoch in range(EPOCHS):
        total_loss = 0
        print(f"\n[Epoch {epoch + 1}/{EPOCHS}] Entrenando...")
        with tqdm(total=len(train_loader), unit="batch") as pbar:
            for images, targets in train_loader:
                images = [img.to(device) for img in images]
                targets = list(targets)

                for t in targets:
                    if t["boxes"].dim() == 3:
                        t["boxes"] = t["boxes"].squeeze(0)
                    if t["labels"].dim() == 2:
                        t["labels"] = t["labels"].squeeze(0)

                optimizer.zero_grad()
                outputs = model(images, targets)

                loss = 0
                for logits, labels in outputs:
                    loss += criterion(logits, labels.to(device))

                loss.backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(), GRAD_CLIP)
                optimizer.step()
                total_loss += loss.item()
                pbar.set_postfix({"Loss": loss.item()})
                pbar.update(1)

        avg_loss = total_loss / len(train_loader)
        val_acc = evaluate(model, val_loader)
        print(f"[Epoch {epoch+1}] Loss Promedio: {avg_loss:.4f} | Accuracy Validación: {val_acc:.2%}")

        if USE_SCHEDULER:
            scheduler.step(avg_loss)

        if SAVE_BEST_MODEL and avg_loss < best_val_loss:
            best_val_loss = avg_loss
            torch.save(model.state_dict(), "best_model.pth")
            print("✓ Modelo mejor guardado como 'best_model.pth'")
            early_stop_counter = 0
        else:
            early_stop_counter += 1
            if early_stop_counter >= PATIENCE:
                print("🛑 Early stopping activado.")
                break

    print("[INFO] Guardando modelo final...")
    torch.save(model.state_dict(), "multimodal_frcnn_efficientb0_full.pth")
    print("✓ Modelo final guardado como 'multimodal_frcnn_efficientb0_full.pth'")
