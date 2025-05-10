import torch
from torch.utils.data import DataLoader, random_split
from torch.nn import CrossEntropyLoss
from transformers import logging
from multimodal_dataset import DarkPatternFullImageDataset
from multimodal_detector import MultimodalFasterRCNN_EfficientB0
from tqdm import tqdm  # Import tqdm for progress bar

# === CONFIG ===
logging.set_verbosity_error()
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
num_classes = 13
batch_size = 1
epochs = 5  # Limit the training to a maximum of 5 epochs
val_fraction = 0.2

if __name__ == "__main__":
    # === DATASET SPLIT ===
    print("[INFO] Cargando dataset completo...")
    full_dataset = DarkPatternFullImageDataset(
        json_path="train_darkpatterns_multimodal.json",
        image_root="datasets/fotos_entrenamiento/train_hechos/images"
    )
    val_size = int(len(full_dataset) * val_fraction)
    train_size = len(full_dataset) - val_size
    train_dataset, val_dataset = random_split(full_dataset, [train_size, val_size])

    train_loader = DataLoader(train_dataset, batch_size=batch_size, shuffle=True, num_workers=2)
    val_loader = DataLoader(val_dataset, batch_size=batch_size, shuffle=False, num_workers=2)

    # === MODEL ===
    print("[INFO] Inicializando modelo multimodal EfficientB0...")
    model = MultimodalFasterRCNN_EfficientB0(num_classes=num_classes).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=1e-4)
    criterion = CrossEntropyLoss()

    # === TRAINING LOOP ===
    model.train()
    for epoch in range(epochs):
        total_loss = 0
        print(f"\n[Epoch {epoch+1}/{epochs}] Iniciando entrenamiento...")
        with tqdm(total=len(train_loader), desc=f"Epoch {epoch+1}/{epochs}", unit="batch") as pbar:
            for batch_idx, (images, batch_targets, texts) in enumerate(train_loader):
                images = images.to(device)
                # Ensure 'batch_targets' is correctly processed
                if isinstance(batch_targets, dict):  # Handle case where batch_targets is a single dictionary
                    batch_targets = [batch_targets]
                targets = [{
                    "boxes": t["boxes"].squeeze(0).to(device),  # Fix shape to [N, 4]
                    "labels": t["labels"].squeeze(0).to(device)  # Ensure labels are correctly shaped
                } for t in batch_targets]

                loss_dict, logits = model(images, targets=targets, ocr_texts_per_image=texts)

                gt_labels = torch.cat([t["labels"] for t in targets], dim=0)
                logits = logits.view(-1, logits.size(-1))  # Flatten logits to match the number of labels
                logits = logits[:gt_labels.size(0)]  # Ensure logits match the size of gt_labels

                total_ce_loss = 0  # Initialize total cross-entropy loss
                for logit, label in zip(logits, gt_labels):  # Process each logit-label pair individually
                    logit = logit.unsqueeze(0)  # Add batch dimension to logit
                    label = label.unsqueeze(0)  # Add batch dimension to label
                    ce_loss = criterion(logit, label)
                    total_ce_loss += ce_loss

                total = sum(loss for loss in loss_dict.values()) + total_ce_loss

                optimizer.zero_grad()
                total.backward()
                optimizer.step()

                total_loss += total.item()
                pbar.set_postfix({"Batch Loss": total.item()})  # Update progress bar with batch loss
                pbar.update(1)  # Increment progress bar

        avg_loss = total_loss / len(train_loader)
        print(f"[Epoch {epoch+1}] Loss: {avg_loss:.4f}")

        # Stop training early if the average loss is less than 1
        if avg_loss < 1:
            print(f"[INFO] Early stopping: Average loss {avg_loss:.4f} is less than 1.")
            break

    # === SAVE ===
    print("[INFO] Guardando modelo...")
    torch.save({
        "cnn_state_dict": model.detector.backbone.features.state_dict(),
        "mm_head_state_dict": model.mm_head.state_dict()
    }, "multimodal_frcnn_efficientb0.pth")
    print("\n[✓] Modelo guardado como 'multimodal_frcnn_efficientb0.pth'")
