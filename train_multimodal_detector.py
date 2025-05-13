import torch
import torch.nn as nn
from torch.utils.data import DataLoader, random_split
from tqdm import tqdm
from multimodal_datasets import DarkPatternRegionDataset
from multimodal_heads import MultimodalFasterRCNN_EfficientB0

# === CONFIG ===
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
num_classes = 13
batch_size = 1
epochs = 5
val_fraction = 0.2
image_root = "datasets/fotos_entrenamiento/train_hechos/images"
json_path = "train_darkpatterns_multimodal.json"

# === ENTRENAMIENTO ===
if __name__ == "__main__":
    """
    Entrenamiento del modelo multimodal para detectar patrones oscuros.
    """
    # Cargar el dataset
    dataset = DarkPatternRegionDataset(json_path, image_root)
    val_size = int(len(dataset) * val_fraction)
    train_size = len(dataset) - val_size
    train_dataset, val_dataset = random_split(dataset, [train_size, val_size])

    # Crear DataLoaders para entrenamiento y validación
    train_loader = DataLoader(train_dataset, batch_size=batch_size, shuffle=True)
    val_loader = DataLoader(val_dataset, batch_size=batch_size)

    # Inicializar el modelo y los optimizadores
    model = MultimodalFasterRCNN_EfficientB0(num_classes).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=1e-4)
    criterion = nn.CrossEntropyLoss()

    model.train()
    for epoch in range(epochs):
        """
        Bucle principal de entrenamiento.
        """
        total_loss = 0
        print(f"\n[Epoch {epoch + 1}/{epochs}] Entrenando...")
        with tqdm(total=len(train_loader), unit="batch") as pbar:
            for images, targets in train_loader:
                """
                Procesar cada lote de datos.
                """
                # Convertir imágenes y objetivos al formato adecuado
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

                # Optimización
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

        # Calcular la pérdida promedio
        avg_loss = total_loss / len(train_loader)
        print(f"[Epoch {epoch+1}] Loss Promedio: {avg_loss:.4f}")
        if avg_loss < 1:
            print("[INFO] Early stopping por pérdida baja.")
            break

    # Guardar el modelo entrenado
    print("[INFO] Guardando modelo...")
    torch.save(model.state_dict(), "multimodal_frcnn_efficientb0_full.pth")
    print("✓ Modelo guardado como 'multimodal_frcnn_efficientb0_full.pth'")
