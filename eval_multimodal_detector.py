import torch
from torch.utils.data import DataLoader
from tqdm import tqdm
import numpy as np
from sklearn.metrics import classification_report, confusion_matrix
from multimodal_dataset import DarkPatternMultimodalDataset
from multimodal_detector import MultimodalFasterRCNN

# === CONFIG ===
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
json_path = "train_darkpatterns_multimodal.json"
image_root = "datasets/fotos_entrenamiento/train_hechos/images"
batch_size = 1
if __name__ == "__main__":
    print("🔍 Evaluando modelo end-to-end...")
# === CARGAR DATASET ===
    dataset = DarkPatternMultimodalDataset(json_path, image_root)
    dataloader = DataLoader(dataset, batch_size=batch_size, shuffle=False, num_workers=2)

    # === CARGAR MODELO ===
    model = MultimodalFasterRCNN(num_classes=14).to(device)
    model.load_state_dict(torch.load("multimodal_frcnn_end2end.pth", map_location=device))
    model.eval()

    # === EVALUACION ===
    y_true = []
    y_pred = []

    with torch.no_grad():
        for batch in tqdm(dataloader, desc="Evaluando modelo end-to-end"):
            image = batch["image"].to(device)
            label = batch["label"].to(device)
            image = image.unsqueeze(0) if image.dim() == 3 else image
            ocr_texts = [dataset.tokenizer.decode(batch["input_ids"][0])]

            proposals, logits = model(images=image, ocr_texts_per_image=[ocr_texts])
            preds = torch.argmax(logits, dim=1)

            y_true.extend(label.cpu().numpy())
            y_pred.extend(preds.cpu().numpy())

    # === METRICAS ===
    y_true = np.array(y_true)
    y_pred = np.array(y_pred)

    print("\n✅ Accuracy del modelo end-to-end:", (y_true == y_pred).mean() * 100, "%")
    print("\n📊 Classification Report:")
    print(classification_report(y_true, y_pred, digits=3))

    print("\n🧩 Matriz de Confusion:")
    print(confusion_matrix(y_true, y_pred))
