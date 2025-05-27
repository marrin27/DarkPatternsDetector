# backend/download_model.py
import gdown
import os

model_path = "model/multimodal_frcnn_efficientb0_full.pth"
if not os.path.exists(model_path):
    print("📥 Descargando modelo desde Google Drive...")
    url = "https://drive.google.com/file/d/1Wfl5fDGu8i8OSDUD0xVLkoM8YfGmxTUb/view?usp=drive_link"  # ← sustituye por tu ID real
    gdown.download(url, model_path, quiet=False)
else:
    print("✅ Modelo ya existe")
