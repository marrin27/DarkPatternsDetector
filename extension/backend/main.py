from fastapi import FastAPI
from pydantic import BaseModel
from fastapi.middleware.cors import CORSMiddleware
from PIL import Image
import base64
import io
import torch
from torchvision import transforms
import sys
import os

# === Ruta del modelo ===
sys.path.append(os.path.join(os.path.dirname(__file__), "model"))
from multimodal_heads import MultimodalFasterRCNN_EfficientB0

# === Configuración ===
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
MODEL_PATH = os.path.join(os.path.dirname(__file__), "model", "multimodal_frcnn_efficientb0_full.pth")

# === Cargar modelo ===
model = MultimodalFasterRCNN_EfficientB0(num_classes=13).to(DEVICE)
model.load_state_dict(torch.load(MODEL_PATH, map_location=DEVICE))
model.eval()

transform = transforms.Compose([transforms.ToTensor()])

# === API ===
app = FastAPI()

# CORS: permitir acceso desde cualquier origen (incluida tu extensión)
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],  # Reemplaza por ["https://tu-extension.com"] si quieres restringir
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

class PredictionRequest(BaseModel):
    image: str  # Imagen en base64
    text: str   # Texto visible (opcional por ahora)

@app.post("/predict")
async def predict(req: PredictionRequest):
    try:
        # Decodificar imagen
        image_data = base64.b64decode(req.image.split(",")[1])
        image = Image.open(io.BytesIO(image_data)).convert("RGB")
    except Exception as e:
        return {"error": f"Error al procesar la imagen: {str(e)}"}

    # Procesar imagen
    image_tensor = transform(image).unsqueeze(0).to(DEVICE)

    with torch.no_grad():
        detections = model.detector(image_tensor)[0]

    # Extraer predicciones válidas
    results = []
    for box, label, score in zip(detections["boxes"], detections["labels"], detections["scores"]):
        if score.item() < 0.5 or label.item() >= 13:
            continue
        x1, y1, x2, y2 = map(int, box.tolist())
        results.append({
            "box": [x1, y1, x2, y2],
            "label": int(label.item()),
            "score": float(score.item())
        })

    return {"predictions": results}

# === Para desarrollo local o Render ===
if __name__ == "__main__":
    import uvicorn
    uvicorn.run("main:app", host="0.0.0.0", port=10000, reload=True)
