import os
import json
import shutil
from PIL import Image
from tqdm import tqdm

# === 1. CONFIGURACIÓN DE RUTAS ===

JSON_PATH = "train_darkpatterns_multimodal.json"  # <-- Cambia aquí si es necesario
IMAGES_SRC = "images"  # Carpeta donde están todas tus imágenes originales
YOLO_ROOT = "yolo_dataset"
os.makedirs(YOLO_ROOT, exist_ok=True)

# === 2. CARGAR JSON COCO Y CLASES ===

with open(JSON_PATH, "r", encoding="utf-8") as f:
    data = json.load(f)

images = {img["id"]: img for img in data["images"]}
categories = {cat["id"]: cat["name"] for cat in data["categories"]}
class_name_to_id = {cat["name"]: i for i, cat in enumerate(data["categories"])}
annotations = data["annotations"]

print("CLASES:", class_name_to_id)

# === 3. RECONSTRUIR LA ESTRUCTURA YOLO ===

split = "train"  # Si tienes valid/test, puedes separar aquí por IDs
IMGS_OUT = os.path.join(YOLO_ROOT, f"images/{split}")
LBL_OUT  = os.path.join(YOLO_ROOT, f"labels/{split}")
os.makedirs(IMGS_OUT, exist_ok=True)
os.makedirs(LBL_OUT, exist_ok=True)

img_to_anns = {}
for ann in annotations:
    img_to_anns.setdefault(ann["image_id"], []).append(ann)

for img_id, img in tqdm(images.items()):
    img_filename = img["file_name"]
    img_path = os.path.join(IMAGES_SRC, img_filename)
    img_out = os.path.join(IMGS_OUT, img_filename)
    lbl_out = os.path.join(LBL_OUT, os.path.splitext(img_filename)[0] + ".txt")
    if not os.path.isfile(img_path):
        continue
    shutil.copyfile(img_path, img_out)
    width, height = img["width"], img["height"]
    anns = img_to_anns.get(img_id, [])
    with open(lbl_out, "w", encoding="utf-8") as f:
        for ann in anns:
            # YOLO format: class cx cy w h (normalized)
            x, y, w, h = ann["bbox"]
            cx = (x + w / 2) / width
            cy = (y + h / 2) / height
            wn = w / width
            hn = h / height
            cls_id = ann["category_id"] - 1  # Si los IDs empiezan en 1, sino usa class_name_to_id
            f.write(f"{cls_id} {cx:.6f} {cy:.6f} {wn:.6f} {hn:.6f}\n")

# === 4. CREAR ARCHIVO YAML PARA ULTRALYTICS ===

yaml_path = os.path.join(YOLO_ROOT, "data.yaml")
with open(yaml_path, "w", encoding="utf-8") as f:
    f.write(f"train: {os.path.abspath(IMGS_OUT)}\n")
    f.write(f"val: {os.path.abspath(IMGS_OUT)}\n")  # Cambia si tienes valid separado
    f.write(f"nc: {len(class_name_to_id)}\n")
    f.write("names: [")
    f.write(", ".join(f'"{name}"' for name in class_name_to_id.keys()))
    f.write("]\n")

print("Archivo YAML generado:", yaml_path)

# === 5. ENTRENAR YOLOv8n CON ULTRALYTICS ===

import subprocess
subprocess.run([
    "yolo", "task=detect", "mode=train",
    f"model=yolov8n.pt",
    f"data={yaml_path}",
    "epochs=50",  # Puedes ajustar epochs y imgsz
    "imgsz=640",
])

print("Entrenamiento terminado.")
