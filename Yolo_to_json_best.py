import os
import cv2
import pytesseract
import json
import numpy as np

# --- Configuración del dataset ---
images_dir = r"datasets\\fotos_entrenamiento\\nuevos"
labels_dir = r"datasets\\fotos_entrenamiento\\nuevos\\labels"
output_json_path = r"datasets\\fotos_entrenamiento\\nuevos\\darkpatterns_multimodal_nuevos.json"

custom_config = r'--oem 3 --psm 6 --dpi 600'
pytesseract.pytesseract.tesseract_cmd = r"C:\\Program Files\\Tesseract-OCR\\tesseract.exe"

# --- Inicialización de estructura COCO ---
images = []
annotations = []
next_image_id = 1
next_ann_id = 1

# --- Conversión automática de PNG a JPG ---
for file in os.listdir(images_dir):
    if file.lower().endswith(".png"):
        png_path = os.path.join(images_dir, file)
        jpg_path = os.path.join(images_dir, file.replace(".png", ".jpg"))
        img = cv2.imread(png_path)
        if img is not None:
            cv2.imwrite(jpg_path, img)
            os.remove(png_path)
            print(f"🔄 Convertido: {file} → {os.path.basename(jpg_path)}")

# --- Proceso principal ---
for label_file in os.listdir(labels_dir):
    if not label_file.endswith(".txt"):
        continue

    image_name = label_file.replace(".txt", ".jpg")
    image_path = os.path.join(images_dir, image_name)
    label_path = os.path.join(labels_dir, label_file)

    if not os.path.exists(image_path):
        print(f"⚠ Imagen no encontrada para {image_path}")
        continue

    img = cv2.imread(image_path)
    img_h, img_w = img.shape[:2]

    # Añadir entrada de imagen
    image_id = next_image_id
    images.append({
        "id": image_id,
        "file_name": image_name,
        "width": img_w,
        "height": img_h
    })
    next_image_id += 1

    with open(label_path, "r") as f:
        for line in f:
            parts = line.strip().split()[:5]
            if len(parts) != 5:
                continue

            cls, x_center, y_center, w_norm, h_norm = map(float, parts)

            # Convertir coordenadas normalizadas a absolutas
            abs_w = w_norm * img_w
            abs_h = h_norm * img_h
            x1 = (x_center - w_norm / 2) * img_w
            y1 = (y_center - h_norm / 2) * img_h

            x1 = max(0, int(x1))
            y1 = max(0, int(y1))
            abs_w = int(abs_w)
            abs_h = int(abs_h)
            x2 = min(img_w, x1 + abs_w)
            y2 = min(img_h, y1 + abs_h)

            cropped = img[y1:y2, x1:x2]
            if cropped.size == 0:
                continue

            h_crop, w_crop = cropped.shape[:2]
            scale_factor = 6.25
            resized = cv2.resize(cropped, (int(w_crop * scale_factor), int(h_crop * scale_factor)))
            gray = cv2.cvtColor(resized, cv2.COLOR_BGR2GRAY)

            text = pytesseract.image_to_string(gray, lang='eng', config=custom_config).strip()
            text = text.replace('|', 'I')

            annotations.append({
                "id": next_ann_id,
                "image_id": image_id,
                "category_id": int(cls),
                "bbox": [float(x1), float(y1), float(abs_w), float(abs_h)],
                "iscrowd": 0,
                "ocr_text": text
            })
            next_ann_id += 1

    print(f"✅ Procesado: {label_file}")

# --- Guardar archivo JSON final ---
with open(output_json_path, "w", encoding="utf-8") as out_file:
    json.dump({
        "images": images,
        "annotations": annotations
    }, out_file, ensure_ascii=False, indent=2)

print(f"\n🎯 JSON final guardado en: {output_json_path}")
