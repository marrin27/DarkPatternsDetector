import os
import cv2
import pytesseract
import json
import numpy as np

# --- Configuración del dataset ---
images_dir = r"datasets\\fotos_entrenamiento\\nuevos"
labels_dir = r"datasets\\fotos_entrenamiento\\nuevos\\labels"
output_json_dir = r"datasets\\fotos_entrenamiento\\nuevos\\json_nuevo_annotations"

custom_config = r'--oem 3 --psm 6 --dpi 600'

os.makedirs(output_json_dir, exist_ok=True)


pytesseract.pytesseract.tesseract_cmd = r"C:\\Program Files\\Tesseract-OCR\\tesseract.exe"

def bbox_to_pixel_coords(bbox, img_w, img_h, padding=5):
    """
    Convierte una caja en formato YOLO [x_center, y_center, w, h] a coordenadas absolutas con padding.
    """
    x_center, y_center, w, h = bbox
    x1 = max(0, int((x_center - w / 2) * img_w))
    y1 = max(0, int((y_center - h / 2) * img_h))
    x2 = min(img_w, int((x_center + w / 2) * img_w))
    y2 = min(img_h, int((y_center + h / 2) * img_h))
    return (x1, y1, x2, y2)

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
    output_json_path = os.path.join(output_json_dir, label_file.replace(".txt", ".json"))

    if not os.path.exists(image_path):
        print(f"⚠ Imagen no encontrada para {image_path}")
        continue

    img = cv2.imread(image_path)
    img_h, img_w = img.shape[:2]
    annotations = []

    with open(label_path, "r") as f:
        for line in f:
            parts = line.strip().split()[:5]
            if len(parts) != 5:
                continue

            cls, x, y, w, h = map(float, parts)
            bbox = [x, y, w, h]
            x1, y1, x2, y2 = bbox_to_pixel_coords(bbox, img_w, img_h, padding=10)

            cropped = img[y1:y2, x1:x2]
            h_crop, w_crop = cropped.shape[:2]

            # Escalado para simular 600 DPI (solo si bbox pequeño)
            scale_factor = 6.25
            cropped = cv2.resize(cropped, (int(w_crop * scale_factor), int(h_crop * scale_factor)))

            # Convertir a escala de grises (8bpp)
            gray = cv2.cvtColor(cropped, cv2.COLOR_BGR2GRAY)


            # OCR
            detected_text = pytesseract.image_to_string(gray, lang='eng', config=custom_config).strip()
            detected_text = detected_text.replace('|', 'I')

            annotations.append({
                "class": int(cls),
                "bbox": bbox,
                "text": detected_text
            })

    with open(output_json_path, "w", encoding="utf-8") as out_file:
        json.dump({"annotations": annotations}, out_file, ensure_ascii=False, indent=2)

    print(f"✅ Procesado: {label_file} → {output_json_path}")
