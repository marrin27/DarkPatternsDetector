import json
from pathlib import Path

def make_ocr_dataset(json_in_path, img_root, out_json_path):
    """
    Convierte el COCO custom de darkpatterns a una lista de anotaciones OCR:
    [{ "filename": ..., "text": ..., "bbox": [...] }, ...]
    - img_root: carpeta donde están las imágenes.
    """
    with open(json_in_path, encoding='utf-8') as f:
        data = json.load(f)
    
    # ID a nombre de imagen
    id2file = {img['id']: img['file_name'] for img in data['images']}
    result = []
    for ann in data['annotations']:
        # Puedes filtrar aquí: solo los que tengan texto válido, etc.
        text = ann.get('ocr_text', '').strip()
        if not text:
            continue
        img_file = id2file[ann['image_id']]
        bbox = ann['bbox']  # [x, y, w, h]
        result.append({
            "filename": str(Path(img_root) / img_file),
            "text": text,
            "bbox": bbox,
        })
    # Guarda el JSON convertido
    with open(out_json_path, 'w', encoding='utf-8') as f:
        json.dump(result, f, ensure_ascii=False, indent=2)
    print(f"[INFO] Guardado en {out_json_path}: {len(result)} muestras.")

# USO:
make_ocr_dataset(
    json_in_path="data/train_darkpatterns_multimodal.json",
    img_root="data/images",  # o la ruta real a tus imágenes
    out_json_path="data/ocr_dataset_darkpatterns.json"
)
