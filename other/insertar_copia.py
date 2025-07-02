import json
import argparse

# Ruta fija del JSON
JSON_PATH = "train_darkpatterns_multimodal.json"

def insertar_copia(image_id, pattern_id):
    # Cargar archivo JSON
    with open(JSON_PATH, "r", encoding="utf-8") as f:
        data = json.load(f)

    # Verificar existencia de imagen
    image_ids = [img["id"] for img in data["images"]]
    if image_id not in image_ids:
        raise ValueError(f"No existe ninguna imagen con ID {image_id}.")

    # Buscar la anotación original
    original_ann = None
    for ann in data["annotations"]:
        if ann["id"] == pattern_id:
            original_ann = ann
            break
    if original_ann is None:
        raise ValueError(f"No se encontró el dark pattern con ID {pattern_id}.")

    if original_ann["image_id"] != image_id:
        raise ValueError(f"El patrón con ID {pattern_id} no pertenece a la imagen con ID {image_id}.")

    # Crear copia con nueva categoría
    nueva_ann = original_ann.copy()
    nueva_ann["id"] = max(ann["id"] for ann in data["annotations"]) + 1
    nueva_ann["category_id"] = 9  # Acción forzada

    # Insertar la nueva anotación
    data["annotations"].append(nueva_ann)

    # Guardar el archivo (sobrescribe el original)
    with open(JSON_PATH, "w", encoding="utf-8") as f:
        json.dump(data, f, indent=2, ensure_ascii=False)

    print(f"✅ Se duplicó el patrón {pattern_id} en la imagen {image_id} como {nueva_ann['id']} con categoría 9.")

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Insertar una copia de un patrón con categoría 9.")
    parser.add_argument("--image_id", type=int, required=True, help="ID de la imagen.")
    parser.add_argument("--pattern_id", type=int, required=True, help="ID del patrón original a duplicar.")

    args = parser.parse_args()
    insertar_copia(args.image_id, args.pattern_id)
