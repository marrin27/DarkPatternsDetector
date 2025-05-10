import os
from ultralytics import YOLO
'''
# Paso 1: Verificar la estructura del directorio del dataset
def verify_dataset_structure(yolo_dir="datasets/fotos_test"):
    required_dirs = [
        os.path.join(yolo_dir, "train/images"),
        os.path.join(yolo_dir, "train/labels"),
        os.path.join(yolo_dir, "valid/images"),
        os.path.join(yolo_dir, "valid/labels"),
        os.path.join(yolo_dir, "test/images"),
        os.path.join(yolo_dir, "test/labels")
    ]
    for dir_path in required_dirs:
        print(f"Checking directory: {dir_path}")
        if not os.path.exists(dir_path):
            raise FileNotFoundError(f"Required directory not found: {dir_path}")

    data_yaml_path = os.path.join(yolo_dir, "data.yaml")
    print(f"Checking file: {data_yaml_path}")
    if not os.path.exists(data_yaml_path):
        raise FileNotFoundError(f"data.yaml file not found: {data_yaml_path}")
'''
# Paso 2: Entrenamiento del modelo YOLO
def train_yolo_model(yolo_dir="datasets/fotos_test"):
    # Verificar la estructura del directorio del dataset
  # verify_dataset_structure(yolo_dir)

    # Crear el modelo YOLO
    model = YOLO('yolov5s.pt')

    # Entrenar el modelo
    print("Starting training...")
    model.train(data=f"{yolo_dir}/data.yaml", epochs=50, batch=16, imgsz=640, verbose=True)
    print("Training completed.")

# Ejecutar entrenamiento
if __name__ == "__main__":
    print("Initializing training script...")
    train_yolo_model("datasets/fotos_test")
    print("Training script finished.")
