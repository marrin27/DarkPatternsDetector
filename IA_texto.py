import spacy
import pandas as pd
import kagglehub

# Descargar la última versión del dataset
path = kagglehub.dataset_download("krishuppal/dark-patterns")

print("Path to dataset files:", path)

# Cargar modelo base de spaCy
nlp = spacy.blank("es")  # Cambiado a español

# Añadir el componente de clasificación de texto
textcat = nlp.add_pipe("textcat")

# Añadir etiquetas para clasificar
categorias = ["Urgency", "Scarcity", "Social Proof", "Misdirection", "Obstruction", "Sneaking", "Forced Action", "Not Dark Pattern"]
for categoria in categorias:
    textcat.add_label(categoria)

# Función para cargar datos de entrenamiento desde un archivo CSV
def cargar_datos_desde_csv(ruta_csv):
    datos_entrenamiento = []
    df = pd.read_csv(ruta_csv)
    for _, row in df.iterrows():
        texto = row['text']
        etiqueta = row['Pattern Category']
        cats = {cat: 0 for cat in categorias}
        cats[etiqueta] = 1
        datos_entrenamiento.append((texto, {"cats": cats}))
    return datos_entrenamiento

# Cargar datos desde el archivo CSV del dataset de Kaggle
ruta_csv = f"{path}/dataset.csv"  # Ajusta el nombre del archivo CSV según sea necesario
train_data = cargar_datos_desde_csv(ruta_csv)

# Configurar el optimizador
optimizer = nlp.begin_training()

# Entrenar el modelo
for epoch in range(10):  # Número de épocas de entrenamiento
    losses = {}
    for texto, annotations in train_data:
        doc = nlp.make_doc(texto)
        example = spacy.training.example.Example.from_dict(doc, annotations)
        nlp.update([example], drop=0.5, losses=losses)
    print(f"Epoch {epoch}, Losses: {losses}")

# Guardar el modelo entrenado
nlp.to_disk("IA_texto")

# Función para clasificar texto nuevo
def clasificar_texto(texto):
    doc = nlp(texto)
    return doc.cats
