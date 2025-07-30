## 📖 Dark-Patterns Detector — README (fragmento)

> Aplicación de escritorio en **Python 3.11** que captura tu pantalla en tiempo real, detecta *dark patterns* (patrones de diseño engañoso) mediante un modelo multimodal (visión + OCR) y superpone las detecciones en un overlay transparente; además genera un informe PDF con todas las capturas y estadísticas.

---

### ✨ Características principales

| Función                        | Detalle                                                                                                                                                                                                                                       |
| ------------------------------ | --------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- |
| 🔍 **Detección multimodal**    | Red **MultimodalFasterRCNN + EfficientNet-B0** entrenada con texto y píxeles. Convierte cada región de la UI en una imagen *(224×224)* + texto extraído con **Tesseract OCR** y clasifica en 15 tipos de dark pattern.                        |
| 🖥️ **Captura en vivo**        | Usa [`mss`](https://github.com/BoboTiG/python-mss) para leer la pantalla cada `2 s` sin bloquear la interfaz.                                                                                                                                 |
| 🪟 **Overlay PyQt6**           | Ventana transparente a pantalla completa, siempre encima, con <br>• bordes rojos de seguridad <br>• cajas semitransparentes <br>• tooltip con puntuación de confianza <br>• menú superior arrastrable (pausar/reanudar, generar PDF, cerrar). |
| 📄 **Informe PDF**             | Crea `informe_darkpatterns_<timestamp>.pdf` mediante `utils/pdf_report.py`: miniaturas de cada frame analizado, tabla de ocurrencias y métrica de confianza media.                                                                            |
| ⚙️ **Modularidad**             | Código dividido en `constants.py`, `worker.py`, `gui_components.py`, `overlay_view.py`, `main.py` para facilitar pruebas y mantenimiento.                                                                                                     |
| 💻 **GPU + CPU fallback**      | Selecciona automáticamente `cuda` si hay GPU, si no usa CPU.                                                                                                                                                                                  |
| 🛠️ **Entrenamiento opcional** | Script `train_multimodal_detector_mejorado.py` + JSON `train_darkpatterns_multimodal.json` para re-entrenar con tus propios datos.                                                                                                            |

---

### 📂 Estructura del proyecto (resumida)

```
.
├─ app/
│  ├─ constants.py          # DEVICE, LABELS, CONFIDENCE_THRESHOLD
│  ├─ gui_components.py     # DetectionBox, DraggableMenu
│  ├─ overlay_view.py       # UI principal (PyQt6)
│  └─ worker.py             # Captura + OCR + inferencia
│
├─ data/
│  ├─ images/               # (opcional) imágenes de entrenamiento/pruebas
│  └─ train_darkpatterns_multimodal.json
│
├─ other/                   # scripts de apoyo / pruebas rápidas
│
├─ train/                   # pipeline de entrenamiento
│  ├─ datasets.py
│  ├─ model.py
│  └─ train.py
│
├─ utils/
│  ├─ pdf_report.py         # generar_pdf_informe(...)
│  └─ NotoSans-Regular.ttf  # fuente embebida para el PDF
│
├─ model.pth                # checkpoint MultimodalFasterRCNN+EffB0
├─ main.py                  # punto de entrada de la app
├─ requirements.txt
└─ readme.md
```

---

### ⚡ Instalación rápida

```bash
# 1. Clona el repo y entra
git clone https://github.com/tu-usuario/darkpatterns-detector.git
cd darkpatterns-detector

# 2. Crea entorno virtual (opcional pero recomendable)
python -m venv .venv
source .venv/bin/activate  # Windows: .venv\Scripts\activate

# 3. Instala dependencias
pip install -r requirements.txt

# 4. Instala Tesseract
#   · Windows: choco install tesseract
#   · macOS  : brew install tesseract
#   · Linux  : sudo apt-get install tesseract-ocr
#   Asegúrate de que `tesseract` esté en PATH.

# 5. Descarga el modelo
curl -L -o multimodal_frcnn_efficientb0_full.pth \
     https://tu-servidor.com/checkpoints/multimodal_frcnn_efficientb0_full.pth
```

> **TIP 💡** Si usas GPU, instala `torch` con soporte CUDA apropiado para tu driver.

---

### ▶️ Ejecución

```bash
python main.py
```

1. Se abre un borde rojo que indica la zona de captura (pantalla completa).
2. Cada 2 s aparecen recuadros sobre posibles *dark patterns* (pasa el ratón para ver la etiqueta y confianza).
3. Menú superior:

   * ⏸️ **Pausar/Reanudar** captura
   * 📄 **PDF** genera informe con todo lo detectado hasta el momento
   * 🔺 **Ocultar menú** deja sólo la pestaña azul; haz clic en ella para mostrar de nuevo
   * ❌ **Cerrar** sale de la app.

---

### 🔧 Variables y ajuste fino

| Archivo           | Constante              | Descripción                                                 |
| ----------------- | ---------------------- | ----------------------------------------------------------- |
| `constants.py`    | `CONFIDENCE_THRESHOLD` | Umbral mínimo de probabilidad (por defecto 0.5).            |
| `worker.py`       | `interval_ms`          | Intervalo de captura (default 2000 ms).                     |
| `overlay_view.py` | `_CAPTURE_INTERVAL_MS` | Se sincroniza con el worker; cámbialo si necesitas más FPS. |

---

### 🧑‍💻 Cómo funciona internamente

El `InferenceWorker` organiza el procesamiento en un **pipeline por etapas** para
aprovechar mejor recursos y facilitar futuras optimizaciones:

1. **Captura** → `mss` entrega un `numpy.ndarray` (BGR).
2. **OCR** → `pytesseract.image_to_data` produce bounding-boxes y texto.
3. **Detección base** (`Faster-RCNN`).
4. **Recorte y asociación** de cada ROI con texto extraído.
5. **Clasificación multimodal** combina imagen y texto.
6. Filtra por `CONFIDENCE_THRESHOLD`, mapea a nombre en `LABELS`.
7. En la UI se dibuja un `DetectionBox` (QGraphicsRectItem) con tooltip.
8. Cada resultado `(pil_img, detections)` se almacena para el informe.
9. Al pulsar PDF → `generar_pdf_informe` renderiza un documento con capturas y resumen.

---

### 📝 Licencia y créditos

* **Código** bajo MIT (modifícalo si tu proyecto usa otra).
* **Modelo** entrenado con [https://darkpatterns.uxp](https://darkpatterns.uxp) + dataset propio etiquetado.
* Agradecimientos a PyTorch, OCR Tesseract y la comunidad PyQt.

> Este README es solo un fragmento: añade badges, changelog y FAQ según tus necesidades.
