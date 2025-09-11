# ClarusDP — Detección de dark patterns (LIVE/AUDIT) con informe PDF

## Resumen
- Aplicación de escritorio (PyQt6) para detectar dark patterns en la pantalla y generar informes PDF con evidencias.
- Dos modos de uso: LIVE (vigilancia en tiempo real) y AUDIT (capturas bajo demanda con cola de procesamiento).
- Pipeline multimodal por región (ROI): detección de regiones, OCR con Tesseract y clasificación que fusiona visión (EfficientNet‑B0) y texto (Transformers).

## Estado de la plataforma
- Sistema soportado actualmente: Windows 10/11.
- Versión recomendada de Python: 3.11.
- Tesseract ya viene incluido dentro del repositorio en la carpeta `tesseract/` (no es necesaria instalación adicional).

## Estructura del proyecto
```
├─ main.py                   # Punto de entrada
├─ config/
│  ├─ constants.py          # Configuración global (umbrales, OCR, tamaños, estilos)
│  └─ ocr_setup.py          # Detección y configuración de Tesseract embebido
├─ gui/
│  ├─ overlay_view.py       # Vista principal (menú, overlay, modos, estados)
│  └─ components.py         # Widgets/elementos gráficos (cajas, tooltip, menú)
├─ inference/
│  ├─ vigilance_thread.py   # Hilo LIVE (captura → detecta → OCR → clasifica)
│  └─ audit_worker.py       # Worker AUDIT (cola FIFO, OCR en pool)
├─ report/
│  ├─ report_thread.py      # Hilo de generación de PDF
│  └─ pdf_report.py         # Composición del PDF
├─ tesseract/               # Binario + tessdata incluidos con el repo
│  ├─ tesseract.exe
│  └─ tessdata/
├─ model.pth               # Checkpoint del modelo multimodal (colócalo aquí)
├─ model.py    
├─ requirements.txt         # Dependencias de Python
└─ readme.md                # Este documento
```

## Requisitos
- Windows 10/11
- Python 3.11 (recomendado usar entorno virtual)
- Dependencias de `requirements.txt`
- Archivo de pesos `model.pth` en la raíz del proyecto

## Instalación y ejecución (desarrollo)
1. Crear y activar entorno virtual
   - `python -m venv venv`
   - Activar el entorno:
     - PowerShell: `venv\Scripts\Activate.ps1`
     - CMD: `venv\Scripts\activate.bat`
2. Instalar dependencias
   - `pip install -r requirements.txt`
3. Ejecutar la aplicación
   - `python main.py`

La aplicación abrirá un overlay a pantalla completa con un menú superior.

## Uso rápido
- LIVE (Vigilancia en Vivo):
  - Pulsa “play” para iniciar. El botón de informe se habilita tras la primera detección válida.
  - Las detecciones se dibujan y se añaden al buffer del informe. La UI limita el refresco para mantener fluidez.
- AUDIT (Auditoría):
  - Cambia de modo (si no ha habido detecciones/capturas esta sesión).
  - Usa el botón de cámara para capturar. Las capturas se encolan y el botón de informe muestra un contador de pendientes.
  - Cuando termine el procesamiento verás “Informe disponible”.
- Informe PDF:
  - Pulsa el botón PDF (cuando esté habilitado) y elige la ruta de guardado.

## Configuración clave (config/constants.py)
- `CONFIDENCE_THRESHOLD`: umbral mínimo de confianza para aceptar una región.
- `DET_SCORE_THRESHOLD`: umbral del detector (Faster R‑CNN) para considerar una ROI válida.
- `DOWNSCALE_FOR_DETECT`: factor de reducción para acelerar la detección (se reescalan las cajas al tamaño original).
- `IMAGE_CROP_SIZE`: tamaño de entrada de los recortes para el clasificador.
- `TESSERACT_LANGS`, `TESSERACT_OEM`, `TESSERACT_PSM`, `TESSERACT_TIMEOUT_PER_ROI`: parámetros de OCR.

## Solución de problemas
- “Tesseract no encontrado” (poco probable en este repo): verifica que existan `tesseract/tesseract.exe` y `tesseract/tessdata/`.
- “No hay informe disponible”: en LIVE, el informe se activa tras la primera detección con confianza ≥ `CONFIDENCE_THRESHOLD`. En AUDIT, se activa cuando no hay pendientes y ya hay resultados.
- Rendimiento en LIVE: ajusta `DOWNSCALE_FOR_DETECT` y los umbrales en `constants.py`.

## Métricas y evaluación de rendimiento
- Activar logs: establece la variable de entorno `DP_PERF=1` o pon `PERF_LOG = True` en `config/constants.py`.
- Qué se registra: tiempos por etapa (captura, detección, OCR, clasificación, NMS), número de ROIs, CPU% y RAM del proceso. Si hay GPU CUDA, además memoria GPU (pico y media).
- Dónde se guardan: `build/perf_logs/perf_YYYYMMDD_HHMMSS.jsonl` (un evento por línea en formato JSON).
- Resumen rápido: `python -m tools.perf_summary` mostrará medias/min/máx por tipo de evento.

## Créditos técnicos
- Visión: EfficientNet‑B0 (torchvision) como encoder visual.
- Texto: `transformers.AutoModel`/`AutoTokenizer` (BERT/mBERT/XLM‑R) para features textuales.
- Fusión: cabeza MLP en `train/model.py`; el modelo se usa en `eval()` durante la inferencia.
