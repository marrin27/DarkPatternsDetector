# constants.py — Config central de ClarusDP
from PyQt6.QtGui import QColor

# ============================================================
# DISPOSITIVO / MODELO
# ============================================================
DEVICE = None  # se resuelve dinámicamente en los hilos

# Etiquetas (rellenar desde tu training)
LABELS = {
    # 0: "Pop-up",
    # 5: "Oferta deceptiva",
    # ...
}

# Umbral de confianza final (fusión multimodal + visual). 
# CAMBIO: sin restricción por score → 0.0 (se deja a NMS y al límite de ROIs).
CONFIDENCE_THRESHOLD: float = 0.0  # CAMBIO

# ============================================================
# OCR (Tesseract)
# ============================================================
# Idiomas preferidos; el runtime elige los disponibles (eng si no)
TESSERACT_LANGS: str = "eng+spa"
TESSERACT_OEM: int = 3   # LSTM
TESSERACT_PSM: int = 6   # bloque único de texto
DEBUG_OCR_PRINTS: bool = True

# CAMBIO: únicas restricciones OCR solicitadas:
TESSERACT_TIMEOUT_PER_ROI: float = 10.0  # (s) Máximo por ROI
MAX_TEXT_CHARS_PER_ROI: int = 512        # (chars) Máximo por ROI (entrada y logs)
LOG_MAX_CHARS: int = 512                 # truncado de log por ROI

# CAMBIO: sin restricciones por tamaño → no se salta por min-dim y no se capa por lado largo
OCR_SKIP_MIN_DIM: int = 0                # CAMBIO: desactivado (no saltar por tamaño)
OCR_UPSCALE_MIN_DIM: int = 96            # Upscale útil (no es restricción, es mejora)
OCR_DPI: int = 300
MAX_OCR_LONG_SIDE = None                 # CAMBIO: desactivado (no cap del lado largo)
OCR_MAX_ATTEMPTS: int = 2                # intentos de preproc (live); audit = 1 intento

# ============================================================
# Propuestas por texto (OCR en pantalla completa)
# ============================================================
# CAMBIO: ya no se espacian “cada N frames”; el código ahora las ejecuta siempre.
TEXT_PROPOSALS_EVERY_N_FRAMES: int = 1   # valor irrelevante tras el cambio
TEXT_MIN_CONF: int = 40
TEXT_CLUSTER_EPS_PX: int = 40

# ============================================================
# NMS y fusión
# ============================================================
USE_SOFT_NMS: bool = True
SOFT_NMS_SIGMA: float = 0.50
ALLOW_NO_TEXT: bool = True               # CAMBIO: no exigir texto para no filtrar
MM_SCORE_WEIGHT: float = 1.0
VISUAL_CUES_WEIGHT: float = 0.0
NMS_IOU: float = 0.5

# ============================================================
# LÍMITES DE CANTIDAD
# ============================================================
# CAMBIO: única restricción en conteo: máx. 50 ROIs por detección
MAX_ROIS_PER_FRAME: int = 50             # CAMBIO

# ============================================================
# PIPELINE / UI
# ============================================================
QUEUE_SIZE: int = 2
CAPTURE_WAIT: float = 0.001
IMAGE_CROP_SIZE: int = 224

# Colores UI
PRIMARY_COLOR      = QColor(34, 113, 179, 200)
PRIMARY_COLOR_H    = QColor(34, 113, 179, 230)
SECONDARY_COLOR    = QColor(255, 193, 7, 255)  # ámbar
HOVER_COLOR        = SECONDARY_COLOR
BOX_BG_COLOR       = QColor(255, 193, 7, 60)

MENU_COLOR         = PRIMARY_COLOR
MENU_COLOR_HOVER   = PRIMARY_COLOR_H
BORDER_COLOR       = SECONDARY_COLOR
BORDER_WIDTH       = 4

BUTTON_ICON_SIZE   = 24
MENU_WIDTH         = 515
MENU_HEIGHT        = 32

TOOLTIP_BG_COLOR   = "rgba(30,30,35,0.96)"
TOOLTIP_FG_COLOR   = "#FFFFFF"
TOOLTIP_BORDER     = SECONDARY_COLOR
TOOLTIP_FONT       = "Segoe UI, Arial, sans-serif"
TOOLTIP_PAD_PX     = 6
TOOLTIP_RADIUS     = 6

def global_stylesheet() -> str:
    return f"""
    QToolTip {{
        color: {TOOLTIP_FG_COLOR};
        background-color: {TOOLTIP_BG_COLOR};
        border: 1px solid {TOOLTIP_BORDER.name()};
        padding: {TOOLTIP_PAD_PX}px;
        border-radius: {TOOLTIP_RADIUS}px;
        font-family: "{TOOLTIP_FONT}";
        font-size: 11px;
    }}
    """

# Tipos utilitarios
from typing import Tuple
from PIL import Image
BBox = Tuple[int, int, int, int]
Detection = Tuple[BBox, str, float, str]        # ((x1,y1,x2,y2), label, score, text)
InformeItem = Tuple[Image.Image, list[Detection]]
