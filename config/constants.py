"""
constants.py
--------------------------------
Archivo centralizado de configuración y constantes globales
para todo el proyecto de detección multimodal de dark patterns.

Evita duplicación y hardcoding de valores en distintos módulos.
"""

import os
import torch
from enum import Enum
from PyQt6.QtGui import QColor

# ============================================================
# CONFIGURACIÓN DE ENTORNO
# ============================================================
# Evita carga de backends innecesarios de Transformers
os.environ["TRANSFORMERS_NO_TF"] = "1"
os.environ["TRANSFORMERS_NO_FLAX"] = "1"
os.environ["TOKENIZERS_PARALLELISM"] = "false"

# Dispositivo de ejecución
DEVICE: torch.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

# ============================================================
# DETECCIÓN Y CLASIFICACIÓN
# ============================================================
# Umbral mínimo de confianza para aceptar una detección
CONFIDENCE_THRESHOLD: float = 0.80

# Etiquetas de clases de dark patterns
LABELS = {
    0: "Intrusive pop-ups",  1: "Trick wording",        2: "Visual interference",
    3: "Preselection",       4: "Fake Urgency",         5: "Deceptive offer",
    6: "Obstruction",        7: "Fake social proof",    8: "Confirmshaming",
    9: "Forced Action",      10: "Forced Continuity",   11: "Hidden Information",
    12: "Hidden costs",      13: "Disguised ads",       14: "Comparison prevention"
}

# Descripciones breves de las etiquetas
LABEL_DESCRIPTIONS = {
    0:  "Ventanas emergentes que interrumpen y fuerzan acción inmediata.",
    1:  "Texto diseñado para confundir y guiarte a una elección no deseada.",
    2:  "Elementos visuales que distraen o bloquean la opción que buscas.",
    3:  "Opción marcada por defecto para influir en tu decisión.",
    4:  "Mensajes falsos de urgencia para presionarte a actuar rápido.",
    5:  "Oferta engañosa que oculta condiciones o limita la información.",
    6:  "Barreras para dificultar abandonar un proceso o página.",
    7:  "Pruebas sociales inventadas o infladas para manipular confianza.",
    8:  "Mensajes que generan culpa por rechazar la propuesta.",
    9:  "Pasos forzados que no aportan valor para continuar.",
    10: "Trabas para cancelar un servicio o suscripción.",
    11: "Datos clave escondidos o poco visibles.",
    12: "Costos adicionales ocultos hasta el último paso.",
    13: "Publicidad disfrazada de contenido legítimo.",
    14: "Bloqueos que impiden comparar productos o precios."
}

    
# ============================================================
# ESTADOS Y MODOS
# ============================================================
class DetectionStatus(Enum):
    THINKING          = "🧠 Pensando..."
    PAUSED            = "🛑 Pausado"
    NO_REGIONS        = "🚫 No se encontraron regiones"
    DETECTED          = "✅ Regiones encontradas"
    REPORT_GENERATING = "📄 Generando informe..."
    REPORT_READY      = "✅ Informe generado"
    REPORT_CANCELLED  = "❌ Generación cancelada"   
    REPORT_ERROR      = "❌ Error en informe"
    AUDIT_CAPTURED    = "✅ Captura realizada"
    AUDIT_WAITING     = "⏳ Esperando captura"
    LIMIT_REACHED     = "🚫 Límite alcanzado."
    CLOSING           = "🔚 Cerrando..."
    AUDIT_PENDING     = "🕒 Procesando..."
    AUDIT_ERROR       = "❌ Error en captura"
    DETECTION_ERROR  = "❌ Error en detección"

class DetectionMode(Enum):
    LIVE  = "Modo Vigilancia en Vivo"     # detección continua
    AUDIT = "Modo Auditoría Instantánea" # capturas bajo demanda

# ============================================================
# PARÁMETROS DE DETECCIÓN Y OCR
# ============================================================

# Número máximo de detecciones por ejecución
MAX_DETECTIONS: int = 100

# Escalado previo a la detección
DOWNSCALE_FOR_DETECT: float = 0.9  # escala para detección (0.1 - 1.0]

# Tiempo máximo de OCR por región (s)
TESSERACT_TIMEOUT_PER_ROI: float = 5

# Configuración de TrOCR
USE_TROCR_DEFAULT: bool = False
TROCR_DIR: str = "./trocr-ui-small-ultra"
OCR_MAX_NEW_TOKENS: int = 32
OCR_NUM_BEAMS: int = 1
OCR_BATCH_SIZE: int = 16

# ============================================================
# PARÁMETROS DEL PIPELINE PARALELO
# ============================================================
QUEUE_SIZE: int = 2
CAPTURE_WAIT: float = 0.001  # pausa mínima si la cola está llena

# ============================================================
# INTERFAZ GRÁFICA - COLORES Y ESTILOS
# ============================================================
# Paleta principal
PRIMARY_COLOR      = QColor(34, 113, 179, 200)
PRIMARY_COLOR_H    = QColor(34, 113, 179, 230)
SECONDARY_COLOR    = QColor(255, 193, 7, 255)  # ámbar
HOVER_COLOR        = SECONDARY_COLOR
BOX_BG_COLOR       = QColor(255, 193, 7, 60)

# Menú y bordes
MENU_COLOR         = PRIMARY_COLOR
MENU_COLOR_HOVER   = PRIMARY_COLOR_H
BORDER_COLOR       = SECONDARY_COLOR
BORDER_WIDTH       = 4

# Botones y menú
BUTTON_ICON_SIZE   = 24
MENU_WIDTH         = 515
MENU_HEIGHT        = 32

# Tooltips
TOOLTIP_BG_COLOR   = "rgba(30,30,35,0.96)"
TOOLTIP_FG_COLOR   = "#FFFFFF"
TOOLTIP_BORDER     = SECONDARY_COLOR
TOOLTIP_FONT       = "Segoe UI, Arial, sans-serif"
TOOLTIP_PAD_PX     = 6
TOOLTIP_RADIUS     = 6

# constants.py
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


# ============================================================
# TIPOS DE DATOS
# ============================================================
from typing import Tuple, Sequence
from PIL import Image
BBox = Tuple[int, int, int, int]
Detection = Tuple[BBox, str, float, str]        # ((x1,y1,x2,y2), label, score, text)
InformeItem = Tuple[Image.Image, Sequence[Detection]]


# ============================================================
# INFORME: Configuración de render de imagen y maquetación
# ============================================================

_IMAGE_EMBED_FORMAT = "PNG"    # PNG RGB plano → evita “negativo”
_PNG_COMPRESS_LEVEL = 6

_GRID_STEP_PX_BASE  = 100
_GRID_COLOR         = (210, 210, 210)
_GRID_LABEL_COLOR   = (60, 60, 60)

_ID_MIN_SIZE        = 16
_ID_SCALE           = 0.032
_ID_PAD             = 4

_ROW_LINE_H         = 5.2
_LANDSCAPE_RATIO    = 1.35   # si W/H > umbral → página apaisada

_CONF_THRESHOLD = 0.50
_MAX_DETECTIONS = 25
_DOWNSCALE_FOR_DETECT = 1.0
_TESS_TIMEOUT = 3  # segundos
_OCR_BATCH_SIZE = 8
_OCR_NUM_BEAMS = 4
_OCR_MAX_NEW_TOKENS = 64
