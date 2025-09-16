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
os.environ["TRANSFORMERS_NO_TF"] = "1"
os.environ["TRANSFORMERS_NO_FLAX"] = "1"
os.environ["TOKENIZERS_PARALLELISM"] = "false"

# Dispositivo
DEVICE: torch.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

# ============================================================
# MÉTRICAS Y RENDIMIENTO (opcional)
# ============================================================
PERF_LOG: bool = True
PERF_DIR: str = "build/perf_logs"

# ============================================================
# DETECCIÓN Y CLASIFICACIÓN
# ============================================================
CONFIDENCE_THRESHOLD: float = 0.0
NMS_IOU: float = 0.25

LABELS = {
    0: "Intrusive pop-ups",  1: "Trick wording",        2: "Visual interference",
    3: "Preselection",       4: "Fake Urgency",         5: "Deceptive offer",
    6: "Obstruction",        7: "Fake social proof",    8: "Confirmshaming",
    9: "Forced Action",      10: "Forced Continuity",   11: "Hidden Information",
    12: "Hidden costs",      13: "Disguised ads",       14: "Comparison prevention"
}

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
    REPORT_AVAILABLE  = "📄 Informe disponible"
    LIMIT_REACHED     = "🚫 Límite alcanzado."
    CLOSING           = "🔚 Cerrando..."
    AUDIT_PENDING     = "🕒 Procesando..."
    AUDIT_ERROR       = "❌ Error en captura"
    DETECTION_ERROR   = "❌ Error en detección"

class DetectionMode(Enum):
    LIVE  = "Modo Vigilancia"
    AUDIT = "Modo Auditoría"

# ============================================================
# PARÁMETROS DE DETECCIÓN Y OCR
# ============================================================
MAX_DETECTIONS: int = 100
DOWNSCALE_FOR_DETECT: float = 0.9
TESSERACT_TIMEOUT_PER_ROI: float = 10

TESSERACT_LANGS: str = "eng+spa"
TESSERACT_OEM: int = 3      # LSTM default
TESSERACT_PSM: int = 6      # bloque de texto

DEBUG_OCR_PRINTS: bool = True
OCR_DPI: int = 400
OCR_UPSCALE_MIN_DIM: int = 96
# OCR full-frame y agrupacion de texto
OCR_FULLFRAME_PSM: int = 6
OCR_FULLFRAME_MIN_DIM: int = 900
LINE_MAX_VCENTER_DELTA: float = 0.60
LINE_MAX_HGAP_FACTOR: float = 0.80
PARA_MAX_VGAP_FACTOR: float = 1.20
PARA_MIN_LINES: int = 1
TEXT_FUSE_IOU_WORD: float = 0.10
TEXT_MIN_WORDS_PER_ROI: int = 2
TEXT_LINE_MAX_VGAP: int = 8
TEXT_LINE_MAX_HGAP: int = 24


# ============================================================
# NMS y Fusión
# ============================================================
ALLOW_NO_TEXT: bool = False
OCR_MIN_WORD_CONF: float = 0.72
MM_SCORE_WEIGHT: float = 1.0
VISUAL_CUES_WEIGHT: float = 0.0
MAX_TEXT_CHARS_PER_ROI: int = 512

# ============================================================
# PIPELINE PARALELO
# ============================================================
QUEUE_SIZE: int = 2
CAPTURE_WAIT: float = 0.001
IMAGE_CROP_SIZE: int = 224

# ============================================================
# INTERFAZ
# ============================================================
PRIMARY_COLOR      = QColor(34, 113, 179, 200)
PRIMARY_COLOR_H    = QColor(34, 113, 179, 230)
SECONDARY_COLOR    = QColor(255, 193, 7, 255)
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

# ============================================================
# TIPOS
# ============================================================
from typing import Tuple
from PIL import Image
BBox = Tuple[int, int, int, int]
Detection = Tuple[BBox, str, float, str]
InformeItem = Tuple[Image.Image, list['Detection']]

_IMAGE_EMBED_FORMAT = "PNG"
_PNG_COMPRESS_LEVEL = 6

_GRID_STEP_PX_BASE  = 100
_GRID_COLOR         = (210, 210, 210)
_GRID_LABEL_COLOR   = (60, 60, 60)

_ID_MIN_SIZE        = 16
_ID_SCALE           = 0.032
_ID_PAD             = 4

_ROW_LINE_H         = 5.2
_LANDSCAPE_RATIO    = 1.35

# ============================================================
# LIMPIEZA / FILTRADO OCR
# ============================================================
OCR_RELAX_NUMERIC: bool = True
OCR_NUMERIC_MIN_LEN: int = 1

OCR_MIN_ALNUM_CHARS: int = 2
OCR_MIN_VALID_RATIO: float = 0.50
OCR_MAX_SYMBOL_RATIO: float = 0.40
OCR_MIN_LENGTH: int = 2
OCR_MAX_LENGTH: int = 512
OCR_REPEATED_PATTERN: str = r"^(.)\1{3,}$"

COMMON_WORDS = {
    # ES
    "de","la","que","el","en","y","a","los","del","se","las","por","un","para","con","no",
    "una","su","al","lo","como","más","pero","sus","le","ya","o","este","sí","porque","esta",
    "entre","cuando","muy","sin","sobre","también","me","hasta","hay","donde","quien","desde",
    "todo","nos","durante","todos","uno","les","ni","contra","otros","ese","eso","ante","ellos",
    "e","esto","mí","antes","algunos","qué","unos","yo","otro","otras","otra","él","tanto",
    # EN
    "the","be","to","of","and","a","in","that","have","i","it","for","not","on","with","he","as",
    "you","do","at","this","but","his","by","from","they","we","say","her","she","or","an","will",
    "my","one","all","would","there","their"
}
SIMPLE_LEXICON_CHECK: bool = False

# ============================================================
# PARÁMETROS VISUALES (borde, búsqueda local)
# ============================================================
# Borde (Sobel en banda de contorno)
VIS_BORDER_GRAD_PCTL: float = 75.0
VIS_BORDER_GRAD_MIN:  float = 16.0

# Pesos del score visual (se usan en vigilance_thread)
W_BORDER: float = 0.50
W_TIGHT:  float = 0.30
W_HOMO:   float = 0.20

# Búsqueda alrededor del texto OCR (algo más de contexto → 80/20 antigua)
VIS_SEARCH_PAD_FACTOR: float = 2.4

# Edge-snap
EDGE_STRIP_PX: int = 3
EDGE_PCTL_LOW: float = 70.0
EDGE_PCTL_HIGH: float = 87.0
EDGE_MIN_RUN: int = 3

# Límites de tamaño/forma de contenedores (más permisivos que conservador)
CONTAINER_MAX_AREA_FRAC: float = 0.26      # fracción máx. del frame
CONTAINER_MAX_AREA_X_TEXT: float = 20.0    # veces el área del texto OCR
CONTAINER_MAX_ASPECT_RATIO: float = 14.0

# ============================================================
# MSER y checks de contenedor
# ============================================================
MSER_MIN_AREA: int = 60
MSER_MAX_AREA: int = 200_000
MSER_DELTA: int = 5
MSER_MAX_VARIATION: float = 0.25

VIS_RECT_MIN_TEXT_COVER: float = 0.90
VIS_RECT_MAX_INNER_STD:  float = 22.0
VIS_CONSENSUS_IOU: float = 0.70

# Flags y umbrales de apoyo visual
VISUAL_ENABLED: bool = True
VIS_USE_EDGE: bool = True
VIS_USE_MSER: bool = True
VIS_SUPPORT_MIN: float = 0.35
VIS_SUPPORT_STRONG: float = 0.70

# ============================================================
# FUSIÓN / GUARD-RAILS (perfil 80/20 hacia la solución ANTIGUA)
# ============================================================
# En tu versión "antigua" no se impone este umbral al registrar candidatos;
# lo dejamos por compatibilidad si más adelante decides activarlo.
VIS_MIN_SCORE: float = 0.32

# En la "antigua" no había umbral de fusión; lo fijamos a 0.0 (=desactivado).
FUSION_MIN_VSCORE: float = 0.0

# Peso del visual en la probabilidad final (algo más alto → más "antigua")
VISUAL_SUPPORT_WEIGHT: float = 0.22

FUSE_STRATEGY: str = "gate"
SCORE_BOOST_CAP: float = 1.10
BASE_SCORE_THR: float = 0.55
CLASS_SCORE_THR: dict[str, float] = {}
CLASS_SCORE_THR_BY_ID: dict[int, float] = {}

# Compatibilidad con la versión “nueva” (union capada); aquí no afectan.
MAX_ENLARGE_FACTOR: float = 1.90
UNION_MAX_FACTOR: float = 1.90

# ============================================================
# ESTABILIDAD TEMPORAL Y OVERLAY
# ============================================================
STABILITY_MIN_HITS: int = 2
STABILITY_IOU: float = 0.50
STABILITY_WINDOW: int = 6

EXCLUSION_MODE: str = "mask"
