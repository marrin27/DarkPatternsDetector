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
# MÉTRICAS Y RENDIMIENTO (opcional)
# ============================================================
# Activa logging JSONL de tiempos/consumo (también se puede activar con env var DP_PERF=1)
PERF_LOG: bool = True
# Directorio de salida para logs de rendimiento
PERF_DIR: str = "build/perf_logs"

# ============================================================
# DETECCIÓN Y CLASIFICACIÓN
# ============================================================
# Umbral mínimo de confianza para aceptar una detección
CONFIDENCE_THRESHOLD: float = 0.0
NMS_IOU: float = 0.25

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
    """Estados de la interfaz y del pipeline de detección/informe."""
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
    """Modos de funcionamiento de la aplicación.

    - ``LIVE``: vigilancia continua con detección en tiempo real.
    - ``AUDIT``: capturas bajo demanda con procesamiento en cola.
    """
    LIVE  = "Modo Vigilancia"
    AUDIT = "Modo Auditoría"

# ============================================================
# PARÁMETROS DE DETECCIÓN Y OCR
# ============================================================

# Número máximo de detecciones por ejecución (LIVE/AUDIT)
MAX_DETECTIONS: int = 100  # ← RESTAURADO

# Escalado previo a la detección
DOWNSCALE_FOR_DETECT: float = 0.9  # escala para detección (0.1 - 1.0]

# Tiempo máximo de OCR por región (s)
TESSERACT_TIMEOUT_PER_ROI: float = 10

# Idiomas y parámetros de Tesseract OCR
# Usa múltiples idiomas combinados para webs en español e inglés
TESSERACT_LANGS: str = "eng+spa"
TESSERACT_OEM: int = 3   # 3 = Default
TESSERACT_PSM: int = 6   # 6 = Bloque de texto uniforme

# Depuración: imprimir resultados de OCR y configuración de Tesseract en consola
DEBUG_OCR_PRINTS: bool = True

# Ajustes básicos de OCR (se mantienen solo los no-restrictivos)
OCR_DPI: int = 400                 # DPI eficaz para Tesseract
# Reescalado mínimo previo a OCR: si la menor dimensión del ROI es
# inferior a este umbral, se reescala antes de pasar a Tesseract.
OCR_UPSCALE_MIN_DIM: int = 96

# ============================================================
# NMS y Fusión de puntuaciones
# ============================================================
# Soft-NMS removed; use hard NMS always

# Permitir o no ROIs sin texto (por defecto, exige texto)
ALLOW_NO_TEXT: bool = False

# Fusión final de scores: multimodal vs pistas visuales
OCR_MIN_WORD_CONF = 0.72   # 0.60–0.80 según agresividad
MM_SCORE_WEIGHT   = 1.0    # o 0.0 si no quieres usar la prob. multimodal en NMS

# VISUAL_CUES_WEIGHT = 0.0 # lo mantenemos apagado por ahora
VISUAL_CUES_WEIGHT: float = 0.0
MAX_TEXT_CHARS_PER_ROI = 512   
# CAMBIO


# ============================================================
# PIPELINE PARALELO
# ============================================================
QUEUE_SIZE: int = 2
CAPTURE_WAIT: float = 0.001  # pausa mínima si la cola está llena

# Tamaño base para redimensionar recortes de imagen (ROI)
IMAGE_CROP_SIZE: int = 224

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

def global_stylesheet() -> str:
    """Hoja de estilos global para tooltips (QToolTip)."""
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
from typing import Tuple
from PIL import Image
BBox = Tuple[int, int, int, int]
Detection = Tuple[BBox, str, float, str]        # ((x1,y1,x2,y2), label, score, text)
InformeItem = Tuple[Image.Image, list[Detection]]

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

# ============================================================
# PARÁMETROS DE LIMPIEZA Y FILTRADO DE OCR
# ============================================================

# Número mínimo de caracteres alfanuméricos (A–Z, 0–9) requeridos
OCR_MIN_ALNUM_CHARS: int = 2

# Proporción mínima de caracteres válidos (alfanuméricos / longitud total)
OCR_MIN_VALID_RATIO: float = 0.50

# Umbral máximo de símbolos o caracteres raros permitidos (%, $, #, etc.)
OCR_MAX_SYMBOL_RATIO: float = 0.40

# Longitud mínima aceptable (tras limpiar espacios)
OCR_MIN_LENGTH: int = 2

# Longitud máxima aceptable (además del límite duro OCR_MAX_NEW_TOKENS)
OCR_MAX_LENGTH: int = 512

# Expresión regular para detectar repeticiones absurdas tipo "aaaaaa"
OCR_REPEATED_PATTERN: str = r"^(.)\1{3,}$"

# Diccionario simple de stopwords comunes (para validar texto OCR)
# Léxico opcional simple (para filtrar ruido extremo si activas SIMPLE_LEXICON_CHECK)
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

# Comprobación léxica simplificada (desactivada por defecto)
SIMPLE_LEXICON_CHECK: bool = False

# Afinado que has aceptado
VIS_BORDER_GRAD_PCTL = 75
VIS_BORDER_GRAD_MIN  = 16.0
VIS_INNER_STD_L_MAX  = 14.0
VIS_INNER_STD_AB_MAX = 10.0
VIS_INNER_ENTROPY_MAX = 4.0

# Búsqueda local
VIS_SEARCH_PAD_FACTOR = 2.0   # 2.0–3.0 según UI

# No agrandar por agrandar (más estricto ⇧)
VIS_EXPAND_MAX_AREA_X_TEXT = 16.0
VIS_EXPAND_MAX_FRAME_FRAC  = 0.35
VIS_EXPAND_MAX_AR          = 14.0

# KMeans + flood-fill
VIS_KMEANS_K = 2
VIS_FF_MORPH_CLOSE = 3
VIS_FF_MIN_FILL_FRAC = 0.40

# Multi-bloque (pop-ups) — opcional
VIS_MULTIBLOCK_ENABLED = False

# Consenso y checks visuales
VIS_CONSENSUS_IOU: float = 0.80
VIS_STRICT_CONSENSUS: bool = True
VIS_BORDER_CHECK_ENABLED: bool = True
VIS_INNER_CHECK_ENABLED: bool = True
VIS_BORDER_MIN_COVER: float = 0.35

# Parámetros de bordes para edge-snap (Canny)
EDGE_STRIP_PX: int = 3
EDGE_PCTL_LOW: float = 75.0
EDGE_PCTL_HIGH: float = 92.0
EDGE_MIN_RUN: int = 4

# Límites de tamaño/forma de contenedores
CONTAINER_MAX_AREA_FRAC: float = 0.22
CONTAINER_MAX_AREA_X_TEXT: float = 16.0
CONTAINER_MAX_ASPECT_RATIO: float = 14.0
