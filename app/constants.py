"""
Valores globales de configuración y mapeos de etiquetas.
Se mantiene todo en un único sitio para que el resto de módulos
no dependan del hard-coding de la GPU o de los nombres de clase.
"""
import os
from tkinter.tix import MAX
from typing import Dict, Sequence, Tuple
import torch
from enum import Enum
from PIL import Image
from PyQt6.QtGui  import QColor
# Evita que Transformers intente cargar TensorFlow / JAX
os.environ["TRANSFORMERS_NO_TF"] = "1"
os.environ["TRANSFORMERS_NO_FLAX"] = "1"

DEVICE: torch.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

LABELS = {
    0: "Intrusive pop-ups",        1: "Trick wording",          2: "Visual interference",
    3: "Preselection",             4: "Fake Urgency",           5: "Deceptive offer",
    6: "Obstruction",              7: "Fake social proof",      8: "Confirmshaming",
    9: "Forced Action",            10: "Forced Continuity",     11: "Hidden Information",
    12: "Hidden costs",            13: "Disguised ads",         14: "Comparison prevention"
}

LABEL_DESCRIPTIONS = {
    0:  "Interrumpe la interacción para captar tu atención o forzarte a realizar alguna acción.",
    1:  "Te induce al error para que hagas algo que normalmente no harías.",
    2:  "Desvia la atención o dificulta la accion no deseada por la app.",
    3:  "Guiar tu decisión sin que lo notes.",
    4:  "Simula urgencia para que tomes una decisión rápida.",
    5:  "No es lo que parece o esconden condiciones importantes.",
    6:  "Evitar que abandones una acción .",
    7:  "Comentario, puntuacion o indicador social simulado o exagerado para influir en tu decisión.",
    8:  "Te hace sentir culpable si no lo aceptas .",
    9:  "Obligarte a realizar acciones innecesarias o no deseadas para continuar.",
    10: "Dificulta la cancelación o baja, o mantiene el servicio activo sin consentimiento claro.",
    11: "Información relevante oculta o muy poco visible.",
    12: "Coste o gasto adicional oculto",
    13: "Publicidad disfrazada de contenido real",
    14: "Impedir o dificultar la comparación entre productos o servicios."
}


CONFIDENCE_THRESHOLD: float = 0.8

class DetectionStatus(Enum):
    THINKING          = "🧠 Pensando..."
    PAUSED            = "🛑 Pausado"
    NO_REGIONS        = "🚫 No se encontraron regiones"
    DETECTED          = "✅ Detección realizada"
    REPORT_GENERATING = "📄 Generando informe..."
    REPORT_READY      = "✅ Informe generado"
    REPORT_CANCELLED  = "❌ Generación cancelada"
    AUDIT_CAPTURED   = "✅ Captura realizada"
    AUDIT_WAITING = "⏳ Esperando captura"
    AUDIT_CAPTURING ="📸 Generando captura"
    LIMIT_REACHED = "🚫 Límite alcanzado."
    CLOSING = "🔚 Cerrando..."
    
    # ====== NUEVOS MODOS DE USO ======
class DetectionMode(Enum):                                           # NEW
    LIVE  = "Modo Vigilancia en Vivo"        # detección continua / runtime
    AUDIT = "Modo Auditoría Instantánea"     # capturas bajo demanda


# === PALETA DE COLORES GLOBAL (máx. 3) ===============================
PRIMARY_COLOR      = QColor(34, 113, 179, 200)
PRIMARY_COLOR_H    = QColor(34, 113, 179, 230)
SECONDARY_COLOR    = QColor(255, 193,   7, 255)      # ámbar
BORDER_COLOR       = PRIMARY_COLOR
HOVER_COLOR        = SECONDARY_COLOR
BOX_BG_COLOR       = QColor(255, 193, 7, 25)

TOOLTIP_BG_COLOR   = "rgba(30,30,35,225)"
TOOLTIP_BORDER     = SECONDARY_COLOR.name()
TOOLTIP_FONT       = "'Segoe UI', Arial, sans-serif"
# ====== PALETA UNIFICADA ======
MENU_COLOR       = PRIMARY_COLOR
MENU_COLOR_HOVER = PRIMARY_COLOR_H
BORDER_COLOR     = SECONDARY_COLOR
BORDER_WIDTH     = 4
BUTTON_ICON_SIZE = 24
MENU_WIDTH       = 485
MENU_HEIGHT      = 32

TOGGLE_MARGIN_X= 1

# --- NUEVAS CONSTANTES PÚBLICAS DE LÍMITE (según petición) -------------
LIMIT_REACHED = "🚫 Límite alcanzado."   # NEW: constante pública para avisos
MAX_DETECTIONS=50                        # (ya presente)

# ======== Tooltips ========

TOOLTIP_BG_COLOR = "rgba(30,30,35,0.96)"
TOOLTIP_FG_COLOR = "#FFFFFF"
TOOLTIP_BORDER   = SECONDARY_COLOR
TOOLTIP_FONT     = "Segoe UI, Arial, sans-serif"
TOOLTIP_PAD_PX   = 6
TOOLTIP_RADIUS   = 6

def global_stylesheet() -> str:
    """
    Hoja de estilos que unifica tooltips y pequeños detalles visuales.
    Se puede aplicar con: QApplication.instance().setStyleSheet(global_stylesheet()).
    """
    return f"""
    QToolTip {{
        color: {TOOLTIP_FG_COLOR};
        background-color: {TOOLTIP_BG_COLOR};
        border: 1px solid {TOOLTIP_BORDER};
        padding: {TOOLTIP_PAD_PX}px;
        border-radius: {TOOLTIP_RADIUS}px;
        font-family: {TOOLTIP_FONT};
        font-size: 11px;
    }}
    """

BBox = Tuple[int, int, int, int]
Detection = Tuple[BBox, str, float, str]        # ((x1,y1,x2,y2), label, score, text)
InformeItem = Tuple[Image.Image, Sequence[Detection]]

# ---------------------- PALETA (profesional, sobria) ----------------------
AMBER_HEX = "#FFC107"                      # acento (no exclusivo)
AMBER_RGB = (255, 193, 7, 255)
CHARCOAL  = (34, 37, 41)                   # texto
GRAY_1    = (220, 220, 220)                # líneas claras
GRAY_2    = (160, 160, 160)                # líneas medias
GRAY_3    = (80, 80, 80)                   # texto secundario

# Intención por patrón (editable). Keys: ids numéricos de LABELS.
INTENT_BY_ID: Dict[int, str] = {
    0: "Captar atención y forzar aceptación o clic.",
    1: "Inducir elección desfavorable mediante ambigüedad.",
    2: "Desviar la atención de la opción preferida por el usuario.",
    3: "Sesgar la decisión con valores preseleccionados.",
    4: "Acelerar la decisión con escasez/urgencia ficticia.",
    5: "Inducir compra/registro ocultando condiciones clave.",
    6: "Frenar salida/cancelación con fricción artificial.",
    7: "Aumentar confianza con pruebas sociales falsas/exageradas.",
    8: "Culpabilizar para aceptar la opción ofrecida.",
    9: "Obligar pasos adicionales innecesarios para continuar.",
    10: "Mantener cobros/servicios dificultando la baja.",
    11: "Ocultar información relevante para la decisión.",
    12: "Ocultar recargos o costes adicionales.",
    13: "Hacer pasar publicidad por contenido legítimo.",
    14: "Impedir comparar alternativas de forma transparente.",
}