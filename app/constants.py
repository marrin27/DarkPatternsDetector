"""
Valores globales de configuración y mapeos de etiquetas.
Se mantiene todo en un único sitio para que el resto de módulos
no dependan del hard-coding de la GPU o de los nombres de clase.
"""
import os
import torch
from enum import Enum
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