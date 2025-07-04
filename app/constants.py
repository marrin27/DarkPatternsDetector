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

CONFIDENCE_THRESHOLD: float = 0.5

class DetectionStatus(Enum):
    THINKING          = "🧠 Pensando..."
    PAUSED            = "🛑 Pausado"
    NO_REGIONS        = "🚫 No se encontraron regiones"
    DETECTED          = "✅ Detección realizada"
    REPORT_GENERATING = "📄 Generando informe..."
    REPORT_READY      = "✅ Informe generado"
    REPORT_CANCELLED  = "❌ Generación cancelada"