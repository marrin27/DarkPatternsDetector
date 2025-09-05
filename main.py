"""
Lanza la aplicación y crea la vista principal.
"""
import os
import sys
import warnings
from PyQt6.QtWidgets import QApplication, QMessageBox
from PyQt6.QtGui import QIcon
from pathlib import Path

# Silenciar avisos ruidosos antes de importar el resto
os.environ.setdefault("TRANSFORMERS_NO_ADVISORY_WARNINGS", "1")
warnings.filterwarnings("ignore", category=UserWarning,
                        message=r".*contains `beta`.*renamed internally to `bias`.*")
warnings.filterwarnings("ignore", category=UserWarning,
                        message=r".*contains `gamma`.*renamed internally to `weight`.*")

# Reducir verbosidad de transformers si está instalado
try:
    from transformers.utils import logging as hf_logging
    hf_logging.set_verbosity_error()
except Exception:
    pass

from config.ocr_setup import configure_tesseract
from gui.overlay_view import OverlayGraphicsView


# --- Bloque opcional: icono de ventana ---
def resource_path(rel: str) -> str:
    """
    Devuelve la ruta válida tanto en ejecución normal como empaquetada (PyInstaller).
    """
    base = Path(getattr(sys, "_MEIPASS", Path(__file__).resolve().parent))
    return str(base / rel)
# --- fin bloque ---


def main():
    """Punto de entrada de la aplicación (configura Tesseract y lanza la UI)."""
    app = QApplication(sys.argv)

    # Asignar icono de ventana si existe (opcional)
    icon_candidate = Path("assets/DP_Icon.ico")
    if icon_candidate.exists():
        app.setWindowIcon(QIcon(resource_path("assets/DP_icon.ico")))

    # Configurar Tesseract para ejecutables empaquetados (sin configuración externa)
    try:
        configure_tesseract(strict=True)
    except Exception as e:
        # Fallo crítico: no se encontró el binario/tessdata empaquetado
        QMessageBox.critical(None, "Tesseract no encontrado", f"Detalle: {e}")
        sys.exit(2)

    OverlayGraphicsView()
    sys.exit(app.exec())


if __name__ == "__main__":
    main()
