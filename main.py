"""
Lanza la aplicación y crea la vista principal.
- Establece AppUserModelID (Windows) para que la barra de tareas muestre TU icono.
- Fija el icono de la app/ventana muy pronto.
- Crea un icono de bandeja (system tray) con el mismo logo.
"""

import os
import sys
import warnings
from pathlib import Path

# --- [1] (Windows) AppUserModelID para que la barra de tareas no use un icono genérico ---
try:
    if os.name == "nt":
        import ctypes
        ctypes.windll.shell32.SetCurrentProcessExplicitAppUserModelID(
            "com.darkpatterns.app"
        )
except Exception:
    pass

# PyQt6
from PyQt6.QtWidgets import QApplication, QMessageBox, QSystemTrayIcon, QMenu
from PyQt6.QtGui import QIcon, QAction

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


# --- [2] Utilidad: ruta válida en modo normal y empaquetado (PyInstaller) ---
def resource_path(rel: str) -> str:
    base = Path(getattr(sys, "_MEIPASS", Path(__file__).resolve().parent))
    return str(base / rel)


# Mantén referencias globales para evitar GC del tray icon
_tray = None


def main():
    """Punto de entrada de la aplicación (configura Tesseract y lanza la UI)."""
    app = QApplication(sys.argv)

    # --- [3] Icono unificado ---
    icon_rel = "assets/DP_icon.ico"          # mismo nombre que en app.spec
    icon_file = Path(icon_rel)
    app_icon = QIcon(resource_path(icon_rel)) if icon_file.exists() else QIcon()

    # Icono de la aplicación / ventanas Qt
    if not app_icon.isNull():
        app.setWindowIcon(app_icon)

    # --- [4] Configurar Tesseract ---
    try:
        configure_tesseract(strict=True)
    except Exception as e:
        QMessageBox.critical(None, "Tesseract no encontrado", f"Detalle: {e}")
        sys.exit(2)

    # --- [5] Ventana principal ---
    view = OverlayGraphicsView()
    # Asegura que la ventana principal también tenga el icono explícitamente
    if not app_icon.isNull():
        try:
            view.setWindowIcon(app_icon)
        except Exception:
            pass

    # --- [6] Icono en bandeja del sistema (abajo a la derecha) ---
    global _tray
    if QSystemTrayIcon.isSystemTrayAvailable() and not app_icon.isNull():
        _tray = QSystemTrayIcon(app_icon, parent=view)
        # Menú básico del tray (Salir)
        menu = QMenu()
        quit_action = QAction("Salir", menu)
        quit_action.triggered.connect(app.quit)
        menu.addAction(quit_action)
        _tray.setContextMenu(menu)
        _tray.setToolTip("DarkPatterns")
        _tray.show()  # <- sin esto no aparece

    sys.exit(app.exec())


if __name__ == "__main__":
    main()
    
"hola".split