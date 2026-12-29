"""Launch the application and create the main view.
- Sets AppUserModelID (Windows) so the taskbar shows the app's own icon.
- Sets the app/window icon very early.
- Creates a system tray icon with the same logo.
"""

import os
import sys
import warnings
from pathlib import Path

# A windowed executable (PyInstaller, console=False) has no stdout/stderr, and
# the progress bars shown while downloading models would crash without them.
if sys.stdout is None:
    sys.stdout = open(os.devnull, "w", encoding="utf-8")
if sys.stderr is None:
    sys.stderr = open(os.devnull, "w", encoding="utf-8")

# --- [1] (Windows) AppUserModelID so the taskbar does not use a generic icon ---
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

# Silence noisy warnings before importing the rest
os.environ.setdefault("TRANSFORMERS_NO_ADVISORY_WARNINGS", "1")
warnings.filterwarnings("ignore", category=UserWarning,
                        message=r".*contains `beta`.*renamed internally to `bias`.*")
warnings.filterwarnings("ignore", category=UserWarning,
                        message=r".*contains `gamma`.*renamed internally to `weight`.*")

# Reduce transformers verbosity if installed
try:
    from transformers.utils import logging as hf_logging
    hf_logging.set_verbosity_error()
except Exception:
    pass

from config.ocr_setup import configure_tesseract
from gui.overlay_view import OverlayGraphicsView


# --- [2] Utility: path valid in normal and packaged (PyInstaller) mode ---
def resource_path(rel: str) -> str:
    base = Path(getattr(sys, "_MEIPASS", Path(__file__).resolve().parent))
    return str(base / rel)


# Keep global references so the tray icon is not garbage-collected
_tray = None


def main():
    """Application entry point (configures Tesseract and launches the UI)."""
    app = QApplication(sys.argv)

    # --- [3] Single icon ---
    icon_rel = "assets/DP_icon.ico"          # same name as in DarkPatternDetector.spec
    icon_file = Path(resource_path(icon_rel))
    app_icon = QIcon(str(icon_file)) if icon_file.exists() else QIcon()

    # Application / Qt window icon
    if not app_icon.isNull():
        app.setWindowIcon(app_icon)

    # --- [4] Configure Tesseract ---
    try:
        configure_tesseract(strict=True)
    except Exception as e:
        QMessageBox.critical(None, "Tesseract not found", f"Details: {e}")
        sys.exit(2)

    # --- [5] Main window ---
    view = OverlayGraphicsView()
    # Make sure the main window also gets the icon explicitly
    if not app_icon.isNull():
        try:
            view.setWindowIcon(app_icon)
        except Exception:
            pass

    # --- [6] System tray icon (bottom right) ---
    global _tray
    if QSystemTrayIcon.isSystemTrayAvailable() and not app_icon.isNull():
        _tray = QSystemTrayIcon(app_icon, parent=view)
        # Basic tray menu (Quit)
        menu = QMenu()
        quit_action = QAction("Quit", menu)
        quit_action.triggered.connect(app.quit)
        menu.addAction(quit_action)
        _tray.setContextMenu(menu)
        _tray.setToolTip("DarkPatterns")
        _tray.show()  # <- it does not show without this

    sys.exit(app.exec())


if __name__ == "__main__":
    main()
