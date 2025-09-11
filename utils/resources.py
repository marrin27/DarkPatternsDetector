from __future__ import annotations

from pathlib import Path
import sys


def resource_path(rel: str) -> str:
    """Devuelve una ruta válida tanto en ejecución normal como en PyInstaller (onefile).

    Cuando se ejecuta empaquetado con --onefile, PyInstaller extrae los recursos
    a un directorio temporal y expone su ruta en `sys._MEIPASS`.
    """
    base = Path(getattr(sys, "_MEIPASS", Path(__file__).resolve().parent.parent))
    return str(base / rel)

