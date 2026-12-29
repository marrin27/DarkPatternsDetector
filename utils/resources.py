from __future__ import annotations

from pathlib import Path
import os
import sys


def resource_path(rel: str) -> str:
    """Return a valid path both in normal runs and under PyInstaller (onefile).

    When packaged with --onefile, PyInstaller extracts resources to a
    temporary directory and exposes its path in `sys._MEIPASS`.
    """
    base = Path(getattr(sys, "_MEIPASS", Path(__file__).resolve().parent.parent))
    return str(base / rel)



def find_detector_checkpoint() -> str:
    """Path of the region detector weights (DP_DETECTOR or detector.pth)."""
    return os.environ.get("DP_DETECTOR", "").strip() or resource_path("detector.pth")
