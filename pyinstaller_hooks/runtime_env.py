from __future__ import annotations
import os
import sys
from pathlib import Path

def _as_dir(candidate):
    if candidate is None:
        return None
    try:
        path = Path(candidate)
    except TypeError:
        return None
    return path if path.is_dir() else None

base = None
for cand in (
    getattr(sys, "_MEIPASS", None),
    Path(sys.argv[0]).resolve().parent if sys.argv else None,
    Path(__file__).resolve().parent,
):
    path = _as_dir(cand)
    if path:
        base = path
        break

if base:
    hf_dir = _as_dir(base / "hf_models")
    if hf_dir:
        os.environ.setdefault("HF_HOME", str(hf_dir))
        os.environ.setdefault("TRANSFORMERS_CACHE", str(hf_dir))
        os.environ.setdefault("HUGGINGFACE_HUB_CACHE", str(hf_dir / "hub"))
        os.environ.setdefault("TRANSFORMERS_OFFLINE", "1")
        os.environ.setdefault("HF_HUB_OFFLINE", "1")
    tess_dir = _as_dir(base / "tesseract")
    if tess_dir:
        os.environ.setdefault("TESSDATA_PREFIX", str(tess_dir))
