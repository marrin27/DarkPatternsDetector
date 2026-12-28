"""Configuración robusta de Tesseract (Windows/Linux) con rutas ASCII-seguras
y SIN ventanas de consola en subprocesos (pytesseract).
"""
from __future__ import annotations
import os, sys, shutil, tempfile, subprocess
from pathlib import Path
from typing import Iterable, Dict, Optional, Tuple
import pytesseract

# ─────────────────────────────────────────────────────────────────────────────
# Utilidades básicas
# ─────────────────────────────────────────────────────────────────────────────
def _is_windows() -> bool:
    return sys.platform.startswith("win")

def _has_non_ascii(p: str | Path) -> bool:
    try:
        str(p).encode("ascii")
        return False
    except UnicodeEncodeError:
        return True

def _strip_quotes_and_slashes(s: str) -> str:
    s = s.strip()
    if (len(s) >= 2) and (s[0] == s[-1]) and s[0] in ("'", '"'):
        s = s[1:-1]
    while s.endswith("\\") or s.endswith("/"):
        s = s[:-1]
    return s

def _to_short_path(path: Path) -> Optional[Path]:
    if not _is_windows():
        return None
    try:
        import ctypes
        from ctypes import wintypes
        GetShortPathNameW = ctypes.windll.kernel32.GetShortPathNameW
        GetShortPathNameW.argtypes = [wintypes.LPCWSTR, wintypes.LPWSTR, wintypes.DWORD]
        GetShortPathNameW.restype = wintypes.DWORD
        s = str(path)
        if not os.path.exists(s):
            return None
        n = GetShortPathNameW(s, None, 0)
        if n == 0:
            return None
        buf = ctypes.create_unicode_buffer(n)
        if GetShortPathNameW(s, buf, n) == 0:
            return None
        return Path(buf.value)
    except Exception:
        return None

def _copy_tessdata_to_localappdata(tessdata_src: Path) -> Path:
    base = Path(os.environ.get("LOCALAPPDATA", tempfile.gettempdir()))
    parent = base / "ClarusDP" / "tesseract"
    dst = parent / "tessdata"
    parent.mkdir(parents=True, exist_ok=True)
    if not dst.exists():
        shutil.copytree(tessdata_src, dst)
    else:
        for f in tessdata_src.glob("*"):
            if f.is_file():
                shutil.copy2(f, dst / f.name)
    return parent

def _ensure_langs_available(tess_parent: Path, langs: Iterable[str]) -> None:
    missing = []
    for lang in langs:
        if not (tess_parent / "tessdata" / f"{lang}.traineddata").is_file():
            missing.append(lang)
    if missing:
        raise RuntimeError(
            "Faltan modelos en tessdata: " + ", ".join(missing) +
            ". Colócalos en <TESSDATA_PREFIX>\\tessdata\\."
        )

def _roots_candidates() -> list[Path]:
    roots = [Path(__file__).parent, Path(os.getcwd())]
    meipass = getattr(sys, "_MEIPASS", None)
    if meipass:
        roots.append(Path(meipass))
    try:
        roots.append(Path(sys.executable).parent)
    except Exception:
        pass
    out, seen = [], set()
    for r in roots:
        k = r.as_posix()
        if k not in seen:
            out.append(r); seen.add(k)
    return out

def _expected_tree(parent: Path) -> Tuple[Path, Path]:
    tesseract_dir = parent / "tesseract"
    tessdata_dir  = tesseract_dir / "tessdata"
    return tesseract_dir, tessdata_dir

def _preserve_short_or_ascii(p: Path) -> str:
    ps = str(p)
    sp = _to_short_path(p) if _is_windows() else None
    return _strip_quotes_and_slashes(str(sp) if sp else ps)

# ─────────────────────────────────────────────────────────────────────────────
# Parche UTF-8 y, sobre todo, PARCHE “SIN CONSOLA” para pytesseract
# ─────────────────────────────────────────────────────────────────────────────
def _patch_utf8():
    mod = pytesseract.pytesseract
    if hasattr(mod, "get_errors"):
        _orig = mod.get_errors
        def _u(b):
            try:
                s = _orig(b)
                return s if isinstance(s, str) else bytes(b).decode("utf-8", "replace")
            except Exception:
                return bytes(b).decode("utf-8", "replace")
        mod.get_errors = _u  # type: ignore

def _patch_pytesseract_no_console():
    """
    En Windows, fuerza a pytesseract a lanzar 'tesseract' SIN abrir ventana.
    Sobrescribe get_subprocess_args() para añadir:
      - startupinfo.dwFlags |= STARTF_USESHOWWINDOW
      - creationflags = CREATE_NO_WINDOW
    """
    if not _is_windows():
        return
    mod = pytesseract.pytesseract

    # Guardar original si existe (algunas versiones no lo exponen).
    _orig_get = getattr(mod, "get_subprocess_args", None)

    def _get_subprocess_args_no_console(*args, **kwargs):
        # Base: tuberías estándar
        ret = {"stdin": subprocess.PIPE, "stdout": subprocess.PIPE, "stderr": subprocess.PIPE}
        # Si la versión original aportaba algo más (p. ej. env), presérvalo
        if callable(_orig_get):
            try:
                base = _orig_get(*args, **kwargs) or {}
                ret.update(base)
            except Exception:
                pass
        # Forzar flags para no mostrar ventana
        si = subprocess.STARTUPINFO()
        si.dwFlags |= subprocess.STARTF_USESHOWWINDOW
        ret["startupinfo"] = si
        ret["creationflags"] = 0x08000000  # CREATE_NO_WINDOW
        return ret

    mod.get_subprocess_args = _get_subprocess_args_no_console  # type: ignore

# ─────────────────────────────────────────────────────────────────────────────
# API pública
# ─────────────────────────────────────────────────────────────────────────────
def configure_tesseract(strict: bool = True,
                        required_langs: Iterable[str] = ("eng", "spa")
                        ) -> Dict[str, Optional[str]]:
    """
    Configura Tesseract empacado en el proyecto:
      ./tesseract/
        ├─ tesseract.exe
        └─ tessdata/
            └─ *.traineddata

    IMPORTANTE: TESSDATA_PREFIX = ./tesseract   (el PADRE de 'tessdata')
    """
    os.environ.setdefault("PYTHONUTF8", "1")
    os.environ.setdefault("PYTHONIOENCODING", "utf-8")
    _patch_utf8()
    _patch_pytesseract_no_console()  # ← clave para evitar “flash” de consola

    info: Dict[str, Optional[str]] = {"cmd": None, "tessdata": None}

    if os.environ.get("TESSDATA_PREFIX"):
        os.environ["TESSDATA_PREFIX"] = _strip_quotes_and_slashes(os.environ["TESSDATA_PREFIX"])

    for root in _roots_candidates():
        tesseract_dir, tessdata_dir = _expected_tree(root)
        if not tessdata_dir.is_dir():
            continue

        exe = tesseract_dir / ("tesseract.exe" if _is_windows() else "tesseract")
        if exe.is_file():
            pytesseract.pytesseract.tesseract_cmd = _preserve_short_or_ascii(exe)
            info["cmd"] = _preserve_short_or_ascii(exe)

        tess_parent = tesseract_dir
        if _is_windows():
            if _has_non_ascii(tess_parent) and _to_short_path(tess_parent) is None:
                tess_parent = _copy_tessdata_to_localappdata(tessdata_dir)

        _ensure_langs_available(tess_parent, required_langs)

        os.environ["TESSDATA_PREFIX"] = _preserve_short_or_ascii(tess_parent)
        info["tessdata"] = _preserve_short_or_ascii(tess_parent / "tessdata")
        return info

    if strict:
        raise RuntimeError(
            "No se encontró la estructura tesseract/tessdata en el proyecto.\n"
            "Asegura eng.traineddata y spa.traineddata en tesseract\\tessdata\\."
        )
    return info

def build_tessdata_config() -> str:
    prefix = os.environ.get("TESSDATA_PREFIX", "")
    if not prefix:
        raise RuntimeError("TESSDATA_PREFIX no está configurado; llama antes a configure_tesseract().")
    tess = Path(prefix) / "tessdata"
    return f"--tessdata-dir {_preserve_short_or_ascii(tess)}"

def print_effective_tesseract_setup():
    print("[tesseract/debug] tesseract_cmd=", getattr(pytesseract.pytesseract, "tesseract_cmd", None))
    print("[tesseract/debug] TESSDATA_PREFIX=", os.environ.get("TESSDATA_PREFIX"))
    td = (Path(os.environ["TESSDATA_PREFIX"]) / "tessdata") if os.environ.get("TESSDATA_PREFIX") else None
    print("[tesseract/debug] tessdata_dir=", _preserve_short_or_ascii(td) if td else None)

# Auto-bootstrap suave con rutas relativas
try:
    if not os.environ.get("TESSDATA_PREFIX"):
        configure_tesseract(strict=False)
except Exception:
    pass
