# PyInstaller spec para DarkPatterns (one-dir)
# - Mantiene librerías pesadas sin comprimir (arranque rápido).
# - Incluye binarios/datos de Tesseract si están presentes.
# - Unifica el icono del ejecutable con el usado por la app (assets/DP_icon.ico).

from pathlib import Path
import os
import sys

from PyInstaller.building.build_main import Analysis
from PyInstaller.building.api import COLLECT, EXE, PYZ
from PyInstaller.utils.hooks import collect_all, collect_submodules

block_cipher = None


def _collect_pkg(name: str):
    """Recoge datos/binarios/imports ocultos de un paquete si existen."""
    try:
        data, bins, hidden = collect_all(name)
        return list(data), list(bins), list(hidden)
    except Exception:
        return [], [], []


def _extend_from_pkg(name: str):
    """Extiende las listas globales con el contenido del paquete."""
    data, bins, hidden = _collect_pkg(name)
    datas.extend(data)
    binaries.extend(bins)
    hiddenimports.extend(hidden)


# PyInstaller 6.15 puede ejecutar el spec sin __file__ (p.ej., desde ruta tmp)
_spec_file = globals().get("__file__")
if _spec_file:
    PROJ = Path(_spec_file).resolve().parent
else:
    PROJ = Path.cwd()

datas = []
binaries = []
hiddenimports = []

# --- Paquetes que suelen necesitar recursos/datos en runtime ---
for pkg in ("qtawesome", "PIL", "matplotlib", "sklearn", "mss", "fpdf"):
    _extend_from_pkg(pkg)

# --- Paquetes con imports dinámicos: avisa a PyInstaller ---
for pkg in ("cv2", "torch", "torchvision", "transformers", "tokenizers"):
    try:
        hiddenimports += collect_submodules(pkg)
    except Exception:
        pass

# --- Activos de primer partido: assets/ -> assets/ dentro del dist ---
assets_dir = PROJ / "assets"
if assets_dir.is_dir():
    for item in assets_dir.rglob("*"):
        if item.is_file():
            rel = item.relative_to(assets_dir)
            dest = Path("assets") / rel.parent
            datas.append((str(item), str(dest)))

# --- Fuentes/recursos para informes ---
report_dir = PROJ / "report"
if report_dir.is_dir():
    for font in report_dir.glob("*.ttf"):
        datas.append((str(font), "report"))

# --- Checkpoint del modelo (si existe junto al proyecto) ---
model_pth = PROJ / "model.pth"
if model_pth.is_file():
    datas.append((str(model_pth), "."))

# --- Caché/descargas locales de Hugging Face (opcional) ---
hf_root = PROJ / "hf_models"
if hf_root.is_dir():
    for node in hf_root.rglob("*"):
        if node.is_file():
            rel = node.relative_to(hf_root)
            dest = Path("hf_models") / rel.parent
            datas.append((str(node), str(dest)))


# --- Incluir Tesseract local si está instalado o embebido ---
def _include_tesseract_tree(base: Path):
    """Incluye el ejecutable y tessdata dentro del bundle one-dir."""
    exe = base / ("tesseract.exe" if os.name == "nt" else "tesseract")
    if exe.is_file():
        # Lo colocamos en subcarpeta "tesseract" y lo localizará configure_tesseract()
        binaries.append((str(exe), "tesseract"))
    tessdata = base / "tessdata"
    if tessdata.is_dir():
        for file in tessdata.rglob("*"):
            if file.is_file():
                rel = file.relative_to(tessdata)
                dest = Path("tesseract") / "tessdata" / rel.parent
                datas.append((str(file), str(dest)))


# 1) Árbol embebido en el repo: ./tesseract
local_tess = PROJ / "tesseract"
if local_tess.exists():
    _include_tesseract_tree(local_tess)
else:
    # 2) Windows: rutas típicas o TESSERACT_PREFIX
    win_candidates = []
    env_prefix = os.environ.get("TESSERACT_PREFIX", "").strip()
    if env_prefix:
        win_candidates.append(Path(env_prefix))
    win_candidates += [
        Path(r"C:\Program Files\Tesseract-OCR"),
        Path(r"C:\Program Files (x86)\Tesseract-OCR"),
    ]
    for base in win_candidates:
        try:
            if (base / "tessdata").is_dir():
                _include_tesseract_tree(base)
                break
        except Exception:
            pass

# --- Hook de entorno en runtime (opcional) ---
runtime_hook = PROJ / "pyinstaller_hooks" / "runtime_env.py"
runtime_hooks = [str(runtime_hook)] if runtime_hook.is_file() else []

# === Analysis ===
a = Analysis(
    [str(PROJ / "main.py")],
    pathex=[str(PROJ)],
    binaries=binaries,
    datas=datas,
    hiddenimports=hiddenimports,
    hookspath=[],          # si tienes hooks propios, añade su ruta aquí
    hooksconfig={},
    runtime_hooks=runtime_hooks,
    excludes=["PyQt5"],    # usas PyQt6
    win_no_prefer_redirects=False,
    win_private_assemblies=False,
    cipher=block_cipher,
    noarchive=False,       # one-dir (mantén False; True comprime .pyz dentro de dist)
)

pyz = PYZ(a.pure, a.zipped_data, cipher=block_cipher)

# --- Icono unificado: usar assets/DP_icon.ico ---
icon_path = None
icon_candidate = assets_dir / "DP_icon.ico"
if icon_candidate.is_file():
    icon_path = str(icon_candidate)

# === EXE ===
exe = EXE(
    pyz,
    a.scripts,
    [],
    exclude_binaries=True,
    name="DarkPatterns",
    debug=False,
    bootloader_ignore_signals=False,
    strip=False,
    upx=False,
    console=False,          # app de GUI (sin consola)
    icon=icon_path,         # icono del ejecutable (Explorer / barra de tareas al inicio)
)

# === COLLECT (one-dir) ===
coll = COLLECT(
    exe,
    a.binaries,
    a.zipfiles,
    a.datas,
    strip=False,
    upx=False,
    upx_exclude=[],
    name="DarkPatterns",
)
