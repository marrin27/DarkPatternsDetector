# PyInstaller spec for DarkPatterns (one-dir)
# - Keeps heavy libraries uncompressed (fast startup).
# - Includes Tesseract binaries/data when present.
# - Uses the same icon for the executable and the app (assets/DP_icon.ico).

from pathlib import Path
import os
import sys

from PyInstaller.building.build_main import Analysis
from PyInstaller.building.api import COLLECT, EXE, PYZ
from PyInstaller.utils.hooks import collect_all, collect_submodules

block_cipher = None


def _collect_pkg(name: str):
    """Collect a package's data/binaries/hidden imports, if any."""
    try:
        data, bins, hidden = collect_all(name)
        return list(data), list(bins), list(hidden)
    except Exception:
        return [], [], []


def _extend_from_pkg(name: str):
    """Extend the global lists with the package contents."""
    data, bins, hidden = _collect_pkg(name)
    datas.extend(data)
    binaries.extend(bins)
    hiddenimports.extend(hidden)


# PyInstaller 6.15 may run the spec without __file__ (e.g. from a tmp path)
_spec_file = globals().get("__file__")
if _spec_file:
    PROJ = Path(_spec_file).resolve().parent
else:
    PROJ = Path.cwd()

datas = []
binaries = []
hiddenimports = []

# --- Packages that usually need resources/data at runtime ---
for pkg in ("qtawesome", "PIL", "matplotlib", "sklearn", "mss", "fpdf"):
    _extend_from_pkg(pkg)

# --- Packages with dynamic imports: tell PyInstaller ---
for pkg in ("cv2", "torch", "torchvision", "transformers", "tokenizers"):
    try:
        hiddenimports += collect_submodules(pkg)
    except Exception:
        pass

# --- First-party assets: assets/ -> assets/ inside dist ---
assets_dir = PROJ / "assets"
if assets_dir.is_dir():
    for item in assets_dir.rglob("*"):
        if item.is_file():
            rel = item.relative_to(assets_dir)
            dest = Path("assets") / rel.parent
            datas.append((str(item), str(dest)))

# --- Fonts/resources for reports ---
report_dir = PROJ / "report"
if report_dir.is_dir():
    for font in report_dir.glob("*.ttf"):
        datas.append((str(font), "report"))

# --- Model checkpoint (if it sits next to the project) ---
model_pth = PROJ / "model.pth"
if model_pth.is_file():
    datas.append((str(model_pth), "."))

# --- Local Hugging Face cache/downloads (optional) ---
hf_root = PROJ / "hf_models"
if hf_root.is_dir():
    for node in hf_root.rglob("*"):
        if node.is_file():
            rel = node.relative_to(hf_root)
            dest = Path("hf_models") / rel.parent
            datas.append((str(node), str(dest)))


# --- Include local Tesseract if installed or embedded ---
def _include_tesseract_tree(base: Path):
    """Include the executable and tessdata in the one-dir bundle."""
    exe = base / ("tesseract.exe" if os.name == "nt" else "tesseract")
    if exe.is_file():
        # Placed in the "tesseract" subfolder, where configure_tesseract() will find it
        binaries.append((str(exe), "tesseract"))
    tessdata = base / "tessdata"
    if tessdata.is_dir():
        for file in tessdata.rglob("*"):
            if file.is_file():
                rel = file.relative_to(tessdata)
                dest = Path("tesseract") / "tessdata" / rel.parent
                datas.append((str(file), str(dest)))


# 1) Tree embedded in the repo: ./tesseract
local_tess = PROJ / "tesseract"
if local_tess.exists():
    _include_tesseract_tree(local_tess)
else:
    # 2) Windows: usual paths or TESSERACT_PREFIX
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

# --- Runtime environment hook (optional) ---
runtime_hook = PROJ / "pyinstaller_hooks" / "runtime_env.py"
runtime_hooks = [str(runtime_hook)] if runtime_hook.is_file() else []

# === Analysis ===
a = Analysis(
    [str(PROJ / "main.py")],
    pathex=[str(PROJ)],
    binaries=binaries,
    datas=datas,
    hiddenimports=hiddenimports,
    hookspath=[],          # add the path to your own hooks here, if any
    hooksconfig={},
    runtime_hooks=runtime_hooks,
    excludes=["PyQt5"],    # the app uses PyQt6
    win_no_prefer_redirects=False,
    win_private_assemblies=False,
    cipher=block_cipher,
    noarchive=False,       # one-dir (keep False; True compresses the .pyz inside dist)
)

pyz = PYZ(a.pure, a.zipped_data, cipher=block_cipher)

# --- Single icon: use assets/DP_icon.ico ---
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
    console=False,          # GUI app (no console)
    icon=icon_path,         # executable icon (Explorer / taskbar at launch)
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
