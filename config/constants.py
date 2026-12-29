"""constants.py
--------------------------------
Central file for configuration and global constants of the
multimodal dark pattern detection project.

Avoids duplication and hardcoded values across modules.
"""

import os
import torch
from enum import Enum
from PyQt6.QtGui import QColor

# ============================================================
# ENVIRONMENT SETUP
# ============================================================
os.environ["TRANSFORMERS_NO_TF"] = "1"
os.environ["TRANSFORMERS_NO_FLAX"] = "1"
os.environ["TOKENIZERS_PARALLELISM"] = "false"

# Device
DEVICE: torch.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

# ============================================================
# METRICS AND PERFORMANCE (optional)
# ============================================================
PERF_LOG: bool = True
PERF_DIR: str = "build/perf_logs"

# ============================================================
# DETECTION AND CLASSIFICATION
# ============================================================
NMS_IOU: float = 0.25

LABELS = {
    0: "Intrusive pop-ups",  1: "Trick wording",        2: "Visual interference",
    3: "Preselection",       4: "Fake Urgency",         5: "Deceptive offer",
    6: "Obstruction",        7: "Fake social proof",    8: "Confirmshaming",
    9: "Forced Action",      10: "Forced Continuity",   11: "Hidden Information",
    12: "Hidden costs",      13: "Disguised ads",       14: "Comparison prevention"
}

LABEL_DESCRIPTIONS = {
    0:  "Pop-ups that interrupt you and force immediate action.",
    1:  "Wording designed to confuse you into an unwanted choice.",
    2:  "Visual elements that distract from or block the option you want.",
    3:  "An option selected by default to influence your decision.",
    4:  "Fake urgency messages that pressure you to act fast.",
    5:  "A misleading offer that hides conditions or limits information.",
    6:  "Barriers that make it hard to leave a process or page.",
    7:  "Invented or inflated social proof used to manipulate trust.",
    8:  "Messages that guilt you for declining.",
    9:  "Forced steps that add no value, required to continue.",
    10: "Obstacles to cancelling a service or subscription.",
    11: "Key information hidden or barely visible.",
    12: "Extra costs hidden until the last step.",
    13: "Advertising disguised as legitimate content.",
    14: "Designs that prevent comparing products or prices."
}

# ============================================================
# STATES AND MODES
# ============================================================
class DetectionStatus(Enum):
    THINKING          = "🧠 Thinking..."
    PAUSED            = "🛑 Paused"
    NO_REGIONS        = "🚫 No regions found"
    DETECTED          = "✅ Regions found"
    REPORT_GENERATING = "📄 Generating report..."
    REPORT_READY      = "✅ Report generated"
    REPORT_CANCELLED  = "❌ Generation cancelled"
    REPORT_ERROR      = "❌ Report error"
    AUDIT_CAPTURED    = "✅ Screenshot taken"
    AUDIT_WAITING     = "⏳ Waiting for capture"
    REPORT_AVAILABLE  = "📄 Report available"
    LIMIT_REACHED     = "🚫 Limit reached."
    CLOSING           = "🔚 Closing..."
    AUDIT_PENDING     = "🕒 Processing..."
    AUDIT_ERROR       = "❌ Capture error"
    DETECTION_ERROR   = "❌ Detection error"

class DetectionMode(Enum):
    LIVE  = "Vigilance Mode"
    AUDIT = "Audit Mode"

# ============================================================
# DETECTION AND OCR PARAMETERS
# ============================================================
MAX_DETECTIONS: int = 100
TESSERACT_TIMEOUT_PER_ROI: float = 10

TESSERACT_LANGS: str = "eng+spa"
TESSERACT_OEM: int = 3      # LSTM default
TESSERACT_PSM: int = 6      # block of text

DEBUG_OCR_PRINTS: bool = True
OCR_DPI: int = 400
OCR_UPSCALE_MIN_DIM: int = 96
# Full-frame OCR and text grouping
OCR_FULLFRAME_PSM: int = 6
OCR_FULLFRAME_MIN_DIM: int = 900
LINE_MAX_VCENTER_DELTA: float = 0.60
LINE_MAX_HGAP_FACTOR: float = 0.80
PARA_MAX_VGAP_FACTOR: float = 1.20
PARA_MIN_LINES: int = 1
TEXT_FUSE_IOU_WORD: float = 0.10
TEXT_MIN_WORDS_PER_ROI: int = 2
TEXT_LINE_MAX_VGAP: int = 8
TEXT_LINE_MAX_HGAP: int = 24


# ============================================================
# NMS and fusion
# ============================================================
ALLOW_NO_TEXT: bool = False

# Region detector (Faster R-CNN). Only used when detector.pth is present.
DETECTOR_SCORE_THR: float = 0.50   # minimum score of a detector box
DETECTOR_DUP_IOU:   float = 0.50   # above this, the OCR block already covers it
OCR_MIN_WORD_CONF: float = 0.72
MM_SCORE_WEIGHT: float = 1.0
VISUAL_CUES_WEIGHT: float = 0.0
MAX_TEXT_CHARS_PER_ROI: int = 512

# ============================================================
# PARALLEL PIPELINE
# ============================================================
QUEUE_SIZE: int = 2
CAPTURE_WAIT: float = 0.001
IMAGE_CROP_SIZE: int = 224

# ============================================================
# USER INTERFACE
# ============================================================
PRIMARY_COLOR      = QColor(34, 113, 179, 200)
PRIMARY_COLOR_H    = QColor(34, 113, 179, 230)
SECONDARY_COLOR    = QColor(255, 193, 7, 255)
HOVER_COLOR        = SECONDARY_COLOR
BOX_BG_COLOR       = QColor(255, 193, 7, 60)

MENU_COLOR         = PRIMARY_COLOR
MENU_COLOR_HOVER   = PRIMARY_COLOR_H
BORDER_COLOR       = SECONDARY_COLOR
BORDER_WIDTH       = 4

BUTTON_ICON_SIZE   = 24
MENU_WIDTH         = 515
MENU_HEIGHT        = 32

TOOLTIP_BG_COLOR   = "rgba(30,30,35,0.96)"
TOOLTIP_FG_COLOR   = "#FFFFFF"
TOOLTIP_BORDER     = SECONDARY_COLOR
TOOLTIP_FONT       = "Segoe UI, Arial, sans-serif"
TOOLTIP_PAD_PX     = 6
TOOLTIP_RADIUS     = 6

def global_stylesheet() -> str:
    return f"""
    QToolTip {{
        color: {TOOLTIP_FG_COLOR};
        background-color: {TOOLTIP_BG_COLOR};
        border: 1px solid {TOOLTIP_BORDER.name()};
        padding: {TOOLTIP_PAD_PX}px;
        border-radius: {TOOLTIP_RADIUS}px;
        font-family: "{TOOLTIP_FONT}";
        font-size: 11px;
    }}
    """

# ============================================================
# TYPES
# ============================================================
from typing import Tuple
from PIL import Image
BBox = Tuple[int, int, int, int]
Detection = Tuple[BBox, str, float, str]
InformeItem = Tuple[Image.Image, list['Detection']]

_IMAGE_EMBED_FORMAT = "PNG"
_PNG_COMPRESS_LEVEL = 6

_GRID_STEP_PX_BASE  = 100
_GRID_COLOR         = (210, 210, 210)
_GRID_LABEL_COLOR   = (60, 60, 60)

_ID_MIN_SIZE        = 16
_ID_SCALE           = 0.032
_ID_PAD             = 4

_ROW_LINE_H         = 5.2
_LANDSCAPE_RATIO    = 1.35

# ============================================================
# OCR CLEANUP / FILTERING
# ============================================================
OCR_RELAX_NUMERIC: bool = True
OCR_NUMERIC_MIN_LEN: int = 1

OCR_MIN_ALNUM_CHARS: int = 2
OCR_MIN_VALID_RATIO: float = 0.50
OCR_MAX_SYMBOL_RATIO: float = 0.40
OCR_MIN_LENGTH: int = 2
OCR_MAX_LENGTH: int = 512
OCR_REPEATED_PATTERN: str = r"^(.)\1{3,}$"

COMMON_WORDS = {
    # ES
    "de","la","que","el","en","y","a","los","del","se","las","por","un","para","con","no",
    "una","su","al","lo","como","más","pero","sus","le","ya","o","este","sí","porque","esta",
    "entre","cuando","muy","sin","sobre","también","me","hasta","hay","donde","quien","desde",
    "todo","nos","durante","todos","uno","les","ni","contra","otros","ese","eso","ante","ellos",
    "e","esto","mí","antes","algunos","qué","unos","yo","otro","otras","otra","él","tanto",
    # EN
    "the","be","to","of","and","a","in","that","have","i","it","for","not","on","with","he","as",
    "you","do","at","this","but","his","by","from","they","we","say","her","she","or","an","will",
    "my","one","all","would","there","their"
}
SIMPLE_LEXICON_CHECK: bool = False

# ============================================================
# VISUAL PARAMETERS (border, local search)
# ============================================================
# Border (Sobel on the contour band)
VIS_BORDER_GRAD_PCTL: float = 75.0
VIS_BORDER_GRAD_MIN:  float = 16.0

# Visual score weights (used in vigilance_thread)
W_BORDER: float = 0.50
W_TIGHT:  float = 0.30
W_HOMO:   float = 0.20

# Search area around the OCR text (slightly more context)
VIS_SEARCH_PAD_FACTOR: float = 2.4

# Edge-snap
EDGE_STRIP_PX: int = 3
EDGE_PCTL_LOW: float = 70.0
EDGE_PCTL_HIGH: float = 87.0
EDGE_MIN_RUN: int = 3

# Container size/shape limits (permissive rather than conservative)
CONTAINER_MAX_AREA_FRAC: float = 0.26      # max. fraction of the frame
CONTAINER_MAX_AREA_X_TEXT: float = 20.0    # times the OCR text area
CONTAINER_MAX_ASPECT_RATIO: float = 14.0

# ============================================================
# MSER and container checks
# ============================================================
MSER_MIN_AREA: int = 60
MSER_MAX_AREA: int = 200_000
MSER_DELTA: int = 5
MSER_MAX_VARIATION: float = 0.25

VIS_RECT_MIN_TEXT_COVER: float = 0.90
VIS_RECT_MAX_INNER_STD:  float = 22.0
VIS_CONSENSUS_IOU: float = 0.70

# Visual support flags and thresholds
VISUAL_ENABLED: bool = True
VIS_USE_EDGE: bool = True
VIS_USE_MSER: bool = True
VIS_SUPPORT_MIN: float = 0.35
VIS_SUPPORT_STRONG: float = 0.70

# ============================================================
# FUSION / GUARD-RAILS
# ============================================================
# This threshold is not enforced when registering candidates;
# kept for compatibility in case it gets enabled later.
VIS_MIN_SCORE: float = 0.32

# No fusion threshold: set to 0.0 (=disabled).
FUSION_MIN_VSCORE: float = 0.0

# Weight of the visual branch in the final probability
VISUAL_SUPPORT_WEIGHT: float = 0.22

FUSE_STRATEGY: str = "gate"
SCORE_BOOST_CAP: float = 1.10
BASE_SCORE_THR: float = 0.55
CLASS_SCORE_THR: dict[str, float] = {}
CLASS_SCORE_THR_BY_ID: dict[int, float] = {}

# Kept for compatibility with the capped-union variant; no effect here.
MAX_ENLARGE_FACTOR: float = 1.90
UNION_MAX_FACTOR: float = 1.90

# ============================================================
# TEMPORAL STABILITY AND OVERLAY
# ============================================================
STABILITY_MIN_HITS: int = 2
STABILITY_IOU: float = 0.50
STABILITY_WINDOW: int = 6

EXCLUSION_MODE: str = "mask"
