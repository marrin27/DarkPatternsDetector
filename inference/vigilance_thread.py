# vigilance_thread.py
# -*- coding: utf-8 -*-
"""LIVE: OCR→BLOCKS (text leads) + VISUAL (support and context) + CLASSIFICATION
Improvements WITHOUT retraining:
- Gating + switches for the visual component (controllable decoupling).
- Dual crop per ROI (OCR vs VISUAL) and fusion based on visual support.
- Per-class thresholds + base threshold (post-hoc) to cut false positives.
- Temporal smoothing across frames (stability) to reduce flicker/noise.
- MSER/EDGE switches to isolate what each refinement adds or harms.

IMPORTANT: All overlay "exclusion zone" logic has been removed.
If the GUI covers content, it is accepted as is, without masking or discarding.
"""

from __future__ import annotations
from dataclasses import dataclass
from typing import Callable, List, Tuple, Optional, Dict
import threading, time, re, unicodedata

import numpy as np
import cv2
import torch
import mss
from PIL import Image, ImageOps
from PyQt6.QtCore import QThread, pyqtSignal, pyqtSlot
import pytesseract

# ---------------------------------------------------------------------
# Optional dependencies (config/perf)
# ---------------------------------------------------------------------
try:
    from config.ocr_setup import configure_tesseract, build_tessdata_config
except Exception:
    def configure_tesseract(strict: bool = False): ...
    def build_tessdata_config() -> str: return ""

try:
    from utils.perf import perf_enabled, ResourceMonitor, PerfLogger
except Exception:
    def perf_enabled(): return False
    class ResourceMonitor:
        def __init__(self, device: str): ...
        def start(self): ...
        def stop(self): ...
        def summary(self): return {}
    class PerfLogger:
        @staticmethod
        def log_event(*args, **kwargs): ...

from config import constants as C

# =====================================================================
# ALIASES AND CONSTANTS
# =====================================================================
BBox                      = Tuple[int, int, int, int]
DEVICE                    = C.DEVICE
LABELS                    = C.LABELS
ALLOW_NO_TEXT             = C.ALLOW_NO_TEXT

# OCR
TESSERACT_TIMEOUT_PER_ROI = C.TESSERACT_TIMEOUT_PER_ROI
TESSERACT_LANGS           = C.TESSERACT_LANGS
TESSERACT_OEM             = C.TESSERACT_OEM
TESSERACT_PSM             = C.TESSERACT_PSM
OCR_DPI                   = C.OCR_DPI
OCR_MIN_WORD_CONF         = C.OCR_MIN_WORD_CONF

OCR_MIN_ALNUM_CHARS       = C.OCR_MIN_ALNUM_CHARS
OCR_MIN_VALID_RATIO       = C.OCR_MIN_VALID_RATIO
OCR_MAX_SYMBOL_RATIO      = C.OCR_MAX_SYMBOL_RATIO
OCR_MIN_LENGTH            = C.OCR_MIN_LENGTH
OCR_MAX_CHARS             = C.MAX_TEXT_CHARS_PER_ROI
OCR_UPSCALE_MIN_DIM       = C.OCR_UPSCALE_MIN_DIM
OCR_FULLFRAME_PSM         = C.OCR_FULLFRAME_PSM
OCR_FULLFRAME_MIN_DIM     = C.OCR_FULLFRAME_MIN_DIM
LINE_MAX_VCENTER_DELTA    = C.LINE_MAX_VCENTER_DELTA
LINE_MAX_HGAP_FACTOR      = C.LINE_MAX_HGAP_FACTOR
PARA_MAX_VGAP_FACTOR      = C.PARA_MAX_VGAP_FACTOR
PARA_MIN_LINES            = C.PARA_MIN_LINES
DEBUG_OCR_PRINTS          = C.DEBUG_OCR_PRINTS
SIMPLE_LEXICON_CHECK      = C.SIMPLE_LEXICON_CHECK
OCR_REPEATED_PATTERN      = C.OCR_REPEATED_PATTERN

# Numeric relaxation
OCR_RELAX_NUMERIC         = C.OCR_RELAX_NUMERIC
OCR_NUMERIC_MIN_LEN       = C.OCR_NUMERIC_MIN_LEN

# Visual (original)
NMS_IOU                   = C.NMS_IOU
DETECTOR_DUP_IOU          = C.DETECTOR_DUP_IOU
IMAGE_CROP_SIZE           = C.IMAGE_CROP_SIZE
VIS_SEARCH_PAD_FACTOR     = C.VIS_SEARCH_PAD_FACTOR
EDGE_STRIP_PX             = C.EDGE_STRIP_PX
EDGE_PCTL_LOW             = C.EDGE_PCTL_LOW
EDGE_PCTL_HIGH            = C.EDGE_PCTL_HIGH
EDGE_MIN_RUN              = C.EDGE_MIN_RUN
MSER_MIN_AREA             = C.MSER_MIN_AREA
MSER_MAX_AREA             = C.MSER_MAX_AREA
MSER_DELTA                = C.MSER_DELTA
MSER_MAX_VARIATION        = C.MSER_MAX_VARIATION
VIS_RECT_MIN_TEXT_COVER   = C.VIS_RECT_MIN_TEXT_COVER
VIS_RECT_MAX_INNER_STD    = C.VIS_RECT_MAX_INNER_STD
VIS_CONSENSUS_IOU         = C.VIS_CONSENSUS_IOU
CONTAINER_MAX_AREA_X_TEXT = C.CONTAINER_MAX_AREA_X_TEXT
CONTAINER_MAX_AREA_FRAC   = C.CONTAINER_MAX_AREA_FRAC
CONTAINER_MAX_ASPECT_RATIO= C.CONTAINER_MAX_ASPECT_RATIO

# Objective border validation
VIS_BORDER_GRAD_PCTL      = C.VIS_BORDER_GRAD_PCTL
VIS_BORDER_GRAD_MIN       = C.VIS_BORDER_GRAD_MIN

# Fusion
VISUAL_ENABLED            = C.VISUAL_ENABLED
VIS_USE_EDGE              = C.VIS_USE_EDGE
VIS_USE_MSER              = C.VIS_USE_MSER
VISUAL_SUPPORT_WEIGHT     = C.VISUAL_SUPPORT_WEIGHT  # max weight when boosting
VIS_SUPPORT_MIN           = C.VIS_SUPPORT_MIN        # below this, ignore visual
VIS_SUPPORT_STRONG        = C.VIS_SUPPORT_STRONG     # strong -> 50/50 mix
FUSE_STRATEGY             = C.FUSE_STRATEGY          # "gate"|"boost"
SCORE_BOOST_CAP           = C.SCORE_BOOST_CAP        # multiplicative cap

# Post-processing
BASE_SCORE_THR            = C.BASE_SCORE_THR
CLASS_SCORE_THR           = C.CLASS_SCORE_THR        # by name
CLASS_SCORE_THR_BY_ID     = C.CLASS_SCORE_THR_BY_ID  # by id

# Temporal stability
STABILITY_MIN_HITS        = C.STABILITY_MIN_HITS     # consecutive frames
STABILITY_IOU             = C.STABILITY_IOU
STABILITY_WINDOW          = C.STABILITY_WINDOW

# Exclusion zones (overlay)
EXCLUSION_MODE            = C.EXCLUSION_MODE

MAX_ROIS_PER_FRAME        = C.MAX_DETECTIONS
# =====================================================================
# BOX UTILITIES / NMS
# =====================================================================
def _area(b: BBox) -> int:
    x1,y1,x2,y2=b; return max(0,x2-x1)*max(0,y2-y1)

def iou(a: BBox, b: BBox) -> float:
    ax1, ay1, ax2, ay2 = a
    bx1, by1, bx2, by2 = b
    ix1, iy1 = max(ax1,bx1), max(ay1,by1)
    ix2, iy2 = min(ax2,bx2), min(ay2,by2)
    iw, ih  = max(0, ix2-ix1), max(0, iy2-iy1)
    inter   = iw*ih
    if inter <= 0: return 0.0
    union = _area(a) + _area(b) - inter
    return inter / float(max(1, union))

def nms(boxes: List[BBox], scores: List[float], iou_thr: float=0.5) -> List[int]:
    if not boxes: return []
    idxs = list(range(len(boxes)))
    idxs.sort(key=lambda i: float(scores[i]), reverse=True)
    keep=[]
    while idxs:
        i = idxs.pop(0)
        keep.append(i)
        rem=[]
        for j in idxs:
            if iou(boxes[i], boxes[j]) < iou_thr:
                rem.append(j)
        idxs = rem
    return keep

def _clip_box(b: BBox, W:int, H:int) -> BBox:
    x1,y1,x2,y2=b
    return (max(0,min(x1,W-1)), max(0,min(y1,H-1)),
            max(0,min(x2,W-1)), max(0,min(y2,H-1)))

def _expand_box(b: BBox, pad:int, W:int, H:int) -> BBox:
    x1,y1,x2,y2=b
    return _clip_box((x1-pad, y1-pad, x2+pad, y2+pad), W, H)

def _box_union(a: BBox, b: BBox) -> BBox:
    ax1,ay1,ax2,ay2=a; bx1,by1,bx2,by2=b
    return (min(ax1,bx1), min(ay1,by1), max(ax2,bx2), max(ay2,by2))

def _percentile(a: np.ndarray, p: float) -> float:
    return float(np.percentile(a.reshape(-1), p))

# =====================================================================
# OCR (Tesseract) — word extraction and block grouping
# =====================================================================
def _tess_cfg(psm: int) -> str:
    return f"-l {TESSERACT_LANGS} --oem {int(TESSERACT_OEM)} --psm {int(psm)} --dpi {int(OCR_DPI)} {build_tessdata_config()}"

def _prep_full(rgb: np.ndarray) -> tuple[np.ndarray, float]:
    h,w = rgb.shape[:2]; short=min(h,w)
    min_dim = int(OCR_FULLFRAME_MIN_DIM)
    if short >= min_dim: return rgb, 1.0
    s = float(min_dim)/float(max(1,short))
    up = cv2.resize(rgb, (int(round(w*s)), int(round(h*s))), interpolation=cv2.INTER_CUBIC)
    return up, s

def ocr_full_words(rgb: np.ndarray) -> dict:
    up, s = _prep_full(rgb)
    gray = cv2.cvtColor(up, cv2.COLOR_RGB2GRAY)
    data = pytesseract.image_to_data(
        gray, config=_tess_cfg(OCR_FULLFRAME_PSM),
        output_type=pytesseract.Output.DICT
    )
    data["_scale"] = s
    return data

@dataclass
class OCRWord:
    text: str
    bbox: BBox
    conf: float

def _extract_words(d: dict) -> List[OCRWord]:
    s = float(d.get("_scale",1.0) or 1.0)
    out: List[OCRWord] = []
    n = len(d.get("text", []))
    for i in range(n):
        txt = (d["text"][i] or "").strip()
        if not txt: continue
        try: conf_raw = float(d["conf"][i])
        except: conf_raw = -1.0
        if conf_raw < 0: continue
        conf = min(max(conf_raw/100.0, 0.0), 1.0)
        if conf < OCR_MIN_WORD_CONF: continue
        x,y,w,h = d["left"][i], d["top"][i], d["width"][i], d["height"][i]
        if w<=1 or h<=1: continue
        if s != 1.0:
            x=int(round(x/s)); y=int(round(y/s)); w=int(round(w/s)); h=int(round(h/s))
        out.append(OCRWord(txt, (x,y,x+w,y+h), conf))
    return out

def _bbox_union(boxes: List[BBox]) -> BBox:
    xs1, ys1, xs2, ys2 = zip(*boxes)
    return (min(xs1), min(ys1), max(xs2), max(ys2))

def _group_words_to_lines(words: List[OCRWord]) -> List[List[OCRWord]]:
    if not words: return []
    words = sorted(words, key=lambda w: (w.bbox[1], w.bbox[0]))
    hs = [w.bbox[3]-w.bbox[1] for w in words]
    h_med = max(1.0, float(np.median(hs)))
    def vcenter(b): return 0.5*(b[1]+b[3])
    max_vdelta = float(LINE_MAX_VCENTER_DELTA) * h_med
    max_hgap   = float(LINE_MAX_HGAP_FACTOR)   * h_med
    lines=[]; cur=[words[0]]
    for w in words[1:]:
        prev=cur[-1]
        same = (abs(vcenter(prev.bbox)-vcenter(w.bbox)) <= max_vdelta) and ((w.bbox[0]-prev.bbox[2]) <= max_hgap)
        if same: cur.append(w)
        else:    lines.append(cur); cur=[w]
    if cur: lines.append(cur)
    return lines

def _group_lines_to_blocks(lines: List[List[OCRWord]]) -> List[Tuple[BBox, str, List[OCRWord]]]:
    if not lines: return []
    line_boxes=[]; line_texts=[]
    for line in lines:
        bxs=[w.bbox for w in line]
        bb=_bbox_union(bxs)
        txt=" ".join(w.text for w in sorted(line, key=lambda w: w.bbox[0]))
        line_boxes.append(bb); line_texts.append(txt)
    hs=[b[3]-b[1] for b in line_boxes]
    h_med=max(1.0, float(np.median(hs)))
    max_vgap=float(PARA_MAX_VGAP_FACTOR)*h_med
    def horiz_overlap(b1,b2):
        x1=max(b1[0],b2[0]); x2=min(b1[2],b2[2]); return max(0, x2-x1)
    blocks=[]; cur_idxs=[0]
    for i in range(1,len(line_boxes)):
        prev=line_boxes[cur_idxs[-1]]; this=line_boxes[i]
        vg=this[1]-prev[3]
        if vg<=max_vgap and horiz_overlap(prev,this)>0: cur_idxs.append(i)
        else:
            bxs=[line_boxes[k] for k in cur_idxs]; bb=_bbox_union(bxs)
            txt=" ".join(line_texts[k] for k in cur_idxs)
            blocks.append((bb, txt, sum([lines[k] for k in cur_idxs], [])))
            cur_idxs=[i]
    if cur_idxs:
        bxs=[line_boxes[k] for k in cur_idxs]; bb=_bbox_union(bxs)
        txt=" ".join(line_texts[k] for k in cur_idxs)
        blocks.append((bb, txt, sum([lines[k] for k in cur_idxs], [])))
    min_lines = int(PARA_MIN_LINES)
    if min_lines>1:
        blocks=[b for b in blocks if len(set([id(l) for l in _group_words_to_lines(b[2])]))>=min_lines]
    return blocks

# =====================================================================
# OCR TEXT CLEANUP / VALIDATION (with numeric relaxation)
# =====================================================================
_re_alnum  = re.compile(r"[A-Za-z0-9]")
_re_digit  = re.compile(r"\d")
_re_symbol = re.compile(r"[^A-Za-z0-9\s]")
_re_repeat = re.compile(OCR_REPEATED_PATTERN)
_re_spaces = re.compile(r"\s+")

def _norm(text: str) -> str:
    t = unicodedata.normalize("NFC", text or "")
    t = t.replace("\x0c","")
    t = _re_spaces.sub(" ", t).strip()
    return t[:OCR_MAX_CHARS]

def clean_text(text: str) -> tuple[str, bool, dict]:
    t = _norm(text)
    L = len(t)
    if L == 0: return t, False, {"reason": "empty"}

    alnum  = len(_re_alnum.findall(t))
    digits = len(_re_digit.findall(t))
    sym    = len(_re_symbol.findall(t))
    vratio = (alnum/L) if L else 0.0
    sratio = (sym/L)   if L else 1.0

    if _re_repeat.match(t):                 return t, False, {"reason": "repeated_char"}

    # ---- Relaxed rules when there are digits (lets short prices/discounts through) ----
    if OCR_RELAX_NUMERIC and digits >= 1:
        if L < max(1, OCR_NUMERIC_MIN_LEN):    return t, False, {"reason":"too_short_numeric"}
        if sratio > OCR_MAX_SYMBOL_RATIO:      return t, False, {"reason":"high_symbol_ratio_numeric"}
        return t, True, {}

    # ---- Standard rules ----
    if L < OCR_MIN_LENGTH:                 return t, False, {"reason":"too_short"}
    if alnum < OCR_MIN_ALNUM_CHARS:        return t, False, {"reason":"few_alnum"}
    if vratio < OCR_MIN_VALID_RATIO:       return t, False, {"reason":"low_valid_ratio"}
    if sratio > OCR_MAX_SYMBOL_RATIO:      return t, False, {"reason":"high_symbol_ratio"}
    return t, True, {}

# =====================================================================
# VISUAL: objective border validation + edge-snap + MSER + consensus
# =====================================================================
def _border_ok(rgb: np.ndarray, box: BBox) -> tuple[bool, float]:
    """Gradient magnitude percentile (Sobel) on the border band."""
    x1,y1,x2,y2 = box
    H,W = rgb.shape[:2]
    x1,y1,x2,y2 = _clip_box(box, W, H)
    if x2<=x1 or y2<=y1: return False, 0.0

    strip = int(max(1, EDGE_STRIP_PX))
    roi = rgb[y1:y2, x1:x2, :]
    if roi.size == 0: return False, 0.0

    gray = cv2.cvtColor(roi, cv2.COLOR_RGB2GRAY)
    gx = cv2.Sobel(gray, cv2.CV_32F, 1, 0, ksize=3)
    gy = cv2.Sobel(gray, cv2.CV_32F, 0, 1, ksize=3)
    mag = cv2.magnitude(gx, gy)

    top    = mag[0:strip, :]
    bottom = mag[-strip:, :]
    left   = mag[:, 0:strip]
    right  = mag[:, -strip:]

    border_vals = np.concatenate([top.reshape(-1), bottom.reshape(-1), left.reshape(-1), right.reshape(-1)], axis=0)
    if border_vals.size == 0: return False, 0.0

    pctl = float(np.percentile(border_vals, float(VIS_BORDER_GRAD_PCTL)))
    ok = pctl >= float(VIS_BORDER_GRAD_MIN)
    return ok, pctl

def _edge_snap(rgb: np.ndarray, text_bb: BBox) -> Optional[BBox]:
    H,W = rgb.shape[:2]
    tx1,ty1,tx2,ty2 = text_bb
    th  = max(1, ty2-ty1)
    pad = int(round(float(VIS_SEARCH_PAD_FACTOR) * th))
    sx1,sy1,sx2,sy2 = _expand_box(text_bb, pad, W, H)
    roi = rgb[sy1:sy2, sx1:sx2, :]
    if roi.size == 0: return None

    gray = cv2.cvtColor(roi, cv2.COLOR_RGB2GRAY)
    gx = cv2.Sobel(gray, cv2.CV_32F, 1, 0, ksize=3)
    gy = cv2.Sobel(gray, cv2.CV_32F, 0, 1, ksize=3)
    mag = cv2.magnitude(gx, gy)

    low  = _percentile(mag, float(EDGE_PCTL_LOW))
    high = _percentile(mag, float(EDGE_PCTL_HIGH))
    strong = (mag >= high).astype(np.uint8)
    weak   = ((mag >= low) & (mag < high)).astype(np.uint8)

    edge = strong.copy()
    edge = cv2.dilate(edge, np.ones((3,3), np.uint8), iterations=1)
    edge[edge==0] = weak[edge==0]

    x1, y1 = tx1 - sx1, ty1 - sy1
    x2, y2 = tx2 - sx2, ty2 - sy2
    x1 = max(0, min(x1, edge.shape[1]-1)); x2 = max(0, min(x2, edge.shape[1]-1))
    y1 = max(0, min(y1, edge.shape[0]-1)); y2 = max(0, min(y2, edge.shape[0]-1))

    def walk_left(x):
        run = 0; best = 0
        for xi in range(x, -1, -1):
            col = edge[y1:y2, xi:xi+1]
            val = int(np.count_nonzero(col) > 0)
            run = run + 1 if val else 0
            if run >= EDGE_MIN_RUN: best = xi; break
        return best
    def walk_right(x):
        run = 0; best = edge.shape[1]-1
        for xi in range(x, edge.shape[1]):
            col = edge[y1:y2, xi:xi+1]
            val = int(np.count_nonzero(col) > 0)
            run = run + 1 if val else 0
            if run >= EDGE_MIN_RUN: best = xi; break
        return best
    def walk_up(y):
        run = 0; best = 0
        for yi in range(y, -1, -1):
            row = edge[yi:yi+1, x1:x2]
            val = int(np.count_nonzero(row) > 0)
            run = run + 1 if val else 0
            if run >= EDGE_MIN_RUN: best = yi; break
        return best
    def walk_down(y):
        run = 0; best = edge.shape[0]-1
        for yi in range(y, edge.shape[0]):
            row = edge[yi:yi+1, x1:x2]
            val = int(np.count_nonzero(row) > 0)
            run = run + 1 if val else 0
            if run >= EDGE_MIN_RUN: best = yi; break
        return best

    ex1 = walk_left(x1);  ex2 = walk_right(x2)
    ey1 = walk_up(y1);    ey2 = walk_down(y2)
    X1, Y1, X2, Y2 = ex1+sx1, ey1+sy1, ex2+sx1, ey2+sy1
    if X2<=X1 or Y2<=Y1: return None
    cand = (X1,Y1,X2,Y2)

    ok, _ = _border_ok(rgb, cand)
    return cand if ok else None

def _create_mser():
    """MSER compatible with OpenCV versions that do not accept kwargs."""
    try:
        m = cv2.MSER_create(int(MSER_DELTA), int(MSER_MIN_AREA), int(MSER_MAX_AREA))
    except TypeError:
        m = cv2.MSER_create()
        if hasattr(m, "setDelta"):        m.setDelta(int(MSER_DELTA))
        if hasattr(m, "setMinArea"):      m.setMinArea(int(MSER_MIN_AREA))
        if hasattr(m, "setMaxArea"):      m.setMaxArea(int(MSER_MAX_AREA))
        if hasattr(m, "setMaxVariation"): m.setMaxVariation(float(MSER_MAX_VARIATION))
    else:
        if hasattr(m, "setMaxVariation"): m.setMaxVariation(float(MSER_MAX_VARIATION))
    return m

def _mser_box(rgb: np.ndarray, text_bb: BBox) -> Optional[BBox]:
    H,W = rgb.shape[:2]
    tx1,ty1,tx2,ty2 = text_bb
    th  = max(1, ty2-ty1)
    pad = int(round(float(VIS_SEARCH_PAD_FACTOR) * th))
    sx1,sy1,sx2,sy2 = _expand_box(text_bb, pad, W, H)
    roi = rgb[sy1:sy2, sx1:sx2, :]
    if roi.size == 0: return None

    hsv = cv2.cvtColor(roi, cv2.COLOR_RGB2HSV)
    V = hsv[...,2]

    mser = _create_mser()
    try:
        regions, _ = mser.detectRegions(V)
    except Exception:
        regions, _ = mser.detectRegions(cv2.cvtColor(roi, cv2.COLOR_RGB2GRAY))
    if not regions: return None

    textA = max(1, (tx2-tx1)*(ty2-ty1))
    best=None; best_score=-1e9
    for pts in regions:
        x,y,w,h = cv2.boundingRect(pts)
        X1,Y1,X2,Y2 = x+sx1, y+sy1, x+sx1+w, y+sy1+h
        bw,bh = max(1,X2-X1), max(1,Y2-Y1)
        bA = bw*bh
        ix1,iy1 = max(X1,tx1), max(Y1,ty1)
        ix2,iy2 = min(X2,tx2), min(Y2,ty2)
        cover = (max(0,ix2-ix1)*max(0,iy2-iy1))/float(textA)
        if cover < float(VIS_RECT_MIN_TEXT_COVER):   continue
        patch = rgb[Y1:Y2, X1:X2, :]
        if patch.size == 0: continue
        v_std = float(np.std(cv2.cvtColor(patch, cv2.COLOR_RGB2HSV)[...,2]))
        if v_std > float(VIS_RECT_MAX_INNER_STD):    continue
        tight = textA/float(bA)
        homo  = max(0.0, 1.0 - v_std/(VIS_RECT_MAX_INNER_STD+1e-6))
        score = 1.2*tight + 0.8*homo
        if score > best_score:
            best_score = score; best = (X1,Y1,X2,Y2)

    if best is None: return None
    ok, _ = _border_ok(rgb, best)
    return best if ok else None

def _container_ok(frame_wh: Tuple[int,int], container: BBox, text_bb: BBox) -> bool:
    W,H = frame_wh
    x1,y1,x2,y2 = _clip_box(container, W, H)
    bw,bh = max(1,x2-x1), max(1,y2-y1)
    bA = bw*bh
    fA = W*H
    tA = max(1,(text_bb[2]-text_bb[0])*(text_bb[3]-text_bb[1]))
    if (bA/float(tA)) > float(CONTAINER_MAX_AREA_X_TEXT): return False
    if (bA/float(fA)) > float(CONTAINER_MAX_AREA_FRAC):   return False
    ar = max(bw/bh, bh/bw)
    if ar > float(CONTAINER_MAX_ASPECT_RATIO):            return False
    return True

def _visual_score(rgb: np.ndarray, container: BBox, text_bb: BBox) -> float:
    ok, border_pctl = _border_ok(rgb, container)
    if not ok: return 0.0
    border_norm = min(1.0, max(0.0, (border_pctl - VIS_BORDER_GRAD_MIN) / (VIS_BORDER_GRAD_MIN + 20.0)))
    tA = max(1,(text_bb[2]-text_bb[0])*(text_bb[3]-text_bb[1]))
    bA = max(1,(container[2]-container[0])*(container[3]-container[1]))
    tight = float(tA)/float(bA)  # higher is better
    x1,y1,x2,y2 = container
    patch = rgb[y1:y2, x1:x2, :]
    hsv = cv2.cvtColor(patch, cv2.COLOR_RGB2HSV)
    v_std = float(np.std(hsv[...,2]))
    homo = max(0.0, 1.0 - v_std/(VIS_RECT_MAX_INNER_STD+1e-6))
    score = 0.50*border_norm + 0.30*tight + 0.20*homo
    return float(max(0.0, min(1.0, score)))

@dataclass
class VisualContext:
    box: BBox
    source: str   # "edge" | "mser" | "consensus" | "fallback"
    score: float  # 0..1

class VisualContextRefiner:
    """Refine the OCR bbox by looking for a coherent visual container."""
    def __init__(self, frame_rgb: np.ndarray):
        self.frame = frame_rgb
        self.H, self.W = frame_rgb.shape[:2]

    def refine(self, ocr_box: BBox) -> VisualContext:
        if not VISUAL_ENABLED:
            return VisualContext(_clip_box(ocr_box, self.W, self.H), "fallback", 0.0)

        cands: List[tuple[BBox, str]] = []
        edge_box = _edge_snap(self.frame, ocr_box) if VIS_USE_EDGE else None
        mser_box = _mser_box(self.frame, ocr_box)  if VIS_USE_MSER else None

        if edge_box is not None and _container_ok((self.W,self.H), edge_box, ocr_box):
            cands.append((edge_box, "edge"))
        if mser_box is not None and _container_ok((self.W,self.H), mser_box, ocr_box):
            cands.append((mser_box, "mser"))

        if len(cands) == 2:
            b1, s1 = cands[0]; b2, s2 = cands[1]
            if iou(b1, b2) >= float(VIS_CONSENSUS_IOU):
                ix1,iy1 = max(b1[0],b2[0]), max(b1[1],b2[1])
                ix2,iy2 = min(b1[2],b2[2]), min(b1[3],b2[3])
                if ix2>ix1 and iy2>iy1:
                    consensus = (ix1,iy1,ix2,iy2)
                else:
                    tA = max(1,(ocr_box[2]-ocr_box[0])*(ocr_box[3]-ocr_box[1]))
                    def tight(b): return tA/float(max(1,(b[2]-b[0])*(b[3]-b[1])))
                    consensus = b1 if tight(b1) >= tight(b2) else b2
                if _container_ok((self.W,self.H), consensus, ocr_box):
                    sc = _visual_score(self.frame, consensus, ocr_box)
                    return VisualContext(consensus, "consensus", sc)

        if cands:
            scored = [(b, s, _visual_score(self.frame, b, ocr_box)) for (b,s) in cands]
            scored.sort(key=lambda t: t[2], reverse=True)
            b, s, sc = scored[0]
            return VisualContext(b, s, sc)

        return VisualContext(_clip_box(ocr_box, self.W, self.H), "fallback", 0.0)

# =====================================================================
# MULTIMODAL FUSION (dual crop + gating by vscore)
# =====================================================================
def _combine_probs(p_vis: torch.Tensor, p_ocr: torch.Tensor, vscore: float) -> torch.Tensor:
    """Low visual support → keep OCR only.
    Medium → 30/70 mix (vis/ocr).
    High → 50/50 mix.
    """
    if vscore < float(VIS_SUPPORT_MIN):
        wv = 0.0; wo = 1.0
    elif vscore < float(VIS_SUPPORT_STRONG):
        wv = 0.30; wo = 0.70
    else:
        wv = 0.50; wo = 0.50
    return wv*p_vis + wo*p_ocr

def fuse_multimodal_score_boost(mm_prob: float, visual_score: float) -> float:
    """Apply multiplicative boost when VISUAL support is enabled."""
    boost = 1.0 + float(VISUAL_SUPPORT_WEIGHT) * float(visual_score)
    boost = min(boost, float(SCORE_BOOST_CAP))
    return float(max(0.0, min(1.0, mm_prob * boost)))

def _crop(rgb: np.ndarray, box: BBox) -> np.ndarray:
    x1, y1, x2, y2 = box
    H, W = rgb.shape[:2]
    x1 = max(0, min(x1, W - 1))
    x2 = max(0, min(x2, W - 1))
    y1 = max(0, min(y1, H - 1))
    y2 = max(0, min(y2, H - 1))
    if x2 <= x1 or y2 <= y1:
        return np.zeros((0, 0, 3), dtype=np.uint8)
    return rgb[y1:y2, x1:x2, :]

_IMAGENET_MEAN = torch.tensor([0.485, 0.456, 0.406]).view(3, 1, 1)
_IMAGENET_STD  = torch.tensor([0.229, 0.224, 0.225]).view(3, 1, 1)

def _to_tensor(rgb: np.ndarray) -> torch.Tensor:
    """Preprocess a crop the same way as validation in training/region_dataset.py."""
    if rgb.size == 0:
        return torch.zeros(3, IMAGE_CROP_SIZE, IMAGE_CROP_SIZE)
    img = ImageOps.autocontrast(Image.fromarray(np.ascontiguousarray(rgb)))
    img = img.resize((IMAGE_CROP_SIZE, IMAGE_CROP_SIZE), Image.Resampling.BILINEAR)
    x = torch.from_numpy(np.array(img)).permute(2, 0, 1).float() / 255.0
    return (x - _IMAGENET_MEAN) / _IMAGENET_STD

def _text_inside(words: List[OCRWord], box: BBox) -> str:
    """OCR text of the words whose centre falls inside the box."""
    x1, y1, x2, y2 = box
    inside = [w for w in words
              if x1 <= (w.bbox[0] + w.bbox[2]) / 2 <= x2
              and y1 <= (w.bbox[1] + w.bbox[3]) / 2 <= y2]
    lines = _group_words_to_lines(inside)
    return " ".join(w.text for line in lines for w in sorted(line, key=lambda w: w.bbox[0]))

def generate_proposals(
    rgb: np.ndarray,
    exclusion_boxes: Optional[List[BBox]] = None,
    detector: Optional[Callable[[np.ndarray], List[BBox]]] = None,
) -> List[Tuple[BBox, BBox, str, float]]:
    """Candidate regions as (container box, text box, text, visual score).

    OCR text blocks come first. If a trained region detector is given, its boxes
    that do not overlap an OCR block are added, even if they contain no text.
    """
    data = ocr_full_words(rgb)
    words = _extract_words(data)
    lines = _group_words_to_lines(words)
    blocks = _group_lines_to_blocks(lines)
    W, H = rgb.shape[1], rgb.shape[0]
    results: List[Tuple[BBox, BBox, str, float]] = []

    def intersects_exclusion(box: BBox) -> bool:
        if not exclusion_boxes or EXCLUSION_MODE != "drop":
            return False
        for ex in exclusion_boxes:
            if iou(box, ex) > 0.0:
                return True
        return False

    for bb, txt, _ in blocks:
        if intersects_exclusion(bb):
            continue
        clean_txt, ok, _ = clean_text(txt)
        if not (ALLOW_NO_TEXT or ok):
            continue
        refiner = VisualContextRefiner(rgb)
        refined = refiner.refine(bb)
        final_box = refined.box
        vscore = float(refined.score)
        if not _container_ok((W, H), final_box, bb):
            final_box = _clip_box(bb, W, H)
            vscore = 0.0
        results.append((final_box, _clip_box(bb, W, H), clean_txt, vscore))
    if detector is not None:
        for det_box in detector(rgb):
            box = _clip_box(det_box, W, H)
            if _area(box) == 0 or intersects_exclusion(box):
                continue
            if any(iou(box, r[0]) >= DETECTOR_DUP_IOU for r in results):
                continue
            clean_txt, ok, _ = clean_text(_text_inside(words, box))
            results.append((box, box, clean_txt if ok else "", 0.0))
    if DEBUG_OCR_PRINTS:
        print(f"[live] words:{len(words)} lines:{len(lines)} blocks:{len(blocks)} -> props:{len(results)}")
    return results

def classify_proposals(
    model,
    rgb: np.ndarray,
    proposals: List[Tuple[BBox, BBox, str, float]],
    device: torch.device,
    use_amp: bool,
) -> Tuple[List[int], List[float], bool]:
    if not proposals:
        return [], [], False
    crops_vis = [_to_tensor(_crop(rgb, box)) for (box, _, _, _) in proposals]
    crops_ocr = [_to_tensor(_crop(rgb, ocr_box)) for (_, ocr_box, _, _) in proposals]
    texts = [text for (_, _, text, _) in proposals]
    vis_scores = [float(score) for (_, _, _, score) in proposals]
    X_vis = torch.stack(crops_vis, 0) if crops_vis else torch.empty(0)
    X_ocr = torch.stack(crops_ocr, 0) if crops_ocr else torch.empty(0)
    X_all = torch.cat([X_vis, X_ocr], dim=0).to(device if (device.type == "cuda" and use_amp) else torch.device("cpu"))
    texts_all = texts + texts
    dev = X_all.device
    fallback = False
    with torch.inference_mode():
        try:
            with torch.autocast("cuda", enabled=(dev.type == "cuda" and use_amp)):
                logits_all = model.mm_infer(X_all, texts_all, device=dev)
        except Exception:
            dev = torch.device("cpu")
            X_all = X_all.to(dev)
            logits_all = model.mm_infer(X_all, texts_all, device=dev)
            fallback = True
    probs_all = torch.softmax(logits_all, dim=-1)
    n = len(proposals)
    probs_vis = probs_all[:n, :]
    probs_ocr = probs_all[n:, :]
    cls_ids: List[int] = []
    probs: List[float] = []
    for idx in range(n):
        combined = _combine_probs(probs_vis[idx], probs_ocr[idx], vis_scores[idx])
        cls_id = int(torch.argmax(combined).item())
        prob = float(torch.max(combined).item())
        if FUSE_STRATEGY == "boost":
            prob = fuse_multimodal_score_boost(prob, vis_scores[idx])
        cls_ids.append(cls_id)
        probs.append(prob)
    return cls_ids, probs, fallback

def apply_thresholds(
    proposals: List[Tuple[BBox, BBox, str, float]],
    cls_ids: List[int],
    probs: List[float],
) -> List[Tuple[BBox, str, float, str]]:
    output: List[Tuple[BBox, str, float, str]] = []
    for (final_box, _ocr_box, text, _), cls_id, prob in zip(proposals, cls_ids, probs):
        label = LABELS.get(int(cls_id), f"{cls_id}")
        if prob >= _thr_for_label(label, int(cls_id)):
            output.append((final_box, label, float(prob), text))
    return output
# =====================================================================
# TEMPORAL STABILITY
# =====================================================================
@dataclass
class _Track:
    box: BBox
    label: str
    prob: float
    hits: int
    ttl: int
    text: str

class StableFilter:
    def __init__(self):
        self._tracks: List[_Track] = []

    def update_and_filter(self, dets: List[Tuple[BBox, str, float, str]]) -> List[Tuple[BBox, str, float, str]]:
        """dets: [(box, label, prob, text)]
        Returns only stable (≥ hits) or very confident detections.
        """
        new_tracks: List[_Track] = []

        # Decay previous tracks
        for t in self._tracks:
            t.ttl -= 1

        # Match by IoU + same class
        for (b,l,p,txt) in dets:
            match_idx = -1
            best_iou = 0.0
            for j, t in enumerate(self._tracks):
                if t.label != l or t.ttl <= 0: continue
                iouv = iou(b, t.box)
                if iouv > best_iou and iouv >= float(STABILITY_IOU):
                    best_iou = iouv; match_idx = j
            if match_idx >= 0:
                t = self._tracks[match_idx]
                # smoothed update
                x1 = int(round(0.5*(t.box[0] + b[0])))
                y1 = int(round(0.5*(t.box[1] + b[1])))
                x2 = int(round(0.5*(t.box[2] + b[2])))
                y2 = int(round(0.5*(t.box[3] + b[3])))
                t.box = (x1,y1,x2,y2)
                t.prob = max(t.prob, p)
                t.hits = min(t.hits+1, 999)
                t.ttl  = int(STABILITY_WINDOW)
                # Keep the longest text seen for this track
                if txt and (not getattr(t, "text", "") or len(txt) > len(t.text)):
                    t.text = txt

                new_tracks.append(t)
            else:
                new_tracks.append(_Track(b, l, p, hits=1, ttl=int(STABILITY_WINDOW), text=(txt or "")))

        self._tracks = [t for t in new_tracks if t.ttl > 0]

        # Acceptance criterion: hits or high probability
        accepted=[]
        for t in self._tracks:
            thr = _thr_for_label(t.label)
            high = max(thr + 0.10, 0.80)  # a "very confident" detection passes in 1 frame
            if t.hits >= int(STABILITY_MIN_HITS) or t.prob >= high:
                accepted.append((t.box, t.label, t.prob, t.text))

        return accepted

# =====================================================================
# VIGILANCE THREAD (capture → OCR → visual → classifier → NMS)
# =====================================================================
def _thr_for_label(label: str, cls_id: Optional[int]=None) -> float:
    if cls_id is not None and int(cls_id) in CLASS_SCORE_THR_BY_ID:
        return float(CLASS_SCORE_THR_BY_ID[int(cls_id)])
    if label in CLASS_SCORE_THR:
        return float(CLASS_SCORE_THR[label])
    return float(BASE_SCORE_THR)

class VigilanceThread(QThread):
    result_ready = pyqtSignal(object)
    error        = pyqtSignal(str)

    def __init__(self, model, interval_ms: int = 350, parent=None):
        super().__init__(parent)
        self.setObjectName("LiveThread")
        self._model = model
        self._interval_ms = int(interval_ms)
        self._stop=False; self._run=False
        self._perf = perf_enabled()
        self._wake = threading.Event()
        self._sct: Optional[mss.mss] = None
        self._use_amp = torch.cuda.is_available() and (str(DEVICE).startswith("cuda"))
        self._exclusion_boxes: List[BBox] = []
        self._stable = StableFilter()
        try: configure_tesseract(strict=True)
        except Exception as e: self.error.emit(f"Error configuring Tesseract: {e}")

    # ---- control ----
    @pyqtSlot()
    def pause(self):  self._run=False; self._wake.clear()
    @pyqtSlot()
    def resume(self): self._run=True;  self._wake.set()
    @pyqtSlot(int)
    def update_interval(self, ms:int): self._interval_ms = max(80, min(2000, int(ms)))
    @pyqtSlot(object)
    def update_exclusion_zones(self, boxes: Optional[List[BBox]]):
        data = boxes or []
        self._exclusion_boxes = [tuple(map(int, b)) for b in data]

    @pyqtSlot()
    def request_stop(self): self._stop=True; self._run=False; self._wake.set()

    def _grab(self) -> tuple[Image.Image, np.ndarray]:
        if self._sct is None: self._sct = mss.mss()
        mons = getattr(self._sct, 'monitors', []) or []
        idx = 1 if (isinstance(mons, list) and len(mons)>1) else 0
        region = mons[idx] if mons else None
        if region is None: raise RuntimeError('MSS found no monitors')
        bgra = np.array(self._sct.grab(region), dtype=np.uint8)
        bgr  = bgra[:,:,:3]; rgb = bgr[:,:,::-1].copy()
        return Image.fromarray(rgb, "RGB"), rgb

    # ---- utilities ----
    # ---- multimodal classification (dual crop) ----
    # ---- OCR proposals + visual refinement (NO exclusions) ----
    # ---- per-class thresholding ----
    # ---- main loop ----
    def run(self):
        while not self._stop:
            if not self._run:
                time.sleep(0.02); continue
            mon = ResourceMonitor(device=str(DEVICE)) if self._perf else None
            if mon is not None: mon.start()
            t_all = time.perf_counter()
            try:
                pil, rgb = self._grab()
                t2 = time.perf_counter()
                props = generate_proposals(rgb, getattr(self, "_exclusion_boxes", None),
                                           detector=getattr(self._model, "region_detector", None))
                t_props = (time.perf_counter()-t2)*1000.0

                if not props:
                    elapsed = (time.perf_counter()-t_all)*1000.0
                    if self._perf:
                        data={"elapsed_ms":round(elapsed,3),
                              "steps_ms":{"props":round(t_props,3)},
                              "counts":{"rois_total":0,"final":0}}
                        if mon is not None: mon.stop(); data["resources"]=mon.summary()
                        PerfLogger.log_event("live_iteration", data, extra={"mode":"LIVE","empty":True})
                    self.result_ready.emit({"result":(pil, []), "elapsed":int(elapsed)})
                    time.sleep(self._interval_ms/1000.0); continue

                t3 = time.perf_counter()
                cls_ids, probs, fallback = classify_proposals(self._model, rgb, props, DEVICE, self._use_amp)
                if fallback:
                    self._use_amp = False
                t_cls = (time.perf_counter()-t3)*1000.0

                prelim = apply_thresholds(props, cls_ids, probs)
                if not prelim:
                    elapsed = (time.perf_counter()-t_all)*1000.0
                    if self._perf:
                        data={'elapsed_ms':round(elapsed,3),
                              'steps_ms':{'props':round(t_props,3),'classify':round(t_cls,3)},
                              'counts':{'rois_total':len(props),'final':0}}
                        if mon is not None: mon.stop(); data['resources']=mon.summary()
                        PerfLogger.log_event('live_iteration', data, extra={'mode':'LIVE','empty_thr':True})
                    self.result_ready.emit({'result':(pil, []), 'elapsed':int(elapsed)})
                    time.sleep(self._interval_ms/1000.0); continue

                # NMS over the boxes (weighted by the already fused probability)
                nms_boxes=[p[0] for p in prelim]; nms_scores=[p[2] for p in prelim]
                keep_idx = nms(nms_boxes, nms_scores, iou_thr=float(NMS_IOU))
                final=[prelim[i] for i in keep_idx]  # [(box,label,prob,text)]

                # Temporal stability (filter)
                final = self._stable.update_and_filter(final)

                elapsed = (time.perf_counter()-t_all)*1000.0
                if self._perf:
                    data={'elapsed_ms':round(elapsed,3),
                          'steps_ms':{'props':round(t_props,3),'classify':round(t_cls,3)},
                          'counts':{'rois_total':len(props),'final':len(final)}}
                    if mon is not None: mon.stop(); data['resources']=mon.summary()
                    PerfLogger.log_event('live_iteration', data, extra={'mode':'LIVE'})
                self.result_ready.emit({'result':(pil, final), 'elapsed':int(elapsed)})

            except Exception as e:
                self.error.emit(str(e))
            time.sleep(self._interval_ms/1000.0)
