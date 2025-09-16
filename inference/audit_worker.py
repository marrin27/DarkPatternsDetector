# audit_worker.py
# -*- coding: utf-8 -*-
"""
AuditQueueWorker — Modo Auditoría con pipeline alineado con LIVE:
- OCR full-frame → palabras → líneas/bloques (texto-primero)
- Refinado visual por bloque (edge-snap + MSER + consenso) → vscore (0..1)
- Doble recorte (visual vs OCR) → mm_infer → fusión por vscore (gating)
- Umbralado por clase (post-hoc) → NMS → salida (box,label,score,text)

Este archivo traslada el pipeline de vigilance_thread a auditoría de imágenes,
sin estabilidad temporal (no aplica en imágenes sueltas).
"""

from __future__ import annotations
import os, queue, threading, re, unicodedata
from dataclasses import dataclass
from typing import List, Tuple, Optional, Dict, Any

import cv2
import numpy as np
import torch
from PIL import Image
from PyQt6.QtCore import QObject, pyqtSignal, pyqtSlot
import pytesseract

# =========================
# Carga de constants
# =========================
from config import constants as C

# Dispositivos / etiquetas
DEVICE                    = C.DEVICE
LABELS                    = C.LABELS

# OCR
ALLOW_NO_TEXT             = getattr(C, "ALLOW_NO_TEXT", False)
TESSERACT_TIMEOUT_PER_ROI = C.TESSERACT_TIMEOUT_PER_ROI
TESSERACT_LANGS           = C.TESSERACT_LANGS
TESSERACT_OEM             = C.TESSERACT_OEM
TESSERACT_PSM             = C.TESSERACT_PSM
OCR_DPI                   = C.OCR_DPI
OCR_MAX_CHARS             = C.MAX_TEXT_CHARS_PER_ROI
OCR_MIN_ALNUM             = C.OCR_MIN_ALNUM_CHARS
OCR_MIN_VALID_RATIO       = C.OCR_MIN_VALID_RATIO
OCR_MAX_SYMBOL_RATIO      = C.OCR_MAX_SYMBOL_RATIO
OCR_MIN_LEN               = C.OCR_MIN_LENGTH
OCR_UPSCALE_MIN_DIM       = C.OCR_UPSCALE_MIN_DIM
OCR_FULLFRAME_PSM         = getattr(C, "OCR_FULLFRAME_PSM", 6)
OCR_FULLFRAME_MIN_DIM     = getattr(C, "OCR_FULLFRAME_MIN_DIM", 900)
SIMPLE_LEXICON_CHECK      = getattr(C, "SIMPLE_LEXICON_CHECK", False)

# Detección y límites
DOWNSCALE_FOR_DETECT      = C.DOWNSCALE_FOR_DETECT
NMS_IOU                   = C.NMS_IOU
IMAGE_CROP_SIZE           = C.IMAGE_CROP_SIZE
MAX_ROIS_PER_FRAME        = getattr(C, "MAX_DETECTIONS", 100)

# Texto-primero (agrupación)
TEXT_FUSE_IOU_WORD        = getattr(C, "TEXT_FUSE_IOU_WORD", 0.10)
TEXT_MIN_WORDS_PER_ROI    = getattr(C, "TEXT_MIN_WORDS_PER_ROI", 2)
TEXT_LINE_MAX_VGAP        = getattr(C, "TEXT_LINE_MAX_VGAP", 8)
TEXT_LINE_MAX_HGAP        = getattr(C, "TEXT_LINE_MAX_HGAP", 24)

# Visual/refinado y fusión (PORTADO DE LIVE)
VISUAL_ENABLED            = getattr(C, "VISUAL_ENABLED", True)
VIS_USE_EDGE              = getattr(C, "VIS_USE_EDGE", True)
VIS_USE_MSER              = getattr(C, "VIS_USE_MSER", True)
VIS_SEARCH_PAD_FACTOR     = getattr(C, "VIS_SEARCH_PAD_FACTOR", 2.5)
EDGE_STRIP_PX             = getattr(C, "EDGE_STRIP_PX", 3)
EDGE_PCTL_LOW             = getattr(C, "EDGE_PCTL_LOW", 70.0)
EDGE_PCTL_HIGH            = getattr(C, "EDGE_PCTL_HIGH", 87.0)
EDGE_MIN_RUN              = getattr(C, "EDGE_MIN_RUN", 3)
MSER_MIN_AREA             = getattr(C, "MSER_MIN_AREA", 60)
MSER_MAX_AREA             = getattr(C, "MSER_MAX_AREA", 200000)
MSER_DELTA                = getattr(C, "MSER_DELTA", 5)
MSER_MAX_VARIATION        = getattr(C, "MSER_MAX_VARIATION", 0.25)
VIS_RECT_MIN_TEXT_COVER   = getattr(C, "VIS_RECT_MIN_TEXT_COVER", 0.90)
VIS_RECT_MAX_INNER_STD    = getattr(C, "VIS_RECT_MAX_INNER_STD", 22.0)
VIS_CONSENSUS_IOU         = getattr(C, "VIS_CONSENSUS_IOU", 0.70)
CONTAINER_MAX_AREA_X_TEXT = getattr(C, "CONTAINER_MAX_AREA_X_TEXT", 24.0)
CONTAINER_MAX_AREA_FRAC   = getattr(C, "CONTAINER_MAX_AREA_FRAC", 0.28)
CONTAINER_MAX_ASPECT_RATIO= getattr(C, "CONTAINER_MAX_ASPECT_RATIO", 14.0)
VIS_BORDER_GRAD_PCTL      = getattr(C, "VIS_BORDER_GRAD_PCTL", 75.0)
VIS_BORDER_GRAD_MIN       = getattr(C, "VIS_BORDER_GRAD_MIN", 16.0)

# Fusión multimodal
VIS_SUPPORT_MIN           = getattr(C, "VIS_SUPPORT_MIN", 0.35)
VIS_SUPPORT_STRONG        = getattr(C, "VIS_SUPPORT_STRONG", 0.70)
VISUAL_SUPPORT_WEIGHT     = getattr(C, "VISUAL_SUPPORT_WEIGHT", 0.20)
FUSE_STRATEGY             = getattr(C, "FUSE_STRATEGY", "gate")  # "gate"|"boost"
SCORE_BOOST_CAP           = getattr(C, "SCORE_BOOST_CAP", 1.10)

# Umbrales por clase
BASE_SCORE_THR            = getattr(C, "BASE_SCORE_THR", 0.55)
CLASS_SCORE_THR           = getattr(C, "CLASS_SCORE_THR", {})
CLASS_SCORE_THR_BY_ID     = getattr(C, "CLASS_SCORE_THR_BY_ID", {})

DEBUG_OCR_PRINTS          = getattr(C, "DEBUG_OCR_PRINTS", False)

from config.ocr_setup import configure_tesseract, build_tessdata_config
from model import MultimodalFasterRCNN_EfficientB0
from utils.perf import perf_enabled, ResourceMonitor, PerfLogger

BBox = Tuple[int,int,int,int]

# =========================
# Geometría / NMS
# =========================
def _area(b: BBox) -> int:
    x1,y1,x2,y2=b; return max(0, x2-x1)*max(0, y2-y1)

def iou(a: BBox, b: BBox) -> float:
    ax1,ay1,ax2,ay2=a; bx1,by1,bx2,by2=b
    ix1,iy1 = max(ax1,bx1), max(ay1,by1)
    ix2,iy2 = min(ax2,bx2), min(ay2,by2)
    iw, ih  = max(0, ix2-ix1), max(0, iy2-iy1)
    inter   = iw*ih
    if inter <= 0: return 0.0
    ua = max(1,(ax2-ax1)*(ay2-ay1)) + max(1,(bx2-bx1)*(by2-by1)) - inter
    return inter/float(ua)

def nms(boxes: List[BBox], scores: List[float], iou_thr: float=0.5) -> List[int]:
    if not boxes: return []
    idxs = list(range(len(boxes)))
    idxs.sort(key=lambda i: float(scores[i]), reverse=True)
    keep=[]
    while idxs:
        i = idxs.pop(0)
        keep.append(i)
        remain=[]
        for j in idxs:
            if iou(boxes[i], boxes[j]) < iou_thr:
                remain.append(j)
        idxs = remain
    return keep

def _clip_box(b: BBox, W:int, H:int) -> BBox:
    x1,y1,x2,y2=b
    return (max(0,min(x1,W-1)), max(0,min(y1,H-1)),
            max(0,min(x2,W-1)), max(0,min(y2,H-1)))

def _expand_box(b: BBox, pad:int, W:int, H:int) -> BBox:
    x1,y1,x2,y2=b
    return _clip_box((x1-pad, y1-pad, x2+pad, y2+pad), W, H)

# =========================
# OCR helpers
# =========================
def _tess_config_str(psm: int) -> str:
    return f"-l {TESSERACT_LANGS} --oem {int(TESSERACT_OEM)} --psm {int(psm)} --dpi {int(OCR_DPI)} {build_tessdata_config()}"

def _prep_for_ocr_full(rgb: np.ndarray) -> tuple[np.ndarray, float]:
    h, w = rgb.shape[:2]; short=min(h,w)
    if short >= int(OCR_FULLFRAME_MIN_DIM): return rgb, 1.0
    s = float(OCR_FULLFRAME_MIN_DIM)/float(max(1,short))
    up = cv2.resize(rgb, (int(round(w*s)), int(round(h*s))), interpolation=cv2.INTER_CUBIC)
    return up, s

def run_ocr_fullframe_words(rgb: np.ndarray) -> dict:
    img_up, s = _prep_for_ocr_full(rgb)
    gray = cv2.cvtColor(img_up, cv2.COLOR_RGB2GRAY)
    cfg = _tess_config_str(int(OCR_FULLFRAME_PSM))
    data = pytesseract.image_to_data(gray, config=cfg, output_type=pytesseract.Output.DICT)
    data["_scale"] = s
    return data

# Limpieza / validación de texto
_re_alnum   = re.compile(r"[A-Za-z0-9]")
_re_symbol  = re.compile(r"[^A-Za-z0-9\s]")
_re_repeat  = re.compile(r"^(.)\1{3,}$")
_re_spaces  = re.compile(r"\s+")

def _normalize_unicode_spaces(text: str) -> str:
    t = unicodedata.normalize("NFC", text or "")
    t = t.replace("\x0c", "")
    t = _re_spaces.sub(" ", t).strip()
    return t

def _lexicon_ok(tokens: List[str]) -> bool:
    if not SIMPLE_LEXICON_CHECK:
        return True
    for tok in tokens:
        if tok.lower() in C.COMMON_WORDS:
            return True
    return False

def clean_ocr_text(text: str) -> tuple[str, bool, dict]:
    t = _normalize_unicode_spaces(text)
    if len(t) > OCR_MAX_CHARS: t = t[:OCR_MAX_CHARS]
    L = len(t)
    alnum = len(_re_alnum.findall(t))
    sym   = len(_re_symbol.findall(t))
    valid_ratio  = (alnum/L) if L>0 else 0.0
    symbol_ratio = (sym/L)   if L>0 else 1.0
    tokens = [w for w in re.split(r"[^\w]+", t) if w]
    if L < OCR_MIN_LEN:              return t, False, {"reason":"too_short","len":L}
    if _re_repeat.match(t):          return t, False, {"reason":"repeated_char","len":L}
    if alnum < OCR_MIN_ALNUM:        return t, False, {"reason":"few_alnum","alnum":alnum}
    if valid_ratio < OCR_MIN_VALID_RATIO:  return t, False, {"reason":"low_valid_ratio","ratio":valid_ratio}
    if symbol_ratio > OCR_MAX_SYMBOL_RATIO:return t, False, {"reason":"high_symbol_ratio","ratio":symbol_ratio}
    if not _lexicon_ok(tokens):      return t, False, {"reason":"lexicon_fail","tokens":tokens[:6]}
    return t, True, {"len":L,"alnum":alnum,"valid_ratio":valid_ratio,"symbol_ratio":symbol_ratio}

# Estructuras OCR
@dataclass
class OCRWord:
    text: str
    bbox: BBox  # x1,y1,x2,y2 (coords originales)
    conf: float # 0..1

def _extract_words_from_data(data: dict) -> List[OCRWord]:
    s = float(data.get("_scale",1.0) or 1.0)
    words: List[OCRWord] = []
    n = len(data.get("text", []))
    for i in range(n):
        txt = (data["text"][i] or "").strip()
        if not txt: continue
        try: conf_raw = float(data["conf"][i])
        except: conf_raw = -1.0
        if conf_raw < 0: continue
        x,y,w,h = data["left"][i],data["top"][i],data["width"][i],data["height"][i]
        if w<=1 or h<=1: continue
        if s != 1.0:
            x=int(round(x/s)); y=int(round(y/s)); w=int(round(w/s)); h=int(round(h/s))
        words.append(OCRWord(txt,(x,y,x+w,y+h), min(max(conf_raw/100.0,0.0),1.0)))
    return words

def _group_words_into_lines(words: List[OCRWord]) -> List[Tuple[BBox, str, List[OCRWord]]]:
    if not words: return []
    words = sorted(words, key=lambda w: (w.bbox[1], w.bbox[0]))
    def vcenter(b): return 0.5*(b[1]+b[3])
    # gaps relativos a mediana de altura
    hs = [w.bbox[3]-w.bbox[1] for w in words]
    h_med = max(1.0, float(np.median(hs)))
    max_vgap = float(TEXT_LINE_MAX_VGAP)
    max_hgap = float(TEXT_LINE_MAX_HGAP)
    lines=[]; cur=[words[0]]
    for w in words[1:]:
        prev=cur[-1]
        same = (abs(vcenter(prev.bbox)-vcenter(w.bbox)) <= max_vgap) and ((w.bbox[0]-prev.bbox[2]) <= max_hgap)
        if same: cur.append(w)
        else:    lines.append(cur); cur=[w]
    if cur: lines.append(cur)
    out=[]
    for line in lines:
        xs1, ys1, xs2, ys2 = zip(*[w.bbox for w in line])
        b = (min(xs1), min(ys1), max(xs2), max(ys2))
        text = " ".join(w.text for w in line)
        out.append((b, text, line))
    return out

# =========================
# Visual / refinado (PORTADO DE LIVE)  :contentReference[oaicite:4]{index=4}
# =========================
def _percentile(a: np.ndarray, p: float) -> float:
    return float(np.percentile(a.reshape(-1), p))

def _border_ok(rgb: np.ndarray, box: BBox) -> tuple[bool, float]:
    x1,y1,x2,y2 = _clip_box(box, rgb.shape[1], rgb.shape[0])
    if x2<=x1 or y2<=y1: return False, 0.0
    strip = int(max(1, EDGE_STRIP_PX))
    roi = rgb[y1:y2, x1:x2, :]
    if roi.size == 0: return False, 0.0
    gray = cv2.cvtColor(roi, cv2.COLOR_RGB2GRAY)
    gx = cv2.Sobel(gray, cv2.CV_32F, 1, 0, ksize=3)
    gy = cv2.Sobel(gray, cv2.CV_32F, 0, 1, ksize=3)
    mag = cv2.magnitude(gx, gy)
    top, bottom = mag[0:strip,:], mag[-strip:,:]
    left, right = mag[:,0:strip], mag[:,-strip:]
    vals = np.concatenate([top.reshape(-1), bottom.reshape(-1), left.reshape(-1), right.reshape(-1)], axis=0)
    if vals.size == 0: return False, 0.0
    pctl = float(np.percentile(vals, float(VIS_BORDER_GRAD_PCTL)))
    return (pctl >= float(VIS_BORDER_GRAD_MIN)), pctl

def _edge_snap(rgb: np.ndarray, text_bb: BBox) -> Optional[BBox]:
    H,W = rgb.shape[:2]
    tx1,ty1,tx2,ty2 = text_bb
    th  = max(1, ty2-ty1)
    pad = int(round(float(VIS_SEARCH_PAD_FACTOR)*th))
    sx1,sy1,sx2,sy2 = _expand_box(text_bb, pad, W, H)
    roi = rgb[sy1:sy2, sx1:sx2, :]
    if roi.size == 0: return None
    gray = cv2.cvtColor(roi, cv2.COLOR_RGB2GRAY)
    gx = cv2.Sobel(gray, cv2.CV_32F,1,0,ksize=3); gy = cv2.Sobel(gray, cv2.CV_32F,0,1,ksize=3)
    mag = cv2.magnitude(gx, gy)
    low  = _percentile(mag, float(EDGE_PCTL_LOW))
    high = _percentile(mag, float(EDGE_PCTL_HIGH))
    strong = (mag >= high).astype(np.uint8)
    weak   = ((mag >= low) & (mag < high)).astype(np.uint8)
    edge = strong.copy()
    edge = cv2.dilate(edge, np.ones((3,3), np.uint8), iterations=1)
    edge[edge==0] = weak[edge==0]

    x1, y1 = max(0, tx1 - sx1), max(0, ty1 - sy1)
    x2, y2 = min(edge.shape[1]-1, tx2 - sx2), min(edge.shape[0]-1, ty2 - sy2)

    def walk_left(x):
        run=0; best=0
        for xi in range(x, -1, -1):
            val = int(np.count_nonzero(edge[y1:y2, xi:xi+1])>0)
            run = run+1 if val else 0
            if run >= EDGE_MIN_RUN: best=xi; break
        return best
    def walk_right(x):
        run=0; best=edge.shape[1]-1
        for xi in range(x, edge.shape[1]):
            val = int(np.count_nonzero(edge[y1:y2, xi:xi+1])>0)
            run = run+1 if val else 0
            if run >= EDGE_MIN_RUN: best=xi; break
        return best
    def walk_up(y):
        run=0; best=0
        for yi in range(y, -1, -1):
            val = int(np.count_nonzero(edge[yi:yi+1, x1:x2])>0)
            run = run+1 if val else 0
            if run >= EDGE_MIN_RUN: best=yi; break
        return best
    def walk_down(y):
        run=0; best=edge.shape[0]-1
        for yi in range(y, edge.shape[0]):
            val = int(np.count_nonzero(edge[yi:yi+1, x1:x2])>0)
            run = run+1 if val else 0
            if run >= EDGE_MIN_RUN: best=yi; break
        return best

    ex1,ex2 = walk_left(x1),  walk_right(x2)
    ey1,ey2 = walk_up(y1),    walk_down(y2)
    X1,Y1,X2,Y2 = ex1+sx1, ey1+sy1, ex2+sx1, ey2+sy1
    if X2<=X1 or Y2<=Y1: return None
    cand = (X1,Y1,X2,Y2)
    ok, _ = _border_ok(rgb, cand)
    return cand if ok else None

def _create_mser():
    try:
        m = cv2.MSER_create(int(MSER_DELTA), int(MSER_MIN_AREA), int(MSER_MAX_AREA))
    except TypeError:
        m = cv2.MSER_create()
        if hasattr(m,"setDelta"):        m.setDelta(int(MSER_DELTA))
        if hasattr(m,"setMinArea"):      m.setMinArea(int(MSER_MIN_AREA))
        if hasattr(m,"setMaxArea"):      m.setMaxArea(int(MSER_MAX_AREA))
        if hasattr(m,"setMaxVariation"): m.setMaxVariation(float(MSER_MAX_VARIATION))
    else:
        if hasattr(m,"setMaxVariation"): m.setMaxVariation(float(MSER_MAX_VARIATION))
    return m

def _mser_box(rgb: np.ndarray, text_bb: BBox) -> Optional[BBox]:
    H,W = rgb.shape[:2]
    tx1,ty1,tx2,ty2 = text_bb
    th  = max(1, ty2-ty1)
    pad = int(round(float(VIS_SEARCH_PAD_FACTOR)*th))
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
    textA = max(1,(tx2-tx1)*(ty2-ty1))
    best=None; best_score=-1e9
    for pts in regions:
        x,y,w,h = cv2.boundingRect(pts)
        X1,Y1,X2,Y2 = x+sx1, y+sy1, x+sx1+w, y+sy1+h
        bw,bh = max(1,X2-X1), max(1,Y2-Y1)
        bA = bw*bh
        ix1,iy1 = max(X1,tx1), max(Y1,ty1)
        ix2,iy2 = min(X2,tx2), min(Y2,ty2)
        cover = (max(0,ix2-ix1)*max(0,iy2-iy1))/float(textA)
        if cover < float(VIS_RECT_MIN_TEXT_COVER): continue
        patch = rgb[Y1:Y2, X1:X2, :]
        if patch.size == 0: continue
        v_std = float(np.std(cv2.cvtColor(patch, cv2.COLOR_RGB2HSV)[...,2]))
        if v_std > float(VIS_RECT_MAX_INNER_STD):  continue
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
    tight = float(tA)/float(bA)
    x1,y1,x2,y2 = container
    patch = rgb[y1:y2, x1:x2, :]
    hsv = cv2.cvtColor(patch, cv2.COLOR_RGB2HSV)
    v_std = float(np.std(hsv[...,2]))
    homo  = max(0.0, 1.0 - v_std/(VIS_RECT_MAX_INNER_STD+1e-6))
    score = 0.50*border_norm + 0.30*tight + 0.20*homo
    return float(max(0.0, min(1.0, score)))

@dataclass
class VisualContext:
    box: BBox
    source: str   # "edge" | "mser" | "consensus" | "fallback"
    score: float  # 0..1

class VisualContextRefiner:
    """Refina bbox OCR buscando contenedor visual coherente (igual que LIVE)."""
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

# =========================
# Fusión multimodal (doble recorte + gating)  :contentReference[oaicite:5]{index=5}
# =========================
def _combine_probs(p_vis: torch.Tensor, p_ocr: torch.Tensor, vscore: float) -> torch.Tensor:
    if vscore < float(VIS_SUPPORT_MIN):
        wv = 0.0;  wo = 1.0
    elif vscore < float(VIS_SUPPORT_STRONG):
        wv = 0.30; wo = 0.70
    else:
        wv = 0.50; wo = 0.50
    return wv*p_vis + wo*p_ocr

def fuse_multimodal_score_boost(mm_prob: float, visual_score: float) -> float:
    w = float(VISUAL_SUPPORT_WEIGHT)
    boost = min(1.0 + w*visual_score, float(SCORE_BOOST_CAP))
    return float(max(0.0, min(1.0, mm_prob*boost)))

def _thr_for_label(label: str, cls_id: Optional[int]=None) -> float:
    if cls_id is not None and int(cls_id) in CLASS_SCORE_THR_BY_ID:
        return float(CLASS_SCORE_THR_BY_ID[int(cls_id)])
    if label in CLASS_SCORE_THR:
        return float(CLASS_SCORE_THR[label])
    return float(BASE_SCORE_THR)

# =========================
# Modelo / worker
# =========================
class AuditQueueWorker(QObject):
    """
    Procesa imágenes encoladas y emite:
      processed(seq_id:int, result: (PIL.Image, [ (box,label,score,text), ... ]))
    """
    processed   = pyqtSignal(int, object)
    queue_empty = pyqtSignal()
    error       = pyqtSignal(str)
    ready       = pyqtSignal()

    def __init__(self, device: str, checkpoint_path: str, num_classes: int = len(LABELS),
                 text_model_name: str = "bert-base-multilingual-cased", parent=None,
                 model: Optional[MultimodalFasterRCNN_EfficientB0]=None):
        super().__init__(parent)
        self.device = torch.device(device if device else (DEVICE if isinstance(DEVICE, torch.device) else ("cuda" if torch.cuda.is_available() else "cpu")))
        self.checkpoint_path = checkpoint_path
        self.num_classes = int(num_classes)
        self.text_model_name = text_model_name

        self._q: "queue.Queue[tuple[int, Image.Image, float]]" = queue.Queue()
        self._pending = 0
        self._pending_lock = threading.Lock()
        self._consumer_thr: Optional[threading.Thread] = None
        self._stop = False
        self._started = False
        self._last_empty = False
        self._model: Optional[MultimodalFasterRCNN_EfficientB0] = model
        self._use_amp = torch.cuda.is_available() and (str(self.device).startswith("cuda"))
        self._perf = perf_enabled()

    @pyqtSlot()
    def start_worker(self):
        """Inicializa Tesseract y el modelo multimodal (detector ON)."""
        if self._started:
            return
        try:
            configure_tesseract(strict=True)
            self._init_model()
        except Exception as e:
            self.error.emit(f"Error inicializando auditoría: {e}")
            return
        self._stop = False
        self._consumer_thr = threading.Thread(target=self._consume_loop, name="AuditConsumer", daemon=True)
        self._consumer_thr.start()
        self._started = True
        self.ready.emit()

    def _init_model(self):
        if self._model is None:
            self._model = MultimodalFasterRCNN_EfficientB0(
                num_classes=self.num_classes,
                text_model_name=self.text_model_name,
                init_detector=True
            )
            self._safe_load_checkpoint(self.checkpoint_path)
        try:
            self._model = self._model.to(self.device)
        except Exception:
            self.device = torch.device("cpu")
            self._model = self._model.to(self.device)
        self._model.eval()
        self._tune_detector_for_recall()
        self._use_amp = torch.cuda.is_available() and (str(self.device).startswith("cuda"))

    def _safe_load_checkpoint(self, path: str):
        if not path or not os.path.isfile(path):
            raise FileNotFoundError(f"Checkpoint no encontrado: {path}")
        ckpt: Dict[str, Any] = torch.load(path, map_location="cpu")
        if isinstance(ckpt, dict):
            if "model" in ckpt and isinstance(ckpt["model"], dict):
                sd = ckpt["model"]
            elif "state_dict" in ckpt and isinstance(ckpt["state_dict"], dict):
                sd = ckpt["state_dict"]
            else:
                sd = ckpt
        else:
            raise ValueError("Formato de checkpoint no soportado")
        new_sd = {}
        for k, v in sd.items():
            nk = k[7:] if k.startswith("module.") else k
            new_sd[nk] = v
        self._model.load_state_dict(new_sd, strict=False)

    def _tune_detector_for_recall(self):
        """Relaja RPN/ROIHeads (idéntico a tu versión previa)."""
        det = getattr(self._model, "detector", None) or self._model
        try:
            roi = getattr(det, "roi_heads", None)
            if roi is not None:
                if hasattr(roi, "score_thresh"):        roi.score_thresh = 0.0
                if hasattr(roi, "nms_thresh"):           roi.nms_thresh = 0.9
                if hasattr(roi, "detections_per_img"):   roi.detections_per_img = 300
            rpn = getattr(det, "rpn", None)
            if rpn is not None:
                for attr in ("pre_nms_top_n", "post_nms_top_n"):
                    if hasattr(rpn, attr) and isinstance(getattr(rpn, attr), dict):
                        getattr(rpn, attr)["training"] = 4000
                        getattr(rpn, attr)["testing"]  = 2000
                if hasattr(rpn, "pre_nms_top_n_train"):  rpn.pre_nms_top_n_train  = 4000
                if hasattr(rpn, "pre_nms_top_n_test"):   rpn.pre_nms_top_n_test   = 4000
                if hasattr(rpn, "post_nms_top_n_train"): rpn.post_nms_top_n_train = 2000
                if hasattr(rpn, "post_nms_top_n_test"):  rpn.post_nms_top_n_test  = 2000
                if hasattr(rpn, "nms_thresh"):           rpn.nms_thresh = 0.9
        except Exception:
            pass

    @pyqtSlot()
    def start(self):  # alias
        self.start_worker()

    @pyqtSlot(object, int)
    def enqueue(self, pil_img: Image.Image, seq_id: int):
        if self._stop: return
        with self._pending_lock:
            self._pending += 1
        import time as _t
        self._q.put((seq_id, pil_img, _t.perf_counter()))

    @pyqtSlot()
    def request_stop(self):
        self._stop = True
        try:
            while not self._q.empty():
                self._q.get_nowait()
        except Exception:
            pass
        try:
            thr = self._consumer_thr
            self._consumer_thr = None
            if thr and thr.is_alive():
                thr.join(timeout=3.0)
        except Exception:
            pass

    def pending(self) -> int:
        with self._pending_lock:
            return self._pending

    # =========================
    # Bucle de consumo
    # =========================
    def _consume_loop(self):
        while not self._stop:
            try:
                seq_id, pil_img, enq_t = self._q.get(timeout=0.1)
            except queue.Empty:
                if self._pending == 0 and not self._last_empty:
                    self._last_empty = True
                    self.queue_empty.emit()
                continue
            try:
                self._last_empty = False
                t_start = __import__('time').perf_counter()
                result = self._process_one(pil_img)
                t_total = (__import__('time').perf_counter() - t_start) * 1000.0
                if self._perf:
                    q_wait = 0.0
                    if enq_t is not None:
                        try:
                            q_wait = max(0.0, (t_start - float(enq_t)) * 1000.0)
                        except Exception:
                            pass
                    PerfLogger.log_event('audit_image_done', {
                        'elapsed_ms': round(t_total, 3),
                        'queue_wait_ms': round(q_wait, 3),
                        'counts': {'final': len(result[1])}
                    })
                self.processed.emit(seq_id, result)
            finally:
                with self._pending_lock:
                    self._pending = max(0, self._pending - 1)
                if self._q.empty() and not self._last_empty:
                    self._last_empty = True
                    self.queue_empty.emit()

    # =========================
    # Paso 1) Detección (propuestas visuales)
    # =========================
    @torch.inference_mode()
    def _detect(self, pil_img: Image.Image):
        pil_s = pil_img
        if DOWNSCALE_FOR_DETECT != 1.0:
            w, h = pil_img.size
            pil_s = pil_img.resize((int(w * DOWNSCALE_FOR_DETECT), int(h * DOWNSCALE_FOR_DETECT)), Image.BILINEAR)
        arr = np.asarray(pil_s, dtype=np.uint8).copy()
        x = torch.from_numpy(arr).permute(2, 0, 1).float() / 255.0
        device_eff = self.device if (str(self.device).startswith("cuda") and self._use_amp) else torch.device("cpu")
        x = x.to(device_eff, non_blocking=False)
        try:
            with torch.autocast("cuda", enabled=(device_eff.type == "cuda" and self._use_amp)):
                out = self._model.detector([x])[0]
        except Exception:
            device_eff = torch.device("cpu")
            x = x.to(device_eff)
            with torch.no_grad():
                out = self._model.detector([x])[0]
            self._use_amp = False
        if DOWNSCALE_FOR_DETECT != 1.0 and out.get('boxes') is not None:
            out['boxes'] = out['boxes'] / DOWNSCALE_FOR_DETECT
        return out

    # =========================
    # Paso 2) Propuestas texto-primero + fusión con visual
    # (devuelve lista de (final_box, ocr_box, text, vscore))
    # =========================
    def _proposals_text_first_with_visual(self, rgb: np.ndarray, det) -> List[Tuple[BBox, BBox, str, float]]:
        H, W = rgb.shape[:2]

        # --- OCR full-frame → palabras ---
        data = run_ocr_fullframe_words(rgb)
        words = _extract_words_from_data(data)

        # --- Agrupar a líneas (texto-primero) ---
        line_rois = _group_words_into_lines(words)
        props: List[Tuple[BBox, BBox, str, float]] = []

        # a) Desde texto puro: cada línea → refinar visualmente
        for bb, txt, ws in line_rois:
            if len(ws) < int(TEXT_MIN_WORDS_PER_ROI):
                continue
            t_clean, ok, _ = clean_ocr_text(txt)
            if not (ok or ALLOW_NO_TEXT):
                continue
            ref = VisualContextRefiner(rgb).refine(bb)
            final_box = ref.box if _container_ok((W,H), ref.box, bb) else _clip_box(bb, W, H)
            vscore    = float(ref.score if final_box != bb else 0.0)
            props.append((final_box, _clip_box(bb, W, H), t_clean, vscore))

        # b) Desde detector visual: cajas que cubran palabras → snap al hull de palabras cubiertas
        if det is not None and det.get('boxes') is not None:
            boxes = det['boxes'].detach().cpu().tolist()
            dscores = det.get('scores')
            dscores = dscores.detach().cpu().tolist() if dscores is not None else [1.0]*len(boxes)
            vis_boxes, vis_scores = [], []
            for (x1,y1,x2,y2), s in zip(boxes, dscores):
                xi1, yi1, xi2, yi2 = map(int, (x1,y1,x2,y2))
                if xi1>=xi2 or yi1>=yi2: continue
                xi1=max(0,min(xi1,W-1)); xi2=max(0,min(xi2,W-1))
                yi1=max(0,min(yi1,H-1)); yi2=max(0,min(yi2,H-1))
                vis_boxes.append((xi1,yi1,xi2,yi2)); vis_scores.append(float(s))
            if vis_boxes:
                keep_idx = nms(vis_boxes, vis_scores, iou_thr=float(NMS_IOU))
                vis_boxes = [vis_boxes[i] for i in keep_idx]

            for vb in vis_boxes:
                covered = [w for w in words if iou(vb, w.bbox) >= float(TEXT_FUSE_IOU_WORD)]
                if len(covered) < int(TEXT_MIN_WORDS_PER_ROI):
                    continue
                xs1, ys1, xs2, ys2 = zip(*[w.bbox for w in covered])
                hb = (min(xs1), min(ys1), max(xs2), max(ys2))
                covered_sorted = sorted(covered, key=lambda w: (w.bbox[1], w.bbox[0]))
                text = " ".join(w.text for w in covered_sorted)
                t_clean, ok, _ = clean_ocr_text(text)
                if not (ok or ALLOW_NO_TEXT):
                    continue
                # refinado adicional desde hull textual
                ref = VisualContextRefiner(rgb).refine(hb)
                final_box = ref.box if _container_ok((W,H), ref.box, hb) else _clip_box(hb, W, H)
                vscore    = float(ref.score if final_box != hb else 0.0)
                props.append((final_box, _clip_box(hb, W, H), t_clean, vscore))

        # NMS por texto (proxy) + top-K
        if not props:
            return []
        boxes = [p[0] for p in props]
        scores = [min(len(p[2]),100)/100.0 for p in props]
        keep = nms(boxes, scores, iou_thr=float(NMS_IOU))
        props = [props[i] for i in keep]

        k = int(MAX_ROIS_PER_FRAME) if MAX_ROIS_PER_FRAME else 100
        if k > 0 and len(props) > k:
            order = sorted(range(len(props)), key=lambda i: len(props[i][2]), reverse=True)[:k]
            props = [props[i] for i in order]

        if DEBUG_OCR_PRINTS:
            print(f"[audit/props] props finales: {len(props)}")
        return props

    # =========================
    # Paso 3) Clasificación multimodal (doble recorte + fusión)
    # =========================
    def _crop(self, rgb: np.ndarray, b: BBox) -> np.ndarray:
        x1,y1,x2,y2 = b
        H,W = rgb.shape[:2]
        x1=max(0,min(x1,W-1)); x2=max(0,min(x2,W-1))
        y1=max(0,min(y1,H-1)); y2=max(0,min(y2,H-1))
        if x2<=x1 or y2<=y1: return np.zeros((0,0,3), dtype=np.uint8)
        return rgb[y1:y2, x1:x2, :]

    @torch.inference_mode()
    def _classify_dual(self, rgb: np.ndarray, props: List[Tuple[BBox, BBox, str, float]]) \
            -> List[Tuple[BBox, int, float, str]]:
        if not props:
            return []
        # Preparar lotes de crops (visual y OCR) y textos
        crops_vis = []
        crops_ocr = []
        texts = []
        vscores = []
        for (final_box, ocr_box, text, vsc) in props:
            roi_v = self._crop(rgb, final_box)
            roi_t = self._crop(rgb, ocr_box)
            roi_v = cv2.resize(roi_v, (IMAGE_CROP_SIZE, IMAGE_CROP_SIZE), interpolation=cv2.INTER_AREA)
            roi_t = cv2.resize(roi_t, (IMAGE_CROP_SIZE, IMAGE_CROP_SIZE), interpolation=cv2.INTER_AREA)
            crops_vis.append(torch.from_numpy(roi_v).permute(2,0,1).float()/255.0)
            crops_ocr.append(torch.from_numpy(roi_t).permute(2,0,1).float()/255.0)
            texts.append(text)
            vscores.append(float(vsc))

        device_eff = self.device if (str(self.device).startswith("cuda") and self._use_amp) else torch.device("cpu")
        X_vis = torch.stack(crops_vis,0) if crops_vis else torch.empty(0)
        X_ocr = torch.stack(crops_ocr,0) if crops_ocr else torch.empty(0)
        X_all = torch.cat([X_vis, X_ocr], dim=0).to(device_eff) if (len(crops_vis)+len(crops_ocr))>0 else torch.empty(0)

        texts_all = texts + texts  # concatenamos textos para ambas vistas

        try:
            with torch.autocast("cuda", enabled=(device_eff.type=="cuda" and self._use_amp)):
                logits_all = self._model.mm_infer(X_all, texts_all, device=device_eff)
        except Exception:
            device_eff = torch.device("cpu")
            X_all = X_all.to(device_eff)
            logits_all = self._model.mm_infer(X_all, texts_all, device=device_eff)
            self._use_amp = False

        probs_all = torch.softmax(logits_all, dim=-1)
        n = len(texts)
        probs_vis = probs_all[:n, :]
        probs_ocr = probs_all[n:, :]

        results=[]
        for i in range(n):
            # fusión por vscore (o "boost")
            if FUSE_STRATEGY == "boost":
                cls_id = int(torch.argmax(probs_ocr[i]).item())  # base OCR
                prob   = float(torch.max(probs_ocr[i]).item())
                prob   = fuse_multimodal_score_boost(prob, float(vscores[i]))
            else:
                p_comb = _combine_probs(probs_vis[i], probs_ocr[i], float(vscores[i]))
                cls_id = int(torch.argmax(p_comb).item())
                prob   = float(torch.max(p_comb).item())
            results.append((props[i][0], cls_id, prob, texts[i]))  # usamos caja refinada (visual)
        return results

    # =========================
    # Paso 4) Umbralado + NMS
    # =========================
    def _threshold_and_nms(self, preds: List[Tuple[BBox, int, float, str]]) -> List[Tuple[BBox, int, float, str]]:
        if not preds:
            return []
        prelim=[]
        for (b, cid, p, t) in preds:
            label = LABELS.get(int(cid), f"{cid}")
            if float(p) >= _thr_for_label(label, int(cid)):
                prelim.append((b, cid, float(p), t))
        if not prelim:
            return []
        boxes  = [p[0] for p in prelim]
        scores = [p[2] for p in prelim]
        keep = nms(boxes, scores, iou_thr=float(NMS_IOU))
        return [prelim[i] for i in keep]

    # =========================
    # Orquestación por imagen
    # =========================
    def _process_one(self, pil_img: Image.Image):
        rgb = np.asarray(pil_img.convert("RGB"), dtype=np.uint8)

        mon = ResourceMonitor(device=str(self.device)) if self._perf else None
        if mon is not None: mon.start()
        t_all = __import__('time').perf_counter()

        # (1) Detección visual
        t1 = __import__('time').perf_counter()
        det = self._detect(pil_img)
        t_detect = (__import__('time').perf_counter() - t1) * 1000.0

        # (2) Propuestas texto-primero + refinado visual (doble caja + vscore)
        t2 = __import__('time').perf_counter()
        props = self._proposals_text_first_with_visual(rgb, det)  # [(final_box, ocr_box, text, vscore)]
        t_props = (__import__('time').perf_counter() - t2) * 1000.0
        if not props:
            elapsed_ms = (__import__('time').perf_counter() - t_all) * 1000.0
            if self._perf:
                data = {'elapsed_ms': round(elapsed_ms,3),
                        'steps_ms': {'detect': round(t_detect,3), 'props_fusion': round(t_props,3)},
                        'counts': {'rois_total': 0, 'final': 0}}
                if mon is not None: mon.stop(); data['resources'] = mon.summary()
                PerfLogger.log_event('audit_image_done', data)
            return (pil_img, [])

        # (3) Clasificación multimodal (doble recorte + fusión)
        t3 = __import__('time').perf_counter()
        preds = self._classify_dual(rgb, props)  # [(box, cls_id, prob, text)]
        t_class = (__import__('time').perf_counter() - t3) * 1000.0
        if not preds:
            elapsed_ms = (__import__('time').perf_counter() - t_all) * 1000.0
            if self._perf:
                data = {'elapsed_ms': round(elapsed_ms,3),
                        'steps_ms': {'detect': round(t_detect,3), 'props_fusion': round(t_props,3), 'class': round(t_class,3)},
                        'counts': {'rois_total': len(props), 'final': 0}}
                if mon is not None: mon.stop(); data['resources'] = mon.summary()
                PerfLogger.log_event('audit_image_done', data)
            return (pil_img, [])

        # (4) Umbralado + NMS
        t4 = __import__('time').perf_counter()
        final = self._threshold_and_nms(preds)
        t_nms = (__import__('time').perf_counter() - t4) * 1000.0

        # Salida final (box, label_str, score_float, text)
        results = [(b, LABELS.get(int(c),"{}".format(c)), float(s), t) for (b,c,s,t) in final]

        elapsed_ms = (__import__('time').perf_counter() - t_all) * 1000.0
        if self._perf:
            data = {'elapsed_ms': round(elapsed_ms,3),
                    'steps_ms': {'detect': round(t_detect,3), 'props_fusion': round(t_props,3),
                                 'class': round(t_class,3), 'post_nms': round(t_nms,3)},
                    'counts': {'rois_total': len(props), 'final': len(results)}}
            if mon is not None: mon.stop(); data['resources'] = mon.summary()
            PerfLogger.log_event('audit_image_done', data)
        return (pil_img, results)
