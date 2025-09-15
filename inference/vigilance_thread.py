# vigilance_thread.py
# -*- coding: utf-8 -*-
"""
LIVE: OCR→BLOQUES (texto manda) + VISUAL Edge-snap + MSER con CONSENSO
- FIX: compatibilidad MSER en OpenCV (sin kwargs; fallback con setters).
"""

from __future__ import annotations
import threading, time, re, unicodedata
from dataclasses import dataclass
from typing import List, Tuple, Optional

import cv2
import numpy as np
import torch
import mss
from PIL import Image
from PyQt6.QtCore import QThread, pyqtSignal, pyqtSlot
import pytesseract

try:
    from config.ocr_setup import configure_tesseract, build_tessdata_config
except Exception:
    def configure_tesseract(strict: bool = False): pass
    def build_tessdata_config() -> str: return ""
try:
    from utils.perf import perf_enabled, ResourceMonitor, PerfLogger
except Exception:
    def perf_enabled(): return False
    class ResourceMonitor:
        def __init__(self, device: str): pass
        def start(self): pass
        def stop(self): pass
        def summary(self): return {}
    class PerfLogger:
        @staticmethod
        def log_event(*args, **kwargs): pass

from config import constants as C

DEVICE                    = C.DEVICE
LABELS                    = C.LABELS
ALLOW_NO_TEXT             = C.ALLOW_NO_TEXT
TESSERACT_TIMEOUT_PER_ROI = C.TESSERACT_TIMEOUT_PER_ROI
DOWNSCALE_FOR_DETECT      = C.DOWNSCALE_FOR_DETECT
NMS_IOU                   = C.NMS_IOU
IMAGE_CROP_SIZE           = C.IMAGE_CROP_SIZE
TESSERACT_LANGS           = C.TESSERACT_LANGS
TESSERACT_OEM             = C.TESSERACT_OEM
TESSERACT_PSM             = C.TESSERACT_PSM
OCR_DPI                   = C.OCR_DPI

OCR_MIN_ALNUM            = C.OCR_MIN_ALNUM_CHARS
OCR_MIN_VALID_RATIO      = C.OCR_MIN_VALID_RATIO
OCR_MAX_SYMBOL_RATIO     = C.OCR_MAX_SYMBOL_RATIO
OCR_MIN_LEN              = C.OCR_MIN_LENGTH
OCR_MAX_CHARS            = C.MAX_TEXT_CHARS_PER_ROI
OCR_UPSCALE_MIN_DIM      = C.OCR_UPSCALE_MIN_DIM
DEBUG_OCR_PRINTS         = getattr(C, "DEBUG_OCR_PRINTS", False)
MAX_ROIS_PER_FRAME       = C.MAX_DETECTIONS
SIMPLE_LEXICON_CHECK     = getattr(C, "SIMPLE_LEXICON_CHECK", False)

MM_SCORE_WEIGHT          = getattr(C, "MM_SCORE_WEIGHT", 1.0)

LINE_MAX_HGAP_FACTOR     = getattr(C, "LINE_MAX_HGAP_FACTOR", 0.8)
LINE_MAX_VCENTER_DELTA   = getattr(C, "LINE_MAX_VCENTER_DELTA", 0.6)
PARA_MAX_VGAP_FACTOR     = getattr(C, "PARA_MAX_VGAP_FACTOR", 1.2)
PARA_MIN_LINES           = getattr(C, "PARA_MIN_LINES", 1)

CONTAINER_MIN_PADDING_PX   = getattr(C, "CONTAINER_MIN_PADDING_PX", 4)
CONTAINER_MAX_AREA_FRAC    = getattr(C, "CONTAINER_MAX_AREA_FRAC", 0.28)
CONTAINER_MAX_ASPECT_RATIO = getattr(C, "CONTAINER_MAX_ASPECT_RATIO", 14.0)
CONTAINER_MAX_AREA_X_TEXT  = getattr(C, "CONTAINER_MAX_AREA_X_TEXT", 24.0)

# Visual
VIS_SEARCH_PAD_FACTOR      = getattr(C, "VIS_SEARCH_PAD_FACTOR", 2.5)

EDGE_STRIP_PX              = getattr(C, "EDGE_STRIP_PX", 3)
EDGE_PCTL_LOW              = getattr(C, "EDGE_PCTL_LOW", 70.0)
EDGE_PCTL_HIGH             = getattr(C, "EDGE_PCTL_HIGH", 87.0)
EDGE_MIN_RUN               = getattr(C, "EDGE_MIN_RUN", 3)

MSER_MIN_AREA              = getattr(C, "MSER_MIN_AREA", 60)
MSER_MAX_AREA              = getattr(C, "MSER_MAX_AREA", 200000)
MSER_DELTA                 = getattr(C, "MSER_DELTA", 5)
MSER_MAX_VARIATION         = getattr(C, "MSER_MAX_VARIATION", 0.25)
VIS_RECT_MIN_TEXT_COVER    = getattr(C, "VIS_RECT_MIN_TEXT_COVER", 0.90)
VIS_RECT_MAX_INNER_STD     = getattr(C, "VIS_RECT_MAX_INNER_STD", 22.0)

VIS_CONSENSUS_IOU          = getattr(C, "VIS_CONSENSUS_IOU", 0.70)

def _area(b): x1,y1,x2,y2=b; return max(0, x2-x1)*max(0, y2-y1)

def iou(a: Tuple[int,int,int,int], b: Tuple[int,int,int,int]) -> float:
    ax1, ay1, ax2, ay2 = a
    bx1, by1, bx2, by2 = b
    ix1, iy1 = max(ax1,bx1), max(ay1,by1)
    ix2, iy2 = min(ax2,bx2), min(ay2,by2)
    iw, ih = max(0, ix2-ix1), max(0, iy2-iy1)
    inter = iw*ih
    if inter <= 0: return 0.0
    ua = max(1,(ax2-ax1)*(ay2-ay1)) + max(1,(bx2-bx1)*(by2-by1)) - inter
    return inter/float(ua)

def nms(boxes, scores, iou_thr=0.5, alpha=0.0):
    if not boxes: return []
    adj = [float(s) for s in scores]
    idxs = list(range(len(boxes))); idxs.sort(key=lambda i: adj[i], reverse=True)
    keep=[]
    while idxs:
        i=idxs.pop(0); keep.append(i)
        bx1,by1,bx2,by2 = boxes[i]
        rem=[]
        for j in idxs:
            ax1,ay1,ax2,ay2 = boxes[j]
            ix1,iy1 = max(bx1,ax1), max(by1,ay1)
            ix2,iy2 = min(bx2,ax2), min(by2,by2)
            iw,ih = max(0, ix2-ix1), max(0, iy2-iy1)
            inter = iw*ih
            if inter<=0: rem.append(j); continue
            ua = max(1,(bx2-bx1)*(by2-by1)) + max(1,(ax2-ax1)*(ay2-ay1)) - inter
            if (inter/float(ua)) < iou_thr: rem.append(j)
        idxs = rem
    return keep

def _tess_cfg(psm:int) -> str:
    return f"-l {TESSERACT_LANGS} --oem {int(TESSERACT_OEM)} --psm {int(psm)} --dpi {int(OCR_DPI)} {build_tessdata_config()}"

def _prep_full(rgb: np.ndarray) -> tuple[np.ndarray, float]:
    h,w = rgb.shape[:2]; short=min(h,w)
    min_dim = int(getattr(C, "OCR_FULLFRAME_MIN_DIM", 900))
    if short >= min_dim: return rgb, 1.0
    s = float(min_dim)/float(max(1,short))
    up = cv2.resize(rgb, (int(round(w*s)), int(round(h*s))), interpolation=cv2.INTER_CUBIC)
    return up, s

def ocr_full_words(rgb: np.ndarray) -> dict:
    up, s = _prep_full(rgb)
    gray = cv2.cvtColor(up, cv2.COLOR_RGB2GRAY)
    data = pytesseract.image_to_data(gray, config=_tess_cfg(getattr(C, "OCR_FULLFRAME_PSM", 6)), output_type=pytesseract.Output.DICT)
    data["_scale"] = s
    return data

_re_alnum   = re.compile(r"[A-Za-z0-9]")
_re_symbol  = re.compile(r"[^A-Za-z0-9\s]")
_re_repeat  = re.compile(r"^(.)\1{3,}$")
_re_spaces  = re.compile(r"\s+")

def _norm(text: str) -> str:
    t = unicodedata.normalize("NFC", text or "")
    t = t.replace("\x0c","")
    t = _re_spaces.sub(" ", t).strip()
    return t

def clean_text(text: str) -> tuple[str,bool,dict]:
    t = _norm(text)
    if len(t) > OCR_MAX_CHARS: t = t[:OCR_MAX_CHARS]
    L=len(t); alnum=len(_re_alnum.findall(t)); sym=len(_re_symbol.findall(t))
    vratio = (alnum/L) if L>0 else 0.0
    sratio = (sym/L)   if L>0 else 1.0
    if L < OCR_MIN_LEN:              return t, False, {"reason":"too_short"}
    if _re_repeat.match(t):          return t, False, {"reason":"repeated_char"}
    if alnum < OCR_MIN_ALNUM:        return t, False, {"reason":"few_alnum"}
    if vratio < OCR_MIN_VALID_RATIO: return t, False, {"reason":"low_valid_ratio"}
    if sratio > OCR_MAX_SYMBOL_RATIO:return t, False, {"reason":"high_symbol_ratio"}
    return t, True, {}

@dataclass
class OCRWord:
    text: str
    bbox: Tuple[int,int,int,int]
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
        if conf < float(getattr(C, "OCR_MIN_WORD_CONF", 0.65)): continue
        x,y,w,h = d["left"][i], d["top"][i], d["width"][i], d["height"][i]
        if w<=1 or h<=1: continue
        if s != 1.0:
            x=int(round(x/s)); y=int(round(y/s)); w=int(round(w/s)); h=int(round(h/s))
        out.append(OCRWord(txt, (x,y,x+w,y+h), conf))
    return out

def _bbox_union(boxes: List[Tuple[int,int,int,int]]) -> Tuple[int,int,int,int]:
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

def _group_lines_to_blocks(lines: List[List[OCRWord]]) -> List[Tuple[Tuple[int,int,int,int], str, List[OCRWord]]]:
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
    if PARA_MIN_LINES>1:
        blocks=[b for b in blocks if len(set([id(l) for l in _group_words_to_lines(b[2])]))>=PARA_MIN_LINES]
    return blocks

def _clip_box(b: Tuple[int,int,int,int], W:int, H:int)->Tuple[int,int,int,int]:
    x1,y1,x2,y2=b
    return (max(0,min(x1,W-1)), max(0,min(y1,H-1)), max(0,min(x2,W-1)), max(0,min(y2,H-1)))

def _expand_box(b: Tuple[int,int,int,int], pad:int, W:int, H:int)->Tuple[int,int,int,int]:
    x1,y1,x2,y2=b
    return _clip_box((x1-pad, y1-pad, x2+pad, y2+pad), W, H)

def _percentile(a: np.ndarray, p: float) -> float:
    return float(np.percentile(a.reshape(-1), p))

# ---------- 1) Edge-snap ----------
def _edge_snap_container(rgb: np.ndarray, text_bb: Tuple[int,int,int,int]) -> Optional[Tuple[int,int,int,int]]:
    H,W = rgb.shape[:2]
    tx1,ty1,tx2,ty2 = text_bb
    th = max(1, ty2-ty1)
    pad = int(round(float(VIS_SEARCH_PAD_FACTOR) * th))
    sx1,sy1,sx2,sy2 = _expand_box(text_bb, pad, W, H)
    roi = rgb[sy1:sy2, sx1:sx2, :]
    if roi.size == 0: return None

    gray = cv2.cvtColor(roi, cv2.COLOR_RGB2GRAY)
    gx = cv2.Sobel(gray, cv2.CV_32F, 1, 0, ksize=3)
    gy = cv2.Sobel(gray, cv2.CV_32F, 0, 1, ksize=3)
    mag = cv2.magnitude(gx, gy)

    low = _percentile(mag, float(EDGE_PCTL_LOW))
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
            if run >= EDGE_MIN_RUN:
                best = xi; break
        return best
    def walk_right(x):
        run = 0; best = edge.shape[1]-1
        for xi in range(x, edge.shape[1]):
            col = edge[y1:y2, xi:xi+1]
            val = int(np.count_nonzero(col) > 0)
            run = run + 1 if val else 0
            if run >= EDGE_MIN_RUN:
                best = xi; break
        return best
    def walk_up(y):
        run = 0; best = 0
        for yi in range(y, -1, -1):
            row = edge[yi:yi+1, x1:x2]
            val = int(np.count_nonzero(row) > 0)
            run = run + 1 if val else 0
            if run >= EDGE_MIN_RUN:
                best = yi; break
        return best
    def walk_down(y):
        run = 0; best = edge.shape[0]-1
        for yi in range(y, edge.shape[0]):
            row = edge[yi:yi+1, x1:x2]
            val = int(np.count_nonzero(row) > 0)
            run = run + 1 if val else 0
            if run >= EDGE_MIN_RUN:
                best = yi; break
        return best

    ex1 = walk_left(x1)
    ex2 = walk_right(x2)
    ey1 = walk_up(y1)
    ey2 = walk_down(y2)

    X1, Y1, X2, Y2 = ex1+sx1, ey1+sy1, ex2+sx1, ey2+sy1
    if X2<=X1 or Y2<=Y1: return None
    return (X1,Y1,X2,Y2)

# ---------- 2) MSER local (FIX: compatibilidad) ----------
def _create_mser(delta:int, min_area:int, max_area:int, max_variation:float):
    """
    Crea un MSER compatible con distintas versiones de OpenCV:
    - Preferimos llamada POSICIONAL (delta, min_area, max_area).
    - Si no acepta posicionales, creamos vacío y seteamos con setters.
    """
    try:
        # OpenCV 3.x/4.x suele aceptar esta forma posicional
        m = cv2.MSER_create(int(delta), int(min_area), int(max_area))
    except TypeError:
        # Fallback: constructor sin args + setters (según disponibilidad)
        m = cv2.MSER_create()
        if hasattr(m, "setDelta"):         m.setDelta(int(delta))
        if hasattr(m, "setMinArea"):       m.setMinArea(int(min_area))
        if hasattr(m, "setMaxArea"):       m.setMaxArea(int(max_area))
        if hasattr(m, "setMaxVariation"):  m.setMaxVariation(float(max_variation))
    else:
        # Intentar ajustar maxVariation si existe setter
        if hasattr(m, "setMaxVariation"):
            m.setMaxVariation(float(max_variation))
    return m

def _mser_container(rgb: np.ndarray, text_bb: Tuple[int,int,int,int]) -> Optional[Tuple[int,int,int,int]]:
    H,W = rgb.shape[:2]
    tx1,ty1,tx2,ty2 = text_bb
    th = max(1, ty2-ty1)
    pad = int(round(float(VIS_SEARCH_PAD_FACTOR) * th))
    sx1,sy1,sx2,sy2 = _expand_box(text_bb, pad, W, H)
    roi = rgb[sy1:sy2, sx1:sx2, :]
    if roi.size == 0: return None

    hsv = cv2.cvtColor(roi, cv2.COLOR_RGB2HSV)
    V = hsv[...,2]

    # >>>>>>>>>> FIX AQUI: nada de kwargs con guion bajo <<<<<<<<<<
    mser = _create_mser(
        delta=int(MSER_DELTA),
        min_area=int(MSER_MIN_AREA),
        max_area=int(MSER_MAX_AREA),
        max_variation=float(MSER_MAX_VARIATION),
    )

    try:
        regions, _ = mser.detectRegions(V)
    except Exception:
        # En algunos builds detectRegions trabaja mejor con imagen 8U3; probamos con ROI en gris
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
        if cover < float(VIS_RECT_MIN_TEXT_COVER): continue
        patch = rgb[Y1:Y2, X1:X2, :]
        if patch.size == 0: continue
        v_std = float(np.std(cv2.cvtColor(patch, cv2.COLOR_RGB2HSV)[...,2]))
        if v_std > float(VIS_RECT_MAX_INNER_STD): continue
        tight = textA/float(bA)
        homo  = max(0.0, 1.0 - v_std/(VIS_RECT_MAX_INNER_STD+1e-6))
        score = 1.2*tight + 0.8*homo
        if score > best_score:
            best_score = score; best = (X1,Y1,X2,Y2)
    return best

def _box_union(a: Tuple[int,int,int,int], b: Tuple[int,int,int,int]) -> Tuple[int,int,int,int]:
    ax1,ay1,ax2,ay2=a; bx1,by1,bx2,by2=b
    return (min(ax1,bx1), min(ay1,by1), max(ax2,bx2), max(ay2,by2))

def _accept_container(candidate: Tuple[int,int,int,int],
                      text_bb: Tuple[int,int,int,int],
                      frame_wh: Tuple[int,int]) -> bool:
    W,H = frame_wh
    x1,y1,x2,y2 = candidate
    tx1,ty1,tx2,ty2 = text_bb
    bw,bh = max(1,x2-x1), max(1,y2-y1)
    tw,th = max(1,tx2-tx1), max(1,ty2-ty1)
    bA = bw*bh; tA = tw*th; fA = W*H
    if (bA/float(tA)) > float(CONTAINER_MAX_AREA_X_TEXT):   return False
    if (bA/float(fA)) > float(CONTAINER_MAX_AREA_FRAC):     return False
    ar = max(bw/bh, bh/bw)
    if ar > float(CONTAINER_MAX_ASPECT_RATIO):              return False
    ix1,iy1 = max(x1,tx1), max(y1,ty1)
    ix2,iy2 = min(x2,tx2), min(y2,ty2)
    cover = (max(0,ix2-ix1)*max(0,iy2-iy1)) / float(tw*th)
    return cover >= 0.90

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
        self._downscale = float(DOWNSCALE_FOR_DETECT)
        try: configure_tesseract(strict=True)
        except Exception as e: self.error.emit(f"Error configurando Tesseract: {e}")

    @pyqtSlot()  
    def pause(self):  self._run=False; self._wake.clear()
    @pyqtSlot()  
    def resume(self): self._run=True;  self._wake.set()
    @pyqtSlot(int) 
    def update_interval(self, ms:int): self._interval_ms = max(80, min(2000, int(ms)))
    @pyqtSlot()  
    def request_stop(self): self._stop=True; self._run=False; self._wake.set()

    def _grab(self) -> tuple[Image.Image, np.ndarray]:
        if self._sct is None: self._sct = mss.mss()
        mons = getattr(self._sct, 'monitors', []) or []
        idx = 1 if (isinstance(mons, list) and len(mons)>1) else 0
        region = mons[idx] if mons else None
        if region is None: raise RuntimeError('MSS no encontró monitores')
        bgra = np.array(self._sct.grab(region), dtype=np.uint8)
        bgr  = bgra[:,:,:3]; rgb = bgr[:,:,::-1].copy()
        return Image.fromarray(rgb, "RGB"), rgb

    def _crop(self, rgb: np.ndarray, b) -> np.ndarray:
        x1,y1,x2,y2 = b
        H,W = rgb.shape[:2]
        x1=max(0,min(x1,W-1)); x2=max(0,min(x2,W-1))
        y1=max(0,min(y1,H-1)); y2=max(0,min(y2,H-1))
        if x2<=x1 or y2<=y1: return np.zeros((0,0,3), dtype=np.uint8)
        return rgb[y1:y2, x1:x2, :]

    def _to_tensor(self, rgb: np.ndarray) -> torch.Tensor:
        res = cv2.resize(rgb, (IMAGE_CROP_SIZE, IMAGE_CROP_SIZE), interpolation=cv2.INTER_LINEAR)
        return torch.from_numpy(res).permute(2,0,1).float()/255.0

    def _classify(self, crops: List[torch.Tensor], texts: List[str]):
        dev = DEVICE if (str(DEVICE).startswith("cuda") and self._use_amp) else torch.device("cpu")
        X = torch.stack(crops,0).to(dev, non_blocking=False)
        with torch.inference_mode():
            try:
                with torch.autocast("cuda", enabled=(dev.type=="cuda" and self._use_amp)):
                    logits = self._model.mm_infer(X, texts, device=dev)
            except Exception:
                dev = torch.device("cpu"); X = X.to(dev)
                logits = self._model.mm_infer(X, texts, device=dev); self._use_amp=False
            probs = torch.softmax(logits, dim=-1)
            cls   = probs.argmax(dim=-1).tolist()
            sc    = probs.max(dim=-1).values.tolist()
        return cls, sc

    def _proposals(self, rgb: np.ndarray) -> List[Tuple[Tuple[int,int,int,int], str]]:
        H, W = rgb.shape[:2]
        data = ocr_full_words(rgb)
        words = _extract_words(data)
        if not words:
            return []
        lines  = _group_words_to_lines(words)
        blocks = _group_lines_to_blocks(lines)
        results=[]

        for bb, txt, ws in blocks:
            t_clean, ok, _ = clean_text(txt)
            if not (ALLOW_NO_TEXT or ok):
                continue

            x1,y1,x2,y2 = bb
            base = (max(0, x1-CONTAINER_MIN_PADDING_PX),
                    max(0, y1-CONTAINER_MIN_PADDING_PX),
                    min(W-1, x2+CONTAINER_MIN_PADDING_PX),
                    min(H-1, y2+CONTAINER_MIN_PADDING_PX))

            c1 = _edge_snap_container(rgb, bb)
            c2 = _mser_container(rgb, bb)

            final_box = base
            if c1 is not None and c2 is not None:
                if iou(c1, c2) >= float(VIS_CONSENSUS_IOU):
                    uni = _box_union(c1, c2)
                    if _accept_container(uni, bb, (W,H)):
                        final_box = uni

            results.append((final_box, t_clean))

        if DEBUG_OCR_PRINTS:
            print(f"[live] palabras:{len(words)} líneas:{len(lines)} bloques:{len(blocks)} → props:{len(results)}")
        return results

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
                props = self._proposals(rgb)
                t_props = (time.perf_counter()-t2)*1000.0

                if not props:
                    elapsed = (time.perf_counter()-t_all)*1000.0
                    if self._perf:
                        data={'elapsed_ms':round(elapsed,3),
                              'steps_ms':{'props':round(t_props,3)},
                              'counts':{'rois_total':0,'final':0}}
                        if mon is not None: mon.stop(); data['resources']=mon.summary()
                        PerfLogger.log_event('live_iteration', data, extra={'mode':'LIVE','empty':True})
                    self.result_ready.emit({'result':(pil, []), 'elapsed':int(elapsed)})
                    time.sleep(self._interval_ms/1000.0); continue

                keep_boxes=[b for b,_ in props]
                keep_texts=[t for _,t in props]
                crops=[self._to_tensor(self._crop(rgb,b)) for b in keep_boxes]
                t3 = time.perf_counter()
                cls_ids, mm_probs = self._classify(crops, keep_texts)
                t_cls = (time.perf_counter()-t3)*1000.0

                scores=[float(p)*float(MM_SCORE_WEIGHT) if MM_SCORE_WEIGHT>0 else 1.0 for p in mm_probs]
                keep_idx = nms(keep_boxes, scores, iou_thr=float(NMS_IOU), alpha=0.0)
                final=[(keep_boxes[i], LABELS.get(int(cls_ids[i]), f"{cls_ids[i]}"),
                        float(mm_probs[i]), keep_texts[i]) for i in keep_idx]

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
