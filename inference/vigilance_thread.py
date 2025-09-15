# vigilance_thread.py
# -*- coding: utf-8 -*-
"""
LIVE: OCR→BLOQUES (texto manda) + CONTEXTO VISUAL PROPIO
========================================================
- Las REGIONES BASE se generan SOLO desde OCR (palabras→líneas→bloques).
- Para cada bloque textual buscamos un CONTENEDOR VISUAL alrededor:
    * Rectángulo/rounded-rect con fondo relativamente homogéneo (botón, etiqueta, banner).
    * Borde marcado (gradiente alto en el perímetro) y el bloque está contenido dentro.
    * Tamaño/aspecto razonable respecto al texto y al frame.
- Si encontramos contenedor convincente → usamos SU caja completa (el visual se “nota”).
  Si no → nos quedamos con la caja textual (texto manda, sin deformaciones).
- Sin Canny y sin CC globales (usamos gradiente morfológico + contornos locales).
- NMS NEUTRO respecto a tamaño.
"""

from __future__ import annotations
import threading, time, re, unicodedata
from dataclasses import dataclass
from typing import List, Tuple, Optional, Any, Dict

import cv2
import numpy as np
import torch
import mss
from PIL import Image
from PyQt6.QtCore import QThread, pyqtSignal, pyqtSlot
import pytesseract

# ---------- Integraciones opcionales ----------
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

# =========================
# constants
# =========================
from config import constants as C

DEVICE                    = C.DEVICE
LABELS                    = C.LABELS
ALLOW_NO_TEXT             = C.ALLOW_NO_TEXT            # debe ser False: sin OCR válido → fuera
TESSERACT_TIMEOUT_PER_ROI = C.TESSERACT_TIMEOUT_PER_ROI
DOWNSCALE_FOR_DETECT      = C.DOWNSCALE_FOR_DETECT
NMS_IOU                   = C.NMS_IOU
IMAGE_CROP_SIZE           = C.IMAGE_CROP_SIZE
TESSERACT_LANGS           = C.TESSERACT_LANGS
TESSERACT_OEM             = C.TESSERACT_OEM
TESSERACT_PSM             = C.TESSERACT_PSM
OCR_DPI                   = C.OCR_DPI

# OCR / validación
OCR_MIN_ALNUM            = C.OCR_MIN_ALNUM_CHARS
OCR_MIN_VALID_RATIO      = C.OCR_MIN_VALID_RATIO
OCR_MAX_SYMBOL_RATIO     = C.OCR_MAX_SYMBOL_RATIO
OCR_MIN_LEN              = C.OCR_MIN_LENGTH
OCR_MAX_CHARS            = C.MAX_TEXT_CHARS_PER_ROI
OCR_UPSCALE_MIN_DIM      = C.OCR_UPSCALE_MIN_DIM
DEBUG_OCR_PRINTS         = getattr(C, "DEBUG_OCR_PRINTS", False)
MAX_ROIS_PER_FRAME       = C.MAX_DETECTIONS
SIMPLE_LEXICON_CHECK     = getattr(C, "SIMPLE_LEXICON_CHECK", False)

# NMS neutral tamaño
MM_SCORE_WEIGHT          = getattr(C, "MM_SCORE_WEIGHT", 1.0)
OCR_MIN_WORD_CONF        = getattr(C, "OCR_MIN_WORD_CONF", 0.65)

# Texto → líneas → bloques (solo texto)
LINE_MAX_HGAP_FACTOR     = getattr(C, "LINE_MAX_HGAP_FACTOR", 0.8)
LINE_MAX_VCENTER_DELTA   = getattr(C, "LINE_MAX_VCENTER_DELTA", 0.6)
PARA_MAX_VGAP_FACTOR     = getattr(C, "PARA_MAX_VGAP_FACTOR", 1.2)
PARA_MIN_LINES           = getattr(C, "PARA_MIN_LINES", 1)

# Padding textual y límites “anti-absurdo”
CONTAINER_MIN_PADDING_PX   = getattr(C, "CONTAINER_MIN_PADDING_PX", 4)
CONTAINER_MAX_AREA_FRAC    = getattr(C, "CONTAINER_MAX_AREA_FRAC", 0.28)
CONTAINER_MAX_ASPECT_RATIO = getattr(C, "CONTAINER_MAX_ASPECT_RATIO", 14.0)  # permitimos banners alargados
CONTAINER_MAX_AREA_X_TEXT  = getattr(C, "CONTAINER_MAX_AREA_X_TEXT", 24.0)

# === NUEVO === Búsqueda de contenedor visual (local, sin Canny)
VIS_SEARCH_PAD_FACTOR      = getattr(C, "VIS_SEARCH_PAD_FACTOR", 2.2)  # ventana alrededor del texto = pad * altura_texto
VIS_RECT_MIN_TEXT_COVER    = getattr(C, "VIS_RECT_MIN_TEXT_COVER", 0.80) # el contenedor debe cubrir ≥80% del bbox de texto
VIS_RECT_MAX_AREA_X_TEXT   = getattr(C, "VIS_RECT_MAX_AREA_X_TEXT", 20.0) # contenedor ≤20x área texto
VIS_RECT_MAX_FRAME_FRAC    = getattr(C, "VIS_RECT_MAX_FRAME_FRAC", 0.38)  # ≤38% del frame
VIS_RECT_MIN_BORDER_GRAD   = getattr(C, "VIS_RECT_MIN_BORDER_GRAD", 16.0) # contraste mínimo en el borde (gradiente)
VIS_RECT_MAX_INNER_STD     = getattr(C, "VIS_RECT_MAX_INNER_STD", 22.0)   # homogeneidad (std V HSV) dentro del contenedor
VIS_RECT_APPROX_TOL        = getattr(C, "VIS_RECT_APPROX_TOL", 0.04)      # tolerancia de approxPolyDP relativa al perímetro
VIS_MIN_ROUNDNESS_RELAX    = getattr(C, "VIS_MIN_ROUNDNESS_RELAX", 0.05)   # admite esquinas redondeadas leves

# =========================
# utilidades geométricas / NMS
# =========================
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
    """NMS NEUTRO respecto a tamaño (alpha=0.0)."""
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

# =========================
# OCR helpers
# =========================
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

# -------------------------
# Limpieza + validación OCR
# -------------------------
_re_alnum   = re.compile(r"[A-Za-z0-9]")
_re_symbol  = re.compile(r"[^A-Za-z0-9\s]")
_re_repeat  = re.compile(r"^(.)\1{3,}$")
_re_spaces  = re.compile(r"\s+")

def _norm(text: str) -> str:
    t = unicodedata.normalize("NFC", text or "")
    t = t.replace("\x0c","")
    t = _re_spaces.sub(" ", t).strip()
    return t

def _lex_ok(tokens: List[str]) -> bool:
    if not SIMPLE_LEXICON_CHECK: return True
    COMMON_WORDS = {
        "de","la","que","el","en","y","a","los","del","se","las","por","un","para","con","no",
        "una","su","al","lo","como","más","pero","sus","le","ya","o","este","sí","porque","esta",
        "entre","cuando","muy","sin","sobre","también","me","hasta","hay","donde","quien","desde",
        "todo","nos","durante","todos","uno","les","ni","contra","otros","ese","eso","ante","ellos",
        "e","esto","mí","antes","algunos","qué","unos","yo","otro","otras","otra","él","tanto",
        "the","be","to","of","and","a","in","that","have","i","it","for","not","on","with","he","as",
        "you","do","at","this","but","his","by","from","they","we","say","her","she","or","an","will",
        "my","one","all","would","there","their"
    }
    return any(tok.lower() in COMMON_WORDS for tok in tokens)

def clean_text(text: str) -> tuple[str,bool,dict]:
    t = _norm(text)
    if len(t) > OCR_MAX_CHARS: t = t[:OCR_MAX_CHARS]
    L=len(t); alnum=len(_re_alnum.findall(t)); sym=len(_re_symbol.findall(t))
    vratio = (alnum/L) if L>0 else 0.0
    sratio = (sym/L)   if L>0 else 1.0
    toks = [w for w in re.split(r"[^\w]+", t) if w]

    if L < OCR_MIN_LEN:              return t, False, {"reason":"too_short"}
    if _re_repeat.match(t):          return t, False, {"reason":"repeated_char"}
    if alnum < OCR_MIN_ALNUM:        return t, False, {"reason":"few_alnum"}
    if vratio < OCR_MIN_VALID_RATIO: return t, False, {"reason":"low_valid_ratio"}
    if sratio > OCR_MAX_SYMBOL_RATIO:return t, False, {"reason":"high_symbol_ratio"}
    if not _lex_ok(toks):            return t, False, {"reason":"lexicon_fail"}
    return t, True, {}

# =========================
# Estructuras OCR
# =========================
@dataclass
class OCRWord:
    text: str
    bbox: Tuple[int,int,int,int]  # x1,y1,x2,y2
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
        if conf < float(OCR_MIN_WORD_CONF): continue
        x,y,w,h = d["left"][i], d["top"][i], d["width"][i], d["height"][i]
        if w<=1 or h<=1: continue
        if s != 1.0:
            x=int(round(x/s)); y=int(round(y/s)); w=int(round(w/s)); h=int(round(h/s))
        out.append(OCRWord(txt, (x,y,x+w,y+h), conf))
    return out

# =========================
# Agrupado SOLO con texto: palabras → líneas → bloques
# =========================
def _bbox_union(boxes: List[Tuple[int,int,int,int]]) -> Tuple[int,int,int,int]:
    xs1, ys1, xs2, ys2 = zip(*boxes)
    return (min(xs1), min(ys1), max(xs2), max(ys2))

def _group_words_to_lines(words: List[OCRWord]) -> List[List[OCRWord]]:
    """Une palabras en LÍNEAS usando sólo geometría de palabras (texto manda)."""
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
    """Agrupa LÍNEAS próximas en BLOQUES (frases/párrafos) sólo con texto."""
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

# =========================
# Visual: búsqueda de contenedor alrededor del texto (sin Canny)
# =========================
def _clip_box(b: Tuple[int,int,int,int], W:int, H:int)->Tuple[int,int,int,int]:
    x1,y1,x2,y2=b
    return (max(0,min(x1,W-1)), max(0,min(y1,H-1)), max(0,min(x2,W-1)), max(0,min(y2,H-1)))

def _expand_box(b: Tuple[int,int,int,int], pad:int, W:int, H:int)->Tuple[int,int,int,int]:
    x1,y1,x2,y2=b
    return _clip_box((x1-pad, y1-pad, x2+pad, y2+pad), W, H)

def _rect_border_grad(gray: np.ndarray, rect: Tuple[int,int,int,int]) -> float:
    """Contraste medio en el borde usando gradiente (sin Canny)."""
    x1,y1,x2,y2 = rect
    if x2<=x1 or y2<=y1: return 0.0
    gx = cv2.Sobel(gray, cv2.CV_32F, 1, 0, ksize=3)
    gy = cv2.Sobel(gray, cv2.CV_32F, 0, 1, ksize=3)
    mag = cv2.magnitude(gx, gy)
    # muestreamos un “marco” de 2px alrededor
    b = 2
    top    = mag[max(0,y1-b):max(0,y1), max(0,x1):min(mag.shape[1],x2)]
    bottom = mag[min(mag.shape[0],y2):min(mag.shape[0],y2+b), max(0,x1):min(mag.shape[1],x2)]
    left   = mag[max(0,y1):min(mag.shape[0],y2), max(0,x1-b):max(0,x1)]
    right  = mag[max(0,y1):min(mag.shape[0],y2), min(mag.shape[1],x2):min(mag.shape[1],x2+b)]
    strips = [top,bottom,left,right]
    vals = [float(np.mean(s)) for s in strips if s.size>0]
    return float(np.mean(vals)) if vals else 0.0

def _inner_homogeneity(rgb: np.ndarray, rect: Tuple[int,int,int,int]) -> float:
    """Std del canal V (HSV) como medida de homogeneidad interna (↓ mejor)."""
    x1,y1,x2,y2 = rect
    patch = rgb[y1:y2, x1:x2, :]
    if patch.size==0: return 1e9
    hsv = cv2.cvtColor(patch, cv2.COLOR_RGB2HSV)
    v = hsv[...,2]
    if min(v.shape[:2])>40:
        v = cv2.GaussianBlur(v, (5,5), 0)
    return float(np.std(v))

def _looks_rect_like(cnt: np.ndarray, tol: float, roundness_relax: float) -> Optional[Tuple[int,int,int,int]]:
    """Aproxima a polígono; aceptamos 4 vértices o >4 con esquinas suavemente redondeadas."""
    peri = cv2.arcLength(cnt, True)
    approx = cv2.approxPolyDP(cnt, tol*peri, True)
    if len(approx) < 4: 
        return None
    x,y,w,h = cv2.boundingRect(approx)
    # Si tiene 4-8 vértices y el bbox no es degenerado, lo aceptamos.
    if len(approx) <= 8:
        # chequeo de redondez: área del contorno vs bbox
        cnt_area = cv2.contourArea(cnt)
        if cnt_area <= 0: return None
        bbox_area = w*h
        fill = cnt_area/float(bbox_area+1e-6)
        if fill < (0.55 - roundness_relax):  # demasiado “hueco”
            return None
        return (x, y, x+w, y+h)
    return None

def _find_visual_container_around(rgb: np.ndarray,
                                  text_bb: Tuple[int,int,int,int]) -> Optional[Tuple[int,int,int,int]]:
    """
    Busca, en una ventana local alrededor de text_bb, contornos rectangulares/rounded
    que:
      - contengan el texto, cubriendo >= VIS_RECT_MIN_TEXT_COVER de su área
      - tengan fondo relativamente homogéneo
      - tengan borde con gradiente medio suficiente
      - cumplan límites de tamaño/aspecto respecto al texto y frame
    Devuelve el BBOX del contenedor si se encuentra; si no, None.
    """
    H,W = rgb.shape[:2]
    tx1,ty1,tx2,ty2 = text_bb
    tw,th = max(1,tx2-tx1), max(1,ty2-ty1)
    pad = int(round(float(VIS_SEARCH_PAD_FACTOR) * th))
    sx1,sy1,sx2,sy2 = _expand_box(text_bb, pad, W, H)
    region = rgb[sy1:sy2, sx1:sx2, :]
    if region.size==0: return None

    # Preprocesado: suavizado ligero y gradiente morfológico (sin Canny)
    gray = cv2.cvtColor(region, cv2.COLOR_RGB2GRAY)
    gray_blur = cv2.GaussianBlur(gray, (5,5), 0)
    # Gradiente morfológico para realzar bordes de UI (rects/round rects)
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3,3))
    morph_grad = cv2.morphologyEx(gray_blur, cv2.MORPH_GRADIENT, kernel)

    # Binarización adaptativa + cierres para consolidar bordes
    thr = cv2.adaptiveThreshold((morph_grad*3).astype(np.uint8), 255,
                                cv2.ADAPTIVE_THRESH_MEAN_C, cv2.THRESH_BINARY, 21, -2)
    thr = cv2.morphologyEx(thr, cv2.MORPH_CLOSE, kernel, iterations=2)

    # Contornos candidatos
    cnts, _ = cv2.findContours(thr, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    if not cnts: return None

    # Normalizamos coords a frame
    best=None; best_score=-1.0
    textA = tw*th; frameA = W*H
    for c in cnts:
        rect = _looks_rect_like(c, float(VIS_RECT_APPROX_TOL), float(VIS_MIN_ROUNDNESS_RELAX))
        if rect is None: 
            continue
        x1,y1,x2,y2 = rect
        # lleva a sistema global
        X1, Y1, X2, Y2 = x1+sx1, y1+sy1, x2+sx1, y2+sy1
        bw, bh = max(1,X2-X1), max(1,Y2-Y1)
        bA = bw*bh
        # límites duros de tamaño
        if (bA/textA) > float(VIS_RECT_MAX_AREA_X_TEXT): continue
        if (bA/float(frameA)) > float(VIS_RECT_MAX_FRAME_FRAC): continue
        # el contenedor debe cubrir el texto decentemente
        ix1,iy1 = max(X1,tx1), max(Y1,ty1)
        ix2,iy2 = min(X2,tx2), min(Y2,ty2)
        inter = max(0,ix2-ix1)*max(0,iy2-iy1)
        cover = inter/float(textA)
        if cover < float(VIS_RECT_MIN_TEXT_COVER): continue
        # homogeneidad interior
        inner_std = _inner_homogeneity(rgb, (X1,Y1,X2,Y2))
        if inner_std > float(VIS_RECT_MAX_INNER_STD): 
            continue
        # borde con contraste
        border_grad = _rect_border_grad(gray_blur, (x1,y1,x2,y2))
        if border_grad < float(VIS_RECT_MIN_BORDER_GRAD): 
            continue
        # scoring: preferimos que se ajuste “justo” al texto y sea homogéneo
        tightness = textA/float(bA)            # cuanto más cerca de 1 mejor
        homo     = max(0.0, 1.0 - inner_std/float(VIS_RECT_MAX_INNER_STD+1e-6))
        score = 1.2*tightness + 0.6*homo + 0.2*(border_grad/50.0)
        if score > best_score:
            best_score=score; best=(X1,Y1,X2,Y2)
    return best

# =========================
# Hilo principal
# =========================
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

    # -------- Captura --------
    def _grab(self) -> tuple[Image.Image, np.ndarray]:
        if self._sct is None: self._sct = mss.mss()
        mons = getattr(self._sct, 'monitors', []) or []
        idx = 1 if (isinstance(mons, list) and len(mons)>1) else 0
        region = mons[idx] if mons else None
        if region is None: raise RuntimeError('MSS no encontró monitores')
        bgra = np.array(self._sct.grab(region), dtype=np.uint8)
        bgr  = bgra[:,:,:3]; rgb = bgr[:,:,::-1].copy()
        return Image.fromarray(rgb, "RGB"), rgb

    # -------- NMS helpers --------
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

    # -------- Propuestas: BLOQUES texto + contenedor visual local --------
    def _proposals(self, rgb: np.ndarray) -> List[Tuple[Tuple[int,int,int,int], str]]:
        H, W = rgb.shape[:2]

        # 1) OCR → palabras
        data = ocr_full_words(rgb)
        words = _extract_words(data)
        if not words:
            return []

        # 2) Texto manda: líneas → bloques
        lines  = _group_words_to_lines(words)
        blocks = _group_lines_to_blocks(lines)  # [(bb, txt, words)]

        results=[]
        for bb, txt, ws in blocks:
            t_clean, ok, _ = clean_text(txt)
            if not (ALLOW_NO_TEXT or ok):  # sin OCR válido → fuera
                continue

            # base textual + padding mínimo
            x1,y1,x2,y2 = bb
            base = (max(0, x1-CONTAINER_MIN_PADDING_PX),
                    max(0, y1-CONTAINER_MIN_PADDING_PX),
                    min(W-1, x2+CONTAINER_MIN_PADDING_PX),
                    min(H-1, y2+CONTAINER_MIN_PADDING_PX))

            # 3) Buscar CONTENEDOR VISUAL alrededor (se “nota” si aparece)
            vis_rect = _find_visual_container_around(rgb, bb)

            cand = base
            if vis_rect is not None:
                # validar límites globales (anti-absurdo)
                bw,bh = max(1,vis_rect[2]-vis_rect[0]), max(1,vis_rect[3]-vis_rect[1])
                bA = bw*bh; tA = max(1,(x2-x1)*(y2-y1)); fA=W*H
                ar = max(bw/bh, bh/bw)
                if (bA/tA) <= float(CONTAINER_MAX_AREA_X_TEXT) and \
                   (bA/float(fA)) <= float(CONTAINER_MAX_AREA_FRAC) and \
                   ar <= float(CONTAINER_MAX_ASPECT_RATIO):
                    cand = vis_rect  # ¡usamos el contenedor visual completo!
            results.append((cand, t_clean))

        if DEBUG_OCR_PRINTS:
            print(f"[live] palabras:{len(words)} líneas:{len(lines)} bloques:{len(blocks)} → props:{len(results)}")
        return results

    # -------- Bucle principal --------
    def run(self):
        while not self._stop:
            if not self._run:
                time.sleep(0.02); continue

            mon = ResourceMonitor(device=str(DEVICE)) if self._perf else None
            if mon is not None: mon.start()
            t_all = time.perf_counter()
            try:
                pil, rgb = self._grab()

                # Propuestas: texto + contenedor visual local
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

                # Clasificación multimodal (sin sesgos de tamaño)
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
