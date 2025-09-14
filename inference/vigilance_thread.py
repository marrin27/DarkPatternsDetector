# vigilance_thread.py
# -*- coding: utf-8 -*-
"""
LIVE OCR→BLOQUES con refinado visual (texto manda)

- Las REGIONES BASE se generan SOLO desde OCR (palabras → líneas → bloques).
- El componente VISUAL se usa para dar CONTEXTO: para cada bloque textual,
  si existe una caja del detector (guía) compatible, el contenedor final es
  la INTERSECCIÓN entre (bloque + padding) y esa guía, SI la intersección
  conserva ≥ 70% del área del bloque de texto (para no destruir el contenido).
  Si no, se usa el bloque textual (texto manda).

- SIN Canny, SIN CC, SIN agrupar a nivel de página (evita elongaciones).
- NMS neutro respecto a tamaño (alpha=0.0) y sin depender de longitud del texto.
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
ALLOW_NO_TEXT             = C.ALLOW_NO_TEXT            # debe ser False para "sin OCR → fuera"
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

# Contenedor / anti-elongación (duros para cajas absurdas)
CONTAINER_MIN_PADDING_PX = getattr(C, "CONTAINER_MIN_PADDING_PX", 4)
CONTAINER_MAX_AREA_FRAC  = getattr(C, "CONTAINER_MAX_AREA_FRAC", 0.22)
CONTAINER_MAX_ASPECT_RATIO = getattr(C, "CONTAINER_MAX_ASPECT_RATIO", 3.0)
CONTAINER_MAX_AREA_X_TEXT  = getattr(C, "CONTAINER_MAX_AREA_X_TEXT", 3.2)

# Multimodal (score neutro por tamaño)
MM_SCORE_WEIGHT        = getattr(C, "MM_SCORE_WEIGHT", 1.0)   # peso prob. clasificador (0..1); 0 => score constante
OCR_MIN_WORD_CONF      = getattr(C, "OCR_MIN_WORD_CONF", 0.65)

# OCR→BLOQUES (solo texto)
# thresholds robustos en px relativos al alto medio de palabras
LINE_MAX_HGAP_FACTOR     = getattr(C, "LINE_MAX_HGAP_FACTOR", 0.8)  # gap horiz máx entre palabras en la MISMA línea
LINE_MAX_VCENTER_DELTA   = getattr(C, "LINE_MAX_VCENTER_DELTA", 0.6) # tolerancia de alineación vertical (en múltiplos del alto medio)
PARA_MAX_VGAP_FACTOR     = getattr(C, "PARA_MAX_VGAP_FACTOR", 1.2)   # gap vertical máx entre líneas para unir en párrafo
PARA_MIN_LINES           = getattr(C, "PARA_MIN_LINES", 1)           # 1==frase; 2+==párrafo

# Visual refine (sin imponerse)
VIS_INTERSECTION_MIN_COVER = getattr(C, "VIS_INTERSECTION_MIN_COVER", 0.70)  # ≥70% área del bloque debe permanecer tras intersección
# =========================
# Utilidades geométricas / NMS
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
    """
    NMS NEUTRO respecto a tamaño (alpha=0.0 => no dividir por área).
    """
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
            ix2,iy2 = min(bx2,ax2), min(by2,ay2)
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
        if conf_raw < 0:  # sin confianza
            continue
        conf = min(max(conf_raw/100.0, 0.0), 1.0)
        if conf < float(OCR_MIN_WORD_CONF):
            continue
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
    """
    Une palabras en LÍNEAS usando solo geometría de palabras (texto manda).
    Criterios:
      - Orden por y,x.
      - Misma línea si |vcenter_i - vcenter_j| <= LINE_MAX_VCENTER_DELTA * h_med
        y gap_horizontal <= LINE_MAX_HGAP_FACTOR * h_med.
    """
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
    """
    Agrupa LÍNEAS próximas en BLOQUES (frases/párrafos) sólo con texto.
    Criterios:
      - Gap vertical entre cajas de línea <= PARA_MAX_VGAP_FACTOR * h_med_global
      - Solape horizontal entre líneas > 0 (mínimo)
      - Se concatenan textos de líneas con espacio.
    """
    if not lines: return []
    # cajas de línea:
    line_boxes = []
    line_texts = []
    for line in lines:
        bxs = [w.bbox for w in line]
        bb  = _bbox_union(bxs)
        txt = " ".join(w.text for w in sorted(line, key=lambda w: w.bbox[0]))
        line_boxes.append(bb); line_texts.append(txt)

    hs = [b[3]-b[1] for b in line_boxes]
    h_med = max(1.0, float(np.median(hs)))
    max_vgap = float(PARA_MAX_VGAP_FACTOR)*h_med

    def horiz_overlap(b1,b2):
        x1=max(b1[0],b2[0]); x2=min(b1[2],b2[2]); return max(0, x2-x1)

    blocks=[]
    cur_idxs=[0]
    for i in range(1, len(line_boxes)):
        prev = line_boxes[cur_idxs[-1]]
        this = line_boxes[i]
        vg = this[1]-prev[3]  # distancia vertical entre líneas (positiva si this está debajo)
        if vg <= max_vgap and horiz_overlap(prev,this)>0:
            cur_idxs.append(i)
        else:
            # cerrar bloque actual
            bxs=[line_boxes[k] for k in cur_idxs]; bb=_bbox_union(bxs)
            txt=" ".join(line_texts[k] for k in cur_idxs)
            lines_in_block = sum([len(lines[k]) for k in cur_idxs])
            blocks.append((bb, txt, sum([lines[k] for k in cur_idxs], [])))
            cur_idxs=[i]
    if cur_idxs:
        bxs=[line_boxes[k] for k in cur_idxs]; bb=_bbox_union(bxs)
        txt=" ".join(line_texts[k] for k in cur_idxs)
        blocks.append((bb, txt, sum([lines[k] for k in cur_idxs], [])))

    # Si se exige mínimo de líneas en bloque:
    if PARA_MIN_LINES > 1:
        blocks = [b for b in blocks if len(set([id(l) for l in _group_words_to_lines(b[2])])) >= PARA_MIN_LINES]

    return blocks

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
        self._relax_detector()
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

    # -------- Detector (solo como guía visual) --------
    @torch.inference_mode()
    def _detect(self, pil_img: Image.Image):
        pil_s = pil_img
        if self._downscale != 1.0:
            w,h = pil_img.size
            pil_s = pil_img.resize((int(w*self._downscale), int(h*self._downscale)), Image.BILINEAR)
        arr = np.asarray(pil_s, dtype=np.uint8).copy()
        x = torch.from_numpy(arr).permute(2,0,1).float()/255.0
        dev = DEVICE if (str(DEVICE).startswith("cuda") and self._use_amp) else torch.device("cpu")
        x = x.to(dev, non_blocking=False)
        try:
            with torch.autocast("cuda", enabled=(dev.type=="cuda" and self._use_amp)):
                out = self._model.detector([x])[0]
        except Exception:
            dev = torch.device("cpu"); x = x.to(dev)
            with torch.no_grad(): out = self._model.detector([x])[0]
            self._use_amp = False
        if self._downscale != 1.0 and out.get('boxes') is not None:
            out['boxes'] = out['boxes'] / self._downscale
        return out

    def _relax_detector(self):
        det = getattr(self._model, "detector", None) or self._model
        try:
            roi = getattr(det, "roi_heads", None)
            if roi is not None:
                if hasattr(roi, "score_thresh"):        roi.score_thresh = 0.0
                if hasattr(roi, "nms_thresh"):          roi.nms_thresh = 0.9
                if hasattr(roi, "detections_per_img"):  roi.detections_per_img = 300
            rpn = getattr(det, "rpn", None)
            if rpn is not None:
                if hasattr(rpn, "pre_nms_top_n"):
                    try: rpn.pre_nms_top_n["training"]=4000; rpn.pre_nms_top_n["testing"]=4000
                    except: pass
                if hasattr(rpn, "post_nms_top_n"):
                    try: rpn.post_nms_top_n["training"]=2000; rpn.post_nms_top_n["testing"]=2000
                    except: pass
                if hasattr(rpn, "nms_thresh"): rpn.nms_thresh = 0.9
            print("[live] Detector relajado para recall: OK")
        except Exception as e:
            print(f"[live] Aviso: no se pudo relajar el detector: {e}")

    # -------- Reglas geométricas ----------
    def _limit_aspect_and_area(self, box: Tuple[int,int,int,int],
                               text_box: Tuple[int,int,int,int],
                               frame_wh: Tuple[int,int],
                               max_ar: float = CONTAINER_MAX_ASPECT_RATIO,
                               max_area_k_text: float = CONTAINER_MAX_AREA_X_TEXT,
                               max_area_frac: float = CONTAINER_MAX_AREA_FRAC) -> Optional[Tuple[int,int,int,int]]:
        x1,y1,x2,y2 = box
        tx1,ty1,tx2,ty2 = text_box
        W,H = frame_wh
        bw, bh = max(1,x2-x1), max(1,y2-y1)
        tw, th = max(1,tx2-tx1), max(1,ty2-ty1)
        bA = bw*bh; tA = tw*th; fA = W*H
        if bA > max_area_k_text * tA:      return None
        if (bA / float(fA)) > float(max_area_frac):  return None
        ar = max(bw/bh, bh/bw)
        if ar > max_ar:                    return None
        return (x1,y1,x2,y2)

    def _intersect(self, a: Tuple[int,int,int,int], b: Tuple[int,int,int,int]) -> Optional[Tuple[int,int,int,int]]:
        ax1,ay1,ax2,ay2 = a; bx1,by1,bx2,by2 = b
        x1,y1 = max(ax1,bx1), max(ay1,by1)
        x2,y2 = min(ax2,bx2), min(ay2,by2)
        if x2<=x1 or y2<=y1: return None
        return (x1,y1,x2,y2)

    # -------- Refinado VISUAL respetando que TEXTO manda --------
    def _refine_with_visual(self, frame_wh: Tuple[int,int], base_box: Tuple[int,int,int,int],
                            text_box: Tuple[int,int,int,int],
                            det_boxes: List[Tuple[int,int,int,int]]) -> Tuple[int,int,int,int]:
        """
        Intersección con la guía visual SOLO si respeta el texto:
          - elegimos la caja del detector que mejor SOLAPA al bloque (máxima IoU o mínima que lo contiene),
          - intersectamos con (base_box),
          - aceptamos la intersección solo si conserva ≥ VIS_INTERSECTION_MIN_COVER del área del texto.
        """
        W,H = frame_wh
        if not det_boxes:
            return base_box

        # 1) elegir guía (contiene el bloque o tiene IoU alta)
        tx1,ty1,tx2,ty2 = text_box
        tA = max(1,(tx2-tx1)*(ty2-ty1))
        best=None; best_score=-1.0
        for g in det_boxes:
            # métrica híbrida: prioridad a "contiene" + IoU
            contains = (g[0]<=tx1 and g[1]<=ty1 and g[2]>=tx2 and g[3]>=ty2)
            score = (2.0 if contains else 0.0) + iou(g, text_box)
            if score > best_score:
                best, best_score = g, score
        if best is None:
            return base_box

        # 2) intersección con la guía
        cand = self._intersect(base_box, best)
        if cand is None:  # guía incompatible → texto manda
            return base_box

        # 3) verificar que no “rompe” el texto (cobertura mínima)
        ix1,iy1,ix2,iy2 = self._intersect(cand, text_box) or (0,0,0,0)
        inter_textA = max(0,(ix2-ix1))*max(0,(iy2-iy1))
        cover = inter_textA / float(tA)
        if cover < float(VIS_INTERSECTION_MIN_COVER):
            return base_box  # visual NO sobre-escribe al texto

        # 4) anti-elongación/área grotesca
        checked = self._limit_aspect_and_area(cand, text_box, (W,H))
        return checked if checked is not None else base_box

    # -------- Propuestas (BLOQUES texto + refinado visual) --------
    def _proposals_text_container(self, rgb: np.ndarray, det) -> List[Tuple[Tuple[int,int,int,int], str]]:
        H, W = rgb.shape[:2]

        # OCR → palabras
        data = ocr_full_words(rgb)
        words = _extract_words(data)
        if not words:
            return []

        # Texto manda: palabras → líneas → bloques
        lines  = _group_words_to_lines(words)
        blocks = _group_lines_to_blocks(lines)  # [(bb, txt, words_in_block)]

        # Leer cajas del detector como guía visual
        det_boxes=[]
        if det is not None and det.get('boxes') is not None:
            boxes = det['boxes']
            if hasattr(boxes, "detach"): boxes = boxes.detach().cpu().tolist()
            det_boxes = [tuple(map(int, b)) for b in boxes]

        results=[]

        # Por cada BLOQUE textual, validar texto y refinar con guía visual (si conviene)
        for bb, txt, ws in blocks:
            t_clean, ok, _ = clean_text(txt)
            if not (ALLOW_NO_TEXT or ok):
                continue

            # base = bloque + padding
            base = (max(0, bb[0]-CONTAINER_MIN_PADDING_PX),
                    max(0, bb[1]-CONTAINER_MIN_PADDING_PX),
                    min(W-1, bb[2]+CONTAINER_MIN_PADDING_PX),
                    min(H-1, bb[3]+CONTAINER_MIN_PADDING_PX))

            final = self._refine_with_visual((W,H), base, bb, det_boxes)
            results.append((final, t_clean))

        # Fallback: si por alguna razón no formamos bloques (páginas muy dispersas),
        # hacemos propuestas por línea (mejor que palabra suelta).
        if not results and lines:
            for line in lines:
                bxs = [w.bbox for w in line]; bb = _bbox_union(bxs)
                txt = " ".join(w.text for w in sorted(line, key=lambda w: w.bbox[0]))
                t_clean, ok, _ = clean_text(txt)
                if not (ALLOW_NO_TEXT or ok): continue
                base = (max(0, bb[0]-CONTAINER_MIN_PADDING_PX),
                        max(0, bb[1]-CONTAINER_MIN_PADDING_PX),
                        min(W-1, bb[2]+CONTAINER_MIN_PADDING_PX),
                        min(H-1, bb[3]+CONTAINER_MIN_PADDING_PX))
                final = self._refine_with_visual((W,H), base, bb, det_boxes)
                results.append((final, t_clean))

        if DEBUG_OCR_PRINTS:
            print(f"[live] palabras:{len(words)} líneas:{len(lines)} bloques:{len(blocks)} → props:{len(results)}")
        return results

    # -------- Clasificación multimodal --------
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

    # -------- Bucle principal --------
    def run(self):
        while not self._stop:
            self._wake.wait(timeout=0.05)
            if not self._run:
                time.sleep(0.02); continue

            mon = ResourceMonitor(device=str(DEVICE)) if self._perf else None
            if mon is not None: mon.start()
            t_all = time.perf_counter()
            try:
                # Captura
                pil, rgb = self._grab()

                # Detector (guía visual)
                t1 = time.perf_counter()
                det = self._detect(pil)
                t_detect = (time.perf_counter()-t1)*1000.0

                # Propuestas (BLOQUES texto + refinado visual)
                t2 = time.perf_counter()
                props = self._proposals_text_container(rgb, det)   # [(bbox, text)]
                t_props = (time.perf_counter()-t2)*1000.0

                if not props:
                    elapsed = (time.perf_counter()-t_all)*1000.0
                    if self._perf:
                        data={'elapsed_ms':round(elapsed,3),
                              'steps_ms':{'detect':round(t_detect,3),'props':round(t_props,3)},
                              'counts':{'rois_total':0,'text_kept':0,'final':0}}
                        if mon is not None: mon.stop(); data['resources']=mon.summary()
                        PerfLogger.log_event('live_iteration', data, extra={'mode':'LIVE','empty':True})
                    self.result_ready.emit({'result':(pil, []), 'elapsed':int(elapsed)})
                    time.sleep(self._interval_ms/1000.0); continue

                # Clasificación multimodal
                keep_boxes=[b for b,_ in props]
                keep_texts=[t for _,t in props]
                crops = [self._to_tensor(self._crop(rgb,b)) for b in keep_boxes]
                t3 = time.perf_counter()
                cls_ids, mm_probs = self._classify(crops, keep_texts)
                t_cls = (time.perf_counter()-t3)*1000.0

                # Score para NMS (sin tamaño, sin longitud)
                scores = [float(p)*float(MM_SCORE_WEIGHT) if MM_SCORE_WEIGHT>0 else 1.0 for p in mm_probs]

                keep_idx = nms(keep_boxes, scores, iou_thr=float(NMS_IOU), alpha=0.0)  # sin sesgo por tamaño
                final=[(keep_boxes[i], LABELS.get(int(cls_ids[i]), f"{cls_ids[i]}"), float(mm_probs[i]), keep_texts[i]) for i in keep_idx]

                elapsed = (time.perf_counter()-t_all)*1000.0
                if self._perf:
                    data={'elapsed_ms':round(elapsed,3),
                          'steps_ms':{'detect':round(t_detect,3),'props':round(t_props,3),'classify':round(t_cls,3)},
                          'counts':{'rois_total':len(props),'text_kept':len(keep_boxes),'final':len(final)}}
                    if mon is not None: mon.stop(); data['resources']=mon.summary()
                    PerfLogger.log_event('live_iteration', data, extra={'mode':'LIVE'})
                self.result_ready.emit({'result':(pil, final), 'elapsed':int(elapsed)})

            except Exception as e:
                self.error.emit(str(e))
            time.sleep(self._interval_ms/1000.0)
