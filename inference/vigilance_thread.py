# vigilance_thread.py
# -*- coding: utf-8 -*-
"""
LIVE con fusión OCR↔visual (texto primero) y estimación de CONTENEDOR por:
  1) caja del detector que contiene el texto (mínimo padding),
  2) SNAP A BORDES (Canny + proyecciones) alrededor del texto,
  3) fallback: la caja del texto.

NOTA: No hay límites de "anti-elongación". El contenedor puede ser ancho si así lo definen los bordes reales.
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

# Integraciones opcionales del proyecto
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
ALLOW_NO_TEXT             = C.ALLOW_NO_TEXT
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

# Fusión texto↔visual
TEXT_FUSE_IOU_WORD       = getattr(C, "TEXT_FUSE_IOU_WORD", 0.10)
TEXT_MIN_WORDS_PER_ROI   = getattr(C, "TEXT_MIN_WORDS_PER_ROI", 2)
TEXT_LINE_MAX_VGAP       = getattr(C, "TEXT_LINE_MAX_VGAP", 8)
TEXT_LINE_MAX_HGAP       = getattr(C, "TEXT_LINE_MAX_HGAP", 24)

# OCR full-frame
OCR_FULLFRAME_PSM        = getattr(C, "OCR_FULLFRAME_PSM", 6)
OCR_FULLFRAME_MIN_DIM    = getattr(C, "OCR_FULLFRAME_MIN_DIM", 900)

# Parámetros suaves para contenedor (sin anti-elongación)
CONTAINER_MIN_PADDING_PX = getattr(C, "CONTAINER_MIN_PADDING_PX", 4)     # margen mínimo
CONTAINER_MAX_AREA_FRAC  = getattr(C, "CONTAINER_MAX_AREA_FRAC", 0.45)   # evita "toda la pantalla" por error
EDGE_CANNY               = getattr(C, "CONTAINER_EDGE_CANNY", (60, 140))  # bordes para snap
EDGE_SEARCH_PAD          = getattr(C, "EDGE_SEARCH_PAD", 48)             # margen alrededor del texto para buscar bordes
EDGE_MIN_STRENGTH_PCT    = getattr(C, "EDGE_MIN_STRENGTH_PCT", 0.25)     # umbral relativo para picos en proyección

# Léxico (opcional)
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

# =========================
# Geometría / NMS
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

def nms(boxes, scores, iou_thr=0.5, alpha=0.8):
    if not boxes: return []
    areas = [max(1.0, float(_area(b))) for b in boxes]
    adj   = [float(s) / (a ** float(alpha)) for s,a in zip(scores, areas)]
    idxs  = list(range(len(boxes))); idxs.sort(key=lambda i: adj[i], reverse=True)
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
    if short >= int(OCR_FULLFRAME_MIN_DIM): return rgb, 1.0
    s = float(OCR_FULLFRAME_MIN_DIM)/float(max(1,short))
    up = cv2.resize(rgb, (int(round(w*s)), int(round(h*s))), interpolation=cv2.INTER_CUBIC)
    return up, s

def ocr_full_words(rgb: np.ndarray) -> dict:
    up, s = _prep_full(rgb)
    gray = cv2.cvtColor(up, cv2.COLOR_RGB2GRAY)
    data = pytesseract.image_to_data(gray, config=_tess_cfg(OCR_FULLFRAME_PSM), output_type=pytesseract.Output.DICT)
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
        try: conf = float(d["conf"][i])
        except: conf = -1.0
        if conf < 0: continue
        x,y,w,h = d["left"][i], d["top"][i], d["width"][i], d["height"][i]
        if w<=1 or h<=1: continue
        if s != 1.0:
            x=int(round(x/s)); y=int(round(y/s)); w=int(round(w/s)); h=int(round(h/s))
        out.append(OCRWord(txt, (x,y,x+w,y+h), min(max(conf/100.0,0.0),1.0)))
    return out

def _group_lines(words: List[OCRWord], W: int, H: int,
                 vg: int = TEXT_LINE_MAX_VGAP, hg: int = TEXT_LINE_MAX_HGAP):
    """Devuelve [(bbox_line, texto_linea, palabras_en_linea)]."""
    if not words: return []
    words = sorted(words, key=lambda w: (w.bbox[1], w.bbox[0]))
    def vc(b): return (b[1]+b[3])//2
    lines=[]; cur=[words[0]]
    for w in words[1:]:
        prev=cur[-1]
        same = abs(vc(prev.bbox)-vc(w.bbox))<=vg and (w.bbox[0]-prev.bbox[2])<=hg
        if same: cur.append(w)
        else: lines.append(cur); cur=[w]
    if cur: lines.append(cur)
    merged=[]
    for line in lines:
        xs1,ys1,xs2,ys2 = zip(*[w.bbox for w in line])
        b=(min(xs1),min(ys1),max(xs2),max(ys2))
        t=" ".join(w.text for w in line)
        merged.append((b,t,line))
    return merged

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

    # --------- Captura ----------
    def _grab(self) -> tuple[Image.Image, np.ndarray]:
        if self._sct is None: self._sct = mss.mss()
        mons = getattr(self._sct, 'monitors', []) or []
        idx = 1 if (isinstance(mons, list) and len(mons)>1) else 0
        region = mons[idx] if mons else None
        if region is None: raise RuntimeError('MSS no encontró monitores')
        bgra = np.array(self._sct.grab(region), dtype=np.uint8)
        bgr  = bgra[:,:,:3]; rgb = bgr[:,:,::-1].copy()
        return Image.fromarray(rgb, "RGB"), rgb

    # --------- Detector ----------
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

    # ======== SNAP A BORDES (nuevo) ========
    def _find_nearest_peak(self, proj: np.ndarray, start: int, step: int, thr: float, max_steps: int) -> int:
        """
        Busca el primer índice (en la dirección 'step') cuyo valor sea >= thr y sea un pico local (máximo en ventana 3).
        Si no encuentra, devuelve el último índice válido alcanzado.
        """
        n = len(proj)
        idx = start
        last = start
        for _ in range(max_steps):
            if idx < 1 or idx > n-2: break
            last = idx
            if proj[idx] >= thr and proj[idx] >= proj[idx-1] and proj[idx] >= proj[idx+1]:
                return idx
            idx += step
        return last

    def _snap_to_edges(self, rgb: np.ndarray, tbox: Tuple[int,int,int,int]) -> Tuple[int,int,int,int]:
        """
        Encaja el texto a las líneas de borde (Canny) más cercanas en cada dirección.
        Usa proyección horizontal/vertical de bordes para elegir límites.
        """
        H, W = rgb.shape[:2]
        x1,y1,x2,y2 = tbox
        pad = int(EDGE_SEARCH_PAD)

        sx1 = max(0, x1 - pad); sy1 = max(0, y1 - pad)
        sx2 = min(W, x2 + pad); sy2 = min(H, y2 + pad)
        crop = rgb[sy1:sy2, sx1:sx2, :]
        if crop.size == 0:
            return tbox

        gray  = cv2.cvtColor(crop, cv2.COLOR_RGB2GRAY)
        edges = cv2.Canny(gray, EDGE_CANNY[0], EDGE_CANNY[1])

        # proyección vertical (por columnas) y horizontal (por filas)
        vproj = edges.sum(axis=0).astype(np.float32)  # ancho
        hproj = edges.sum(axis=1).astype(np.float32)  # alto

        # umbrales relativos
        vthr = float(np.percentile(vproj, 100*EDGE_MIN_STRENGTH_PCT))
        hthr = float(np.percentile(hproj, 100*EDGE_MIN_STRENGTH_PCT))

        # índices del texto dentro del recorte
        tx1 = x1 - sx1; tx2 = x2 - sx1
        ty1 = y1 - sy1; ty2 = y2 - sy1

        # buscar borde más cercano en cada dirección (izq/dcha/arriba/abajo)
        left_idx  = self._find_nearest_peak(vproj, int(tx1), -1, vthr, max_steps=pad)
        right_idx = self._find_nearest_peak(vproj, int(tx2), +1, vthr, max_steps=pad)
        top_idx   = self._find_nearest_peak(hproj, int(ty1), -1, hthr, max_steps=pad)
        bot_idx   = self._find_nearest_peak(hproj, int(ty2), +1, hthr, max_steps=pad)

        cx1 = sx1 + max(0, min(left_idx,  sx2 - sx1 - 1))
        cy1 = sy1 + max(0, min(top_idx,   sy2 - sy1 - 1))
        cx2 = sx1 + max(0, min(right_idx, sx2 - sx1 - 1))
        cy2 = sy1 + max(0, min(bot_idx,   sy2 - sy1 - 1))

        # asegurar contención con padding mínimo
        cx1 = min(cx1, x1 - CONTAINER_MIN_PADDING_PX)
        cy1 = min(cy1, y1 - CONTAINER_MIN_PADDING_PX)
        cx2 = max(cx2, x2 + CONTAINER_MIN_PADDING_PX)
        cy2 = max(cy2, y2 + CONTAINER_MIN_PADDING_PX)

        # clamp y consistencia
        cx1 = max(0, min(cx1, W-1)); cy1 = max(0, min(cy1, H-1))
        cx2 = max(0, min(cx2, W-1)); cy2 = max(0, min(cy2, H-1))
        if cx2 <= cx1 or cy2 <= cy1:
            return tbox

        # evitar contenedor gigantesco por error
        if ((cx2-cx1)*(cy2-cy1)) / float(W*H) > float(CONTAINER_MAX_AREA_FRAC):
            return tbox
        return (cx1, cy1, cx2, cy2)

    # --------- Selección de CONTENEDOR ----------
    def _pick_container(self, rgb: np.ndarray, text_box: Tuple[int,int,int,int], det) -> Tuple[int,int,int,int]:
        """
        1) Detector: caja que CONTENGA el texto (con padding).
        2) Snap a bordes (Canny + proyecciones).
        3) Fallback: text_box.
        """
        H, W = rgb.shape[:2]
        tx1,ty1,tx2,ty2 = text_box
        tA = max(1, (tx2-tx1)*(ty2-ty1))
        frameA = W*H

        # (1) Detector
        best=None; bestA=None
        try:
            if det is not None and det.get('boxes') is not None:
                for (x1,y1,x2,y2) in det['boxes'].detach().cpu().tolist():
                    x1,y1,x2,y2 = map(int, (x1,y1,x2,y2))
                    # Debe contener el texto con padding mínimo
                    if x1 > tx1 - CONTAINER_MIN_PADDING_PX: continue
                    if y1 > ty1 - CONTAINER_MIN_PADDING_PX: continue
                    if x2 < tx2 + CONTAINER_MIN_PADDING_PX: continue
                    if y2 < ty2 + CONTAINER_MIN_PADDING_PX: continue
                    cA = max(1, (x2-x1)*(y2-y1))
                    if cA / float(frameA) > float(CONTAINER_MAX_AREA_FRAC):  # protección suave
                        continue
                    if best is None or cA < bestA:
                        best, bestA = (x1,y1,x2,y2), cA
        except Exception:
            pass
        if best is not None:
            return best

        # (2) Snap a bordes
        snap = self._snap_to_edges(rgb, text_box)
        if snap != text_box:
            return snap

        # (3) Fallback
        return text_box

    # --------- Propuestas (texto + contenedor) ----------
    def _proposals_text_container(self, rgb: np.ndarray, det) -> List[Tuple[Tuple[int,int,int,int], str]]:
        H, W = rgb.shape[:2]

        # 1) OCR → palabras
        data = ocr_full_words(rgb)
        words = _extract_words(data)

        # 2) Líneas → texto-primero
        line_rois = _group_lines(words, W, H)
        text_props = [(b,t) for b,t,ws in line_rois if len(ws) >= TEXT_MIN_WORDS_PER_ROI]

        # 3) Opcional: usar cajas del detector "snap a hull de palabras" como fuentes de texto
        if det is not None and det.get('boxes') is not None:
            for (x1,y1,x2,y2) in det['boxes'].detach().cpu().tolist():
                vb=(int(x1),int(y1),int(x2),int(y2))
                covered=[w for w in words if iou(vb, w.bbox) >= float(TEXT_FUSE_IOU_WORD)]
                if len(covered) < TEXT_MIN_WORDS_PER_ROI: continue
                xs1,ys1,xs2,ys2 = zip(*[w.bbox for w in covered])
                hb=(min(xs1),min(ys1),max(xs2),max(ys2))
                cov_sorted = sorted(covered, key=lambda w:(w.bbox[1], w.bbox[0]))
                text_props.append((hb, " ".join(w.text for w in cov_sorted)))

        if not text_props:
            return []

        # 4) Estimar contenedor por cada texto
        results=[]
        for tb, tt in text_props:
            cont = self._pick_container(rgb, tb, det)
            results.append((cont, tt))

        # 5) NMS por “cantidad de texto” (proxy) + límite
        boxes=[b for b,_ in results]
        scores=[min(len(t),100)/100.0 for _,t in results]
        keep=nms(boxes, scores, iou_thr=float(NMS_IOU), alpha=0.5)
        fused=[results[i] for i in keep]

        k=int(MAX_ROIS_PER_FRAME) if MAX_ROIS_PER_FRAME else 100
        if len(fused) > k:
            order=sorted(range(len(fused)), key=lambda i: len(fused[i][1]), reverse=True)[:k]
            fused=[fused[i] for i in order]

        if DEBUG_OCR_PRINTS:
            print(f"[live] props texto: {len(text_props)} -> contenedores: {len(fused)}")
        return fused

    # --------- Clasificación multimodal ----------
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

    # --------- Bucle principal ----------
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

                # Detector
                t1 = time.perf_counter()
                det = self._detect(pil)
                t_detect = (time.perf_counter()-t1)*1000.0

                # Propuestas
                t2 = time.perf_counter()
                props = self._proposals_text_container(rgb, det)   # [(bbox_container, text)]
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

                # Limpieza/validación de texto
                keep_boxes=[]; keep_texts=[]
                for b,t in props:
                    tt, ok, _ = clean_text(t)
                    if ALLOW_NO_TEXT or ok:
                        keep_boxes.append(b); keep_texts.append(tt)
                if not keep_boxes:
                    elapsed = (time.perf_counter()-t_all)*1000.0
                    if self._perf:
                        data={'elapsed_ms':round(elapsed,3),
                              'steps_ms':{'detect':round(t_detect,3),'props':round(t_props,3)},
                              'counts':{'rois_total':len(props),'text_kept':0,'final':0}}
                        if mon is not None: mon.stop(); data['resources']=mon.summary()
                        PerfLogger.log_event('live_iteration', data, extra={'mode':'LIVE','empty':True})
                    self.result_ready.emit({'result':(pil, []), 'elapsed':int(elapsed)})
                    time.sleep(self._interval_ms/1000.0); continue

                # Clasificación multimodal
                crops = [self._to_tensor(self._crop(rgb,b)) for b in keep_boxes]
                t3 = time.perf_counter()
                cls_ids, scores = self._classify(crops, keep_texts)
                t_cls = (time.perf_counter()-t3)*1000.0

                # NMS final
                fused=[(b, LABELS.get(int(c),'%d'%c), float(s), t) for b,c,s,t in zip(keep_boxes, cls_ids, scores, keep_texts)]
                fb=[p[0] for p in fused]; fs=[p[2] for p in fused]
                keep_idx = nms(fb, fs, iou_thr=float(NMS_IOU), alpha=0.8)
                final = [fused[i] for i in keep_idx]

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
