# vigilance_thread.py
# -*- coding: utf-8 -*-
"""
LIVE con OCR por pytesseract, fusión multimodal y Soft-NMS.

NOVEDADES (filtro OCR más riguroso, simple y efectivo):
- Normalización y limpieza del texto OCR por ROI (Unicode NFC, espacios, recortes).
- Filtros heurísticos rápidos:
    * Mínimo de alfanuméricos (por defecto ≥3).
    * Proporción mínima de alfanuméricos (valid_ratio) y máxima de símbolos.
    * Bloqueo de repeticiones absurdas (p.ej. 'aaaaaa', '!!!!!!!').
    * Longitud mínima (tras limpiar) y recorte máximo.
    * (Opcional) Chequeo léxico simple con palabras frecuentes (desactivado por defecto).
- Señales y métricas se mantienen; integración no intrusiva.
- Sigue respetando ALLOW_NO_TEXT: si está activo, no se descarta por texto vacío.

Mantiene:
- Filtro por confianza mínima CONFIDENCE_THRESHOLD (normalizado si llega en %).
- Límite de ROIs por frame y NMS final.
"""

from __future__ import annotations
import threading, time, re, unicodedata
from typing import List, Tuple, Optional

import cv2
import numpy as np
import torch
import mss
from PIL import Image
from PyQt6.QtCore import QThread, pyqtSignal, pyqtSlot
import pytesseract

from config.ocr_setup import configure_tesseract, build_tessdata_config
from utils.perf import perf_enabled, ResourceMonitor, PerfLogger

# =========================
# Carga de constants
# =========================
from config import constants as C

DEVICE                    = C.DEVICE
CONFIDENCE_THRESHOLD      = C.CONFIDENCE_THRESHOLD
# Normaliza si viene en % (80 → 0.8)
if CONFIDENCE_THRESHOLD > 1.0:
    CONFIDENCE_THRESHOLD /= 100.0

LABELS                    = C.LABELS
ALLOW_NO_TEXT             = bool(getattr(C, "ALLOW_NO_TEXT", False))
TESSERACT_TIMEOUT_PER_ROI = C.TESSERACT_TIMEOUT_PER_ROI
DOWNSCALE_FOR_DETECT      = C.DOWNSCALE_FOR_DETECT
NMS_IOU                   = C.NMS_IOU
IMAGE_CROP_SIZE           = C.IMAGE_CROP_SIZE
TESSERACT_LANGS           = C.TESSERACT_LANGS
TESSERACT_OEM             = C.TESSERACT_OEM
TESSERACT_PSM             = C.TESSERACT_PSM
OCR_DPI                   = C.OCR_DPI

# -------------------------
# Umbrales de limpieza OCR
# -------------------------
# Si existen en constants.py, se toman de allí; si no, se usan valores razonables por defecto.
OCR_MIN_ALNUM            = int(getattr(C, "OCR_MIN_ALNUM", 3))          # mínimo de [A-Za-z0-9]
OCR_MIN_VALID_RATIO      = float(getattr(C, "OCR_MIN_VALID_RATIO", 0.40))# alnum / len
OCR_MAX_SYMBOL_RATIO     = float(getattr(C, "OCR_MAX_SYMBOL_RATIO", 0.50))# símbolos / len
OCR_MIN_LEN              = int(getattr(C, "OCR_MIN_LEN", 2))             # longitud mínima tras limpiar
OCR_MAX_CHARS            = int(getattr(C, "MAX_TEXT_CHARS_PER_ROI", 512))
OCR_UPSCALE_MIN_DIM      = int(getattr(C, "OCR_UPSCALE_MIN_DIM", 96))
DEBUG_OCR_PRINTS         = bool(getattr(C, "DEBUG_OCR_PRINTS", True))
MAX_ROIS_PER_FRAME       = int(getattr(C, "MAX_DETECTIONS", 50))

# Chequeo léxico opcional: si se activa, requerirá coincidir con al menos una palabra común
SIMPLE_LEXICON_CHECK     = bool(getattr(C, "SIMPLE_LEXICON_CHECK", False))
COMMON_WORDS = {
    # español muy frecuentes
    "de","la","que","el","en","y","a","los","del","se","las","por","un","para","con","no",
    "una","su","al","lo","como","más","pero","sus","le","ya","o","este","sí","porque","esta",
    "entre","cuando","muy","sin","sobre","también","me","hasta","hay","donde","quien","desde",
    "todo","nos","durante","todos","uno","les","ni","contra","otros","ese","eso","ante","ellos",
    "e","esto","mí","antes","algunos","qué","unos","yo","otro","otras","otra","él","tanto",
    # inglés básicos
    "the","be","to","of","and","a","in","that","have","i","it","for","not","on","with","he","as",
    "you","do","at","this","but","his","by","from","they","we","say","her","she","or","an","will",
    "my","one","all","would","there","their"
}

# =========================
# Geometría / NMS
# =========================
from typing import List as _List, Tuple as _Tuple

def iou(a: _Tuple[int,int,int,int], b: _Tuple[int,int,int,int]) -> float:
    ax1, ay1, ax2, ay2 = a
    bx1, by1, bx2, by2 = b
    inter_x1 = max(ax1, bx1); inter_y1 = max(ay1, by1)
    inter_x2 = min(ax2, bx2); inter_y2 = min(ay2, by2)
    iw = max(0, inter_x2 - inter_x1); ih = max(0, inter_y2 - inter_y1)
    inter = iw * ih
    if inter <= 0: return 0.0
    ua = max(1, (ax2-ax1)*(ay2-ay1)); ub = max(1, (bx2-bx1)*(by2-by1))
    return inter / float(ua + ub - inter)

def nms(boxes: _List[_Tuple[int,int,int,int]], scores: _List[float], iou_thr=0.5):
    keep=[]
    idxs=list(range(len(boxes)))
    idxs.sort(key=lambda i: scores[i], reverse=True)
    while idxs:
        i=idxs.pop(0)
        keep.append(i)
        idxs=[j for j in idxs if iou(boxes[i], boxes[j]) < iou_thr]
    return keep

# =========================
# OCR helpers
# =========================
def _tess_config_str(psm: int) -> str:
    return f"-l {TESSERACT_LANGS} --oem {int(TESSERACT_OEM)} --psm {int(psm)} --dpi {int(OCR_DPI)} {build_tessdata_config()}"

def run_ocr_pytesseract2(roi_rgb: np.ndarray, dyn_psm: int) -> str:
    """OCR por ROI con timeout. Reescala si es pequeño."""
    if roi_rgb.ndim == 3:
        gray = cv2.cvtColor(roi_rgb, cv2.COLOR_RGB2GRAY)
    else:
        gray = roi_rgb
    h, w = gray.shape[:2]
    target_min = max(int(OCR_UPSCALE_MIN_DIM), 120)
    if min(h, w) < target_min:
        s = float(target_min) / float(max(1, min(h, w)))
        new_w = max(1, int(round(w * s))); new_h = max(1, int(round(h * s)))
        gray = cv2.resize(gray, (new_w, new_h), interpolation=cv2.INTER_CUBIC)
    cfg = _tess_config_str(dyn_psm)
    try:
        txt = pytesseract.image_to_string(gray, config=cfg, timeout=float(TESSERACT_TIMEOUT_PER_ROI))
        return (txt or "").replace("\x0c", "").strip()
    except Exception:
        return ""

# -------------------------
# Limpieza + validación OCR
# -------------------------
_re_alnum   = re.compile(r"[A-Za-z0-9]")
_re_symbol  = re.compile(r"[^A-Za-z0-9\s]")
_re_repeat  = re.compile(r"^(.)\1{3,}$")         # 'aaaa', '!!!!!', '____'
_re_spaces  = re.compile(r"\s+")

def _normalize_unicode_spaces(text: str) -> str:
    # Normaliza Unicode a NFC y colapsa espacios
    text = unicodedata.normalize("NFC", text or "")
    text = text.replace("\x0c", "")
    text = _re_spaces.sub(" ", text).strip()
    return text

def _lexicon_ok(tokens: List[str]) -> bool:
    # ¿Algún token "normal" coincide con palabras comunes? (opcional)
    for tok in tokens:
        low = tok.lower()
        if low in COMMON_WORDS:
            return True
    return False

def clean_ocr_text(text: str) -> tuple[str, bool, dict]:
    """
    Devuelve: (texto_limpio, es_valido, métricas)
    Reglas:
      - Longitud mínima OCR_MIN_LEN
      - alnum >= OCR_MIN_ALNUM
      - valid_ratio >= OCR_MIN_VALID_RATIO
      - symbol_ratio <= OCR_MAX_SYMBOL_RATIO
      - sin repeticiones absurdas
      - (opcional) lexicon_ok si SIMPLE_LEXICON_CHECK
    """
    t = _normalize_unicode_spaces(text)
    L = len(t)
    if L > OCR_MAX_CHARS:
        t = t[:OCR_MAX_CHARS]
        L = len(t)

    # Métricas básicas
    alnum = len(_re_alnum.findall(t))
    sym   = len(_re_symbol.findall(t))
    valid_ratio  = (alnum / L) if L > 0 else 0.0
    symbol_ratio = (sym   / L) if L > 0 else 1.0

    # Tokens "palabras" para chequeo opcional
    tokens = [w for w in re.split(r"[^\w]+", t) if w]

    # Criterios
    if L < OCR_MIN_LEN:
        return t, False, {"reason": "too_short", "len": L, "alnum": alnum}
    if _re_repeat.match(t):
        return t, False, {"reason": "repeated_char", "len": L}
    if alnum < OCR_MIN_ALNUM:
        return t, False, {"reason": "few_alnum", "alnum": alnum}
    if valid_ratio < OCR_MIN_VALID_RATIO:
        return t, False, {"reason": "low_valid_ratio", "ratio": valid_ratio}
    if symbol_ratio > OCR_MAX_SYMBOL_RATIO:
        return t, False, {"reason": "high_symbol_ratio", "ratio": symbol_ratio}
    if SIMPLE_LEXICON_CHECK and not _lexicon_ok(tokens):
        # Solo si se activa explícitamente
        return t, False, {"reason": "lexicon_fail", "tokens": tokens[:6]}

    return t, True, {"len": L, "alnum": alnum, "valid_ratio": valid_ratio, "symbol_ratio": symbol_ratio}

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
        self._stop = False
        self._run_flag = False
        self._perf = perf_enabled()
        self._wake = threading.Event()
        self._sct: Optional[mss.mss] = None
        self._use_amp = torch.cuda.is_available() and (str(DEVICE).startswith("cuda"))
        self._downscale = float(DOWNSCALE_FOR_DETECT)

    @pyqtSlot()
    def pause(self):  self._run_flag=False; self._wake.clear()

    @pyqtSlot()
    def resume(self): self._run_flag=True;  self._wake.set()

    @pyqtSlot(int)
    def update_interval(self, ms: int): self._interval_ms = max(80, min(2000, int(ms)))

    @pyqtSlot()
    def request_stop(self):
        self._stop=True; self._run_flag=False; self._wake.set()

    def _grab_screen(self) -> tuple[Image.Image, np.ndarray]:
        if self._sct is None:
            self._sct = mss.mss()
        mons = getattr(self._sct, 'monitors', None) or []
        idx = 1 if (isinstance(mons, list) and len(mons) > 1) else 0
        region = mons[idx] if mons else None
        if region is None:
            raise RuntimeError('MSS no encontró monitores')
        bgra = np.array(self._sct.grab(region), dtype=np.uint8)
        bgr  = bgra[:, :, :3]
        rgb  = bgr[:, :, ::-1].copy()
        return Image.fromarray(rgb, "RGB"), rgb

    @torch.inference_mode()
    def _detect(self, pil_img: Image.Image):
        pil_s = pil_img
        if self._downscale != 1.0:
            w,h=pil_img.size
            pil_s = pil_img.resize((int(w*self._downscale), int(h*self._downscale)), Image.BILINEAR)
        arr = np.asarray(pil_s, dtype=np.uint8).copy()
        x = torch.from_numpy(arr).permute(2,0,1).float()/255.0
        device_eff = DEVICE if (str(DEVICE).startswith("cuda") and self._use_amp) else torch.device("cpu")
        x = x.to(device_eff, non_blocking=False)
        try:
            with torch.autocast("cuda", enabled=(device_eff.type=="cuda" and self._use_amp)):
                out = self._model.detector([x])[0]
        except Exception:
            device_eff = torch.device("cpu")
            x = x.to(device_eff)
            with torch.no_grad():
                out = self._model.detector([x])[0]
            self._use_amp = False
        if self._downscale != 1.0 and out.get('boxes') is not None:
            out['boxes'] = out['boxes'] / self._downscale
        return out

    def _collect_rois(self, rgb: np.ndarray, det) -> List[Tuple[int,int,int,int]]:
        """Une propuestas del detector y aplica NMS. Sin filtro por área mínima."""
        H,W = rgb.shape[:2]
        rois: list[tuple[int,int,int,int]] = []

        # 1) Cajas del detector
        if det is not None and det.get('boxes') is not None:
            boxes = det['boxes'].detach().cpu().tolist()
            for (x1,y1,x2,y2) in boxes:
                xi1, yi1, xi2, yi2 = map(int, (x1,y1,x2,y2))
                if xi1>=xi2 or yi1>=yi2: continue
                xi1=max(0,min(xi1,W-1)); xi2=max(0,min(xi2,W-1))
                yi1=max(0,min(yi1,H-1)); yi2=max(0,min(yi2,H-1))
                rois.append((xi1,yi1,xi2,yi2))  # (sin filtro por área)

        if not rois:
            return []

        # 2) NMS
        keep_idx = nms(rois, [1.0]*len(rois), iou_thr=float(NMS_IOU))
        rois = [rois[i] for i in keep_idx]

        # 3) Límite de ROIs
        k = int(MAX_ROIS_PER_FRAME) if MAX_ROIS_PER_FRAME is not None else 50
        if k > 0 and len(rois) > k:
            rois = sorted(rois, key=lambda b: (b[2]-b[0])*(b[3]-b[1]), reverse=True)[:k]
        return rois

    def _to_tensor_224_from_rgb(self, rgb: np.ndarray) -> torch.Tensor:
        res = cv2.resize(rgb, (IMAGE_CROP_SIZE, IMAGE_CROP_SIZE), interpolation=cv2.INTER_LINEAR)
        return torch.from_numpy(res).permute(2, 0, 1).float() / 255.0

    def _prepare_crops(self, rgb: np.ndarray, rois: List[Tuple[int,int,int,int]]) -> List[torch.Tensor]:
        return [ self._to_tensor_224_from_rgb(self._crop(rgb, box)) for box in rois ]

    def _crop(self, rgb: np.ndarray, box: Tuple[int,int,int,int]) -> np.ndarray:
        x1,y1,x2,y2 = box
        H,W = rgb.shape[:2]
        x1=max(0,min(x1,W-1)); x2=max(0,min(x2,W-1))
        y1=max(0,min(y1,H-1)); y2=max(0,min(y2,H-1))
        if x2<=x1 or y2<=y1: return np.zeros((0,0,3), dtype=np.uint8)
        return rgb[y1:y2, x1:x2, :]

    def _ocr_rois(self, rgb: np.ndarray, rois: List[Tuple[int,int,int,int]]) -> List[str]:
        """OCR por ROI — timeout y truncado a OCR_MAX_CHARS. Sin 'skip' por tamaño."""
        texts=[]
        for i, box in enumerate(rois):
            roi = self._crop(rgb, box)
            h,w = roi.shape[:2] if roi.size else (0,0)
            dyn_psm = 7 if min(h,w) < (int(OCR_UPSCALE_MIN_DIM)+20) else int(TESSERACT_PSM)
            txt = run_ocr_pytesseract2(roi, dyn_psm)
            if len(txt) > OCR_MAX_CHARS:
                txt = txt[:OCR_MAX_CHARS]
            if DEBUG_OCR_PRINTS:
                tlog = (txt[:120] + "…") if len(txt) > 120 else txt
                print(f"[ocr/live] roi#{i} {w}x{h} -> {repr(tlog)}")
            texts.append(txt or "")
        return texts

    def _classify(self, crops: List[torch.Tensor], texts: List[str]):
        device_eff = DEVICE if (str(DEVICE).startswith("cuda") and self._use_amp) else torch.device("cpu")
        X = torch.stack(crops, dim=0).to(device_eff, non_blocking=False)
        with torch.inference_mode():
            try:
                with torch.autocast("cuda", enabled=(device_eff.type=="cuda" and self._use_amp)):
                    logits = self._model.mm_infer(X, texts, device=device_eff)
            except Exception:
                device_eff = torch.device("cpu")
                X = X.to(device_eff)
                logits = self._model.mm_infer(X, texts, device=device_eff)
                self._use_amp = False
            probs = torch.softmax(logits, dim=-1)
            cls = probs.argmax(dim=-1).tolist()
            sc  = probs.max(dim=-1).values.tolist()
        return cls, sc

    def _run_once(self):
        # Métricas y tiempos por etapa (opcional)
        mon = ResourceMonitor(device=str(DEVICE)) if self._perf else None
        if mon is not None:
            mon.start()
        t_all = time.perf_counter()

        # 0) Captura
        t0 = time.perf_counter()
        pil, rgb = self._grab_screen()
        t_cap = (time.perf_counter() - t0) * 1000.0

        # 1) Detección y propuestas
        t1 = time.perf_counter()
        det  = self._detect(pil)
        rois = self._collect_rois(rgb, det)
        t_detect = (time.perf_counter() - t1) * 1000.0
        if DEBUG_OCR_PRINTS:
            print(f"[live] propuestas total={len(rois)}")
        if not rois:
            elapsed_ms = (time.perf_counter() - t_all) * 1000.0
            if self._perf:
                data = {
                    'elapsed_ms': round(elapsed_ms, 3),
                    'steps_ms': {
                        'capture': round(t_cap, 3),
                        'detect_collect': round(t_detect, 3),
                    },
                    'counts': {
                        'rois_total': 0,
                        'text_kept': 0,
                        'final': 0,
                    },
                }
                if mon is not None:
                    mon.stop(); data['resources'] = mon.summary()
                PerfLogger.log_event('live_iteration', data, extra={'mode': 'LIVE', 'empty': True})
            self.result_ready.emit({'result': (pil, []), 'elapsed': int(elapsed_ms)})
            return

        # 2) OCR
        t2 = time.perf_counter()
        texts_raw = self._ocr_rois(rgb, rois)
        t_ocr = (time.perf_counter() - t2) * 1000.0

        # 3) LIMPIEZA + FILTRO de texto (más riguroso)
        t3 = time.perf_counter()
        keep_idx, texts_clean = [], []
        text_reasons = []
        for i, t in enumerate(texts_raw):
            if ALLOW_NO_TEXT:
                # Si se permite sin texto, no descartamos por vacío (aun así limpiamos)
                t_clean, _, _ = clean_ocr_text(t)
                keep_idx.append(i)
                texts_clean.append(t_clean)
            else:
                t_clean, ok, info = clean_ocr_text(t)
                if ok:
                    keep_idx.append(i)
                    texts_clean.append(t_clean)
                else:
                    text_reasons.append(info.get("reason", "unknown"))
        rois_f  = [rois[i] for i in keep_idx]
        texts_f = texts_clean
        t_filter_text = (time.perf_counter() - t3) * 1000.0

        if DEBUG_OCR_PRINTS and text_reasons:
            # Muestra causas de descarte (agregado simple)
            from collections import Counter
            cnt = Counter(text_reasons)
            print(f"[ocr/filter] descartes: {dict(cnt)}")

        if not rois_f:
            elapsed_ms = (time.perf_counter() - t_all) * 1000.0
            if self._perf:
                data = {
                    'elapsed_ms': round(elapsed_ms, 3),
                    'steps_ms': {
                        'capture': round(t_cap, 3),
                        'detect_collect': round(t_detect, 3),
                        'ocr': round(t_ocr, 3),
                        'text_filter': round(t_filter_text, 3),
                    },
                    'counts': {
                        'rois_total': len(rois),
                        'text_kept': 0,
                        'final': 0,
                    },
                }
                if mon is not None:
                    mon.stop(); data['resources'] = mon.summary()
                PerfLogger.log_event('live_iteration', data, extra={'mode': 'LIVE', 'empty': True})
            self.result_ready.emit({'result': (pil, []), 'elapsed': int(elapsed_ms)})
            return

        # 4) Clasificación multimodal (prep + infer)
        t4 = time.perf_counter()
        crops = [self._crop(rgb, b) for b in rois_f]
        crops = [self._to_tensor_224_from_rgb(c) for c in crops]
        t_prep = (time.perf_counter() - t4) * 1000.0
        t5 = time.perf_counter()
        cls_ids, mm_scores = self._classify(crops, texts_f)
        t_cls = (time.perf_counter() - t5) * 1000.0

        # 5) Filtro por confianza + NMS final
        t6 = time.perf_counter()
        fused=[]
        for box, cid, ms, t in zip(rois_f, cls_ids, mm_scores, texts_f):
            if ms >= CONFIDENCE_THRESHOLD:
                label = LABELS.get(int(cid), str(cid))
                fused.append((box, label, float(ms), t))
        if not fused:
            elapsed_ms = (time.perf_counter() - t_all) * 1000.0
            if self._perf:
                data = {
                    'elapsed_ms': round(elapsed_ms, 3),
                    'steps_ms': {
                        'capture': round(t_cap, 3),
                        'detect_collect': round(t_detect, 3),
                        'ocr': round(t_ocr, 3),
                        'text_filter': round(t_filter_text, 3),
                        'prep_crops': round(t_prep, 3),
                        'classify': round(t_cls, 3),
                    },
                    'counts': {
                        'rois_total': len(rois),
                        'text_kept': len(rois_f),
                        'final': 0,
                    },
                }
                if mon is not None:
                    mon.stop(); data['resources'] = mon.summary()
                PerfLogger.log_event('live_iteration', data, extra={'mode': 'LIVE', 'empty': True})
            self.result_ready.emit({'result': (pil, []), 'elapsed': int(elapsed_ms)})
            return

        pre_boxes  = [p[0] for p in fused]
        pre_scores = [p[2] for p in fused]
        keep_final = nms(pre_boxes, pre_scores, iou_thr=float(NMS_IOU))
        final = [fused[i] for i in keep_final]
        t_nms = (time.perf_counter() - t6) * 1000.0

        elapsed_ms = (time.perf_counter() - t_all) * 1000.0
        if self._perf:
            data = {
                'elapsed_ms': round(elapsed_ms, 3),
                'steps_ms': {
                    'capture': round(t_cap, 3),
                    'detect_collect': round(t_detect, 3),
                    'ocr': round(t_ocr, 3),
                    'text_filter': round(t_filter_text, 3),
                    'prep_crops': round(t_prep, 3),
                    'classify': round(t_cls, 3),
                    'nms': round(t_nms, 3),
                },
                'counts': {
                    'rois_total': len(rois),
                    'text_kept': len(rois_f),
                    'final': len(final),
                },
            }
            if mon is not None:
                mon.stop(); data['resources'] = mon.summary()
            PerfLogger.log_event('live_iteration', data, extra={'mode': 'LIVE'})

        self.result_ready.emit({'result': (pil, final), 'elapsed': int(elapsed_ms)})

    def run(self):
        try: torch.set_grad_enabled(False)
        except: pass
        try:
            configure_tesseract(True)
        except Exception as e:
            self.error.emit(f"Error config Tesseract: {e}"); return

        self._run_flag = True
        while not self._stop:
            if not self._run_flag:
                self._wake.wait(timeout=0.05)
                continue
            t0 = time.perf_counter()
            try:
                self._run_once()
            except Exception as e:
                self.error.emit(str(e))
            dt = max(0.0, self._interval_ms/1000.0 - (time.perf_counter()-t0))
            time.sleep(dt)
