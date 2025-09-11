# audit_worker.py
# -*- coding: utf-8 -*-
"""
AuditQueueWorker — Modo Auditoría
----------------------------------
Pipeline de inferencia y ROIs equivalente a vigilance_thread.py:
detección → propuestas → OCR por ROI → limpieza/validación de texto →
clasificación multimodal → filtro por confianza → NMS final.

NOVEDADES (filtrado OCR más riguroso, simple y efectivo):
- Normalización Unicode (NFC), recorte de \x0c, colapso de espacios.
- Reglas ligeras:
    * Longitud mínima tras limpiar (OCR_MIN_LEN, por defecto 2).
    * Mínimo de caracteres alfanuméricos (OCR_MIN_ALNUM, por defecto 3).
    * Proporción mínima alfanuméricos (OCR_MIN_VALID_RATIO, por defecto 0.40).
    * Proporción máxima de símbolos (OCR_MAX_SYMBOL_RATIO, por defecto 0.50).
    * Bloqueo de repeticiones absurdas (p.ej. 'aaaaaa', '!!!!!!!').
    * (opcional) Chequeo léxico simple con palabras frecuentes (SIMPLE_LEXICON_CHECK).
- Umbrales configurables vía constants.py (con defaults si faltan).
- Misma lógica que LIVE para mantener consistencia entre modos.

Mantiene:
- Umbral de confianza normalizado (80 → 0.80 si llega en porcentaje).
- NMS idéntico al de vigilancia.
- Preparación de crops (resize a IMAGE_CROP_SIZE + /255).
"""

from __future__ import annotations
import queue, threading, re, unicodedata
from typing import List, Tuple, Optional

import cv2
import numpy as np
import torch
from PIL import Image
from PyQt6.QtCore import QObject, pyqtSignal, pyqtSlot
import pytesseract

# =========================
# Carga de constants (seguros con fallback)
# =========================
from config import constants as C

DEVICE                    = getattr(C, "DEVICE", torch.device("cpu"))
CONFIDENCE_THRESHOLD      = float(getattr(C, "CONFIDENCE_THRESHOLD", 0.80))
if CONFIDENCE_THRESHOLD > 1.0:  # normaliza si viene en %
    CONFIDENCE_THRESHOLD /= 100.0

LABELS                    = dict(getattr(C, "LABELS", {}))
ALLOW_NO_TEXT             = bool(getattr(C, "ALLOW_NO_TEXT", False))
TESSERACT_TIMEOUT_PER_ROI = float(getattr(C, "TESSERACT_TIMEOUT_PER_ROI", 5.0))
DOWNSCALE_FOR_DETECT      = float(getattr(C, "DOWNSCALE_FOR_DETECT", 0.75))
NMS_IOU                   = float(getattr(C, "NMS_IOU", 0.50))
IMAGE_CROP_SIZE           = int(getattr(C, "IMAGE_CROP_SIZE", 224))
TESSERACT_LANGS           = str(getattr(C, "TESSERACT_LANGS", "eng+spa"))
TESSERACT_OEM             = int(getattr(C, "TESSERACT_OEM", 3))
TESSERACT_PSM             = int(getattr(C, "TESSERACT_PSM", 6))
OCR_DPI                   = int(getattr(C, "OCR_DPI", 220))

# Umbrales de limpieza OCR (mismos que LIVE, con defaults)
OCR_MIN_ALNUM        = int(getattr(C, "OCR_MIN_ALNUM", 3))           # mínimo [A-Za-z0-9]
OCR_MIN_VALID_RATIO  = float(getattr(C, "OCR_MIN_VALID_RATIO", 0.40))# alnum / len
OCR_MAX_SYMBOL_RATIO = float(getattr(C, "OCR_MAX_SYMBOL_RATIO", 0.50))# símbolos / len
OCR_MIN_LEN          = int(getattr(C, "OCR_MIN_LEN", 2))             # longitud mínima tras limpiar
OCR_UPSCALE_MIN_DIM  = int(getattr(C, "OCR_UPSCALE_MIN_DIM", 96))
MAX_TEXT_CHARS_PER_ROI = int(getattr(C, "MAX_TEXT_CHARS_PER_ROI", 512))
DEBUG_OCR_PRINTS     = bool(getattr(C, "DEBUG_OCR_PRINTS", True))
MAX_ROIS_PER_FRAME   = int(getattr(C, "MAX_DETECTIONS", 50))

# Chequeo léxico opcional
SIMPLE_LEXICON_CHECK = bool(getattr(C, "SIMPLE_LEXICON_CHECK", False))
COMMON_WORDS = {
    # español frecuentes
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

from config.ocr_setup import configure_tesseract, build_tessdata_config
from model import MultimodalFasterRCNN_EfficientB0
from utils.perf import perf_enabled, ResourceMonitor, PerfLogger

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

def run_ocr_pytesseract_once(roi_rgb: np.ndarray, dyn_psm: int) -> str:
    """OCR por ROI con timeout, reescalado mínimo y limpieza superficial."""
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

# =========================
# Limpieza + validación OCR (idéntico a LIVE)
# =========================
_re_alnum   = re.compile(r"[A-Za-z0-9]")
_re_symbol  = re.compile(r"[^A-Za-z0-9\s]")
_re_repeat  = re.compile(r"^(.)\1{3,}$")               # 'aaaa', '!!!!!', '____'
_re_spaces  = re.compile(r"\s+")

def _normalize_unicode_spaces(text: str) -> str:
    t = unicodedata.normalize("NFC", text or "")
    t = t.replace("\x0c", "")
    t = _re_spaces.sub(" ", t).strip()
    return t

def _lexicon_ok(tokens: List[str]) -> bool:
    for tok in tokens:
        if tok.lower() in COMMON_WORDS:
            return True
    return False

def clean_ocr_text(text: str) -> tuple[str, bool, dict]:
    """
    Devuelve: (texto_limpio, es_valido, métricas/razón)
    Reglas:
      - len(t) >= OCR_MIN_LEN
      - alnum >= OCR_MIN_ALNUM
      - valid_ratio >= OCR_MIN_VALID_RATIO
      - symbol_ratio <= OCR_MAX_SYMBOL_RATIO
      - sin repeticiones absurdas
      - (opcional) léxico básico
    """
    t = _normalize_unicode_spaces(text)
    if len(t) > MAX_TEXT_CHARS_PER_ROI:
        t = t[:MAX_TEXT_CHARS_PER_ROI]
    L = len(t)
    alnum = len(_re_alnum.findall(t))
    sym   = len(_re_symbol.findall(t))
    valid_ratio  = (alnum / L) if L > 0 else 0.0
    symbol_ratio = (sym   / L) if L > 0 else 1.0
    tokens = [w for w in re.split(r"[^\w]+", t) if w]

    if L < OCR_MIN_LEN:
        return t, False, {"reason": "too_short", "len": L}
    if _re_repeat.match(t):
        return t, False, {"reason": "repeated_char", "len": L}
    if alnum < OCR_MIN_ALNUM:
        return t, False, {"reason": "few_alnum", "alnum": alnum}
    if valid_ratio < OCR_MIN_VALID_RATIO:
        return t, False, {"reason": "low_valid_ratio", "ratio": valid_ratio}
    if symbol_ratio > OCR_MAX_SYMBOL_RATIO:
        return t, False, {"reason": "high_symbol_ratio", "ratio": symbol_ratio}
    if SIMPLE_LEXICON_CHECK and not _lexicon_ok(tokens):
        return t, False, {"reason": "lexicon_fail", "tokens": tokens[:6]}
    return t, True, {"len": L, "alnum": alnum, "valid_ratio": valid_ratio, "symbol_ratio": symbol_ratio}

# =========================
# Worker (cola de auditoría)
# =========================
class AuditQueueWorker(QObject):
    """
    Procesa imágenes encoladas y emite:
      - processed(seq_id:int, result: tuple[PIL.Image, list[(box,label,score,text)]])
      - queue_empty()
      - error(str)
      - ready()
    """
    processed   = pyqtSignal(int, object)
    queue_empty = pyqtSignal()
    error       = pyqtSignal(str)
    ready       = pyqtSignal()

    def __init__(self, device: str, checkpoint_path: str, num_classes: int = 15,
                 text_model_name: str = "bert-base-multilingual-cased", parent=None):
        super().__init__(parent)
        self.device = torch.device(device if device else (DEVICE if isinstance(DEVICE, torch.device) else ("cuda" if torch.cuda.is_available() else "cpu")))
        self.checkpoint_path = checkpoint_path
        self.num_classes = int(num_classes)
        self.text_model_name = text_model_name

        self._q: "queue.Queue[tuple[int, Image.Image]]" = queue.Queue()
        self._pending = 0
        self._pending_lock = threading.Lock()
        self._consumer_thr: Optional[threading.Thread] = None
        self._stop = False
        self._started = False
        self._last_empty = False
        self._model: Optional[MultimodalFasterRCNN_EfficientB0] = None
        self._use_amp = torch.cuda.is_available() and (str(self.device).startswith("cuda"))
        self._perf = perf_enabled()

    @pyqtSlot()
    def start_worker(self):
        """Inicializa Tesseract y el modelo multimodal con detector activado (consistente con LIVE)."""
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
        """Modelo con detector listo (init_detector=True) y en eval()."""
        self._model = MultimodalFasterRCNN_EfficientB0(
            num_classes=self.num_classes,
            text_model_name=self.text_model_name,
            init_detector=True
        )
        try:
            self._model = self._model.to(self.device)
        except Exception:
            self.device = torch.device("cpu")
            self._model = self._model.to(self.device)
        self._model.eval()
        self._use_amp = torch.cuda.is_available() and (str(self.device).startswith("cuda"))

    @pyqtSlot()
    def start(self):  # compat
        self.start_worker()

    @pyqtSlot(object, int)
    def enqueue(self, pil_img: Image.Image, seq_id: int):
        """Encola una imagen PIL para auditar."""
        if self._stop:
            return
        with self._pending_lock:
            self._pending += 1
        import time as _t
        self._q.put((seq_id, pil_img, _t.perf_counter()))

    @pyqtSlot()
    def request_stop(self):
        """Detiene el hilo consumidor y vacía la cola sin abortar en mitad de un procesamiento."""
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
                item = self._q.get(timeout=0.1)
                if isinstance(item, tuple) and len(item) == 3:
                    seq_id, pil_img, enq_t = item
                else:
                    seq_id, pil_img = item  # compat
                    enq_t = None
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
                            q_wait = max(0.0, (t_start - float(enq_t))) * 1000.0
                        except Exception:
                            pass
                    PerfLogger.log_event('audit_enqueue', {
                        'queue_wait_ms': round(q_wait, 3),
                        'total_ms': round(t_total, 3),
                    }, extra={'mode': 'AUDIT', 'seq_id': int(seq_id)})
                self.processed.emit(seq_id, result)
            except Exception as e:
                import traceback
                self.error.emit(traceback.format_exc() or str(e))
            finally:
                with self._pending_lock:
                    self._pending = max(0, self._pending - 1)

    # =========================
    # Paso 1) Detección
    # =========================
    @torch.inference_mode()
    def _detect(self, pil_img: Image.Image):
        pil_s = pil_img
        if DOWNSCALE_FOR_DETECT != 1.0:
            w, h = pil_img.size
            pil_s = pil_img.resize((int(w * DOWNSCALE_FOR_DETECT), int(h * DOWNSCALE_FOR_DETECT)), Image.BILINEAR)
        arr = np.asarray(pil_s.convert("RGB"), dtype=np.uint8).copy()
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
    # Paso 2) Propuestas (ROIs) + NMS + límite
    # =========================
    def _collect_rois(self, rgb: np.ndarray, det) -> List[Tuple[int,int,int,int]]:
        H, W = rgb.shape[:2]
        rois: List[Tuple[int,int,int,int]] = []

        if det is not None and det.get('boxes') is not None:
            boxes = det['boxes'].detach().cpu().tolist()
            for (x1, y1, x2, y2) in boxes:
                xi1, yi1, xi2, yi2 = map(int, (x1, y1, x2, y2))
                if xi1 >= xi2 or yi1 >= yi2:
                    continue
                xi1 = max(0, min(xi1, W - 1)); xi2 = max(0, min(xi2, W - 1))
                yi1 = max(0, min(yi1, H - 1)); yi2 = max(0, min(yi2, H - 1))
                rois.append((xi1, yi1, xi2, yi2))

        if not rois:
            return []

        keep_idx = nms(rois, [1.0] * len(rois), iou_thr=float(NMS_IOU))
        rois = [rois[i] for i in keep_idx]

        k = int(MAX_ROIS_PER_FRAME) if MAX_ROIS_PER_FRAME is not None else 50
        if k > 0 and len(rois) > k:
            rois = sorted(rois, key=lambda b: (b[2] - b[0]) * (b[3] - b[1]), reverse=True)[:k]
        return rois

    # =========================
    # Paso 3) OCR por ROI
    # =========================
    def _crop(self, rgb: np.ndarray, box: Tuple[int,int,int,int]) -> np.ndarray:
        x1, y1, x2, y2 = box
        H, W = rgb.shape[:2]
        x1 = max(0, min(x1, W - 1)); x2 = max(0, min(x2, W - 1))
        y1 = max(0, min(y1, H - 1)); y2 = max(0, min(y2, H - 1))
        if x2 <= x1 or y2 <= y1:
            return np.zeros((0, 0, 3), dtype=np.uint8)
        return rgb[y1:y2, x1:x2, :]

    def _ocr_rois(self, rgb: np.ndarray, rois: List[Tuple[int,int,int,int]]) -> List[str]:
        texts=[]
        for i, box in enumerate(rois):
            roi = self._crop(rgb, box)
            h, w = roi.shape[:2] if roi.size else (0, 0)
            dyn_psm = 7 if min(h, w) < (int(OCR_UPSCALE_MIN_DIM) + 20) else int(TESSERACT_PSM)
            txt = run_ocr_pytesseract_once(roi, dyn_psm)
            if len(txt) > MAX_TEXT_CHARS_PER_ROI:
                txt = txt[:MAX_TEXT_CHARS_PER_ROI]
            if DEBUG_OCR_PRINTS:
                tlog = (txt[:120] + "…") if len(txt) > 120 else txt
                print(f"[ocr/audit] roi#{i} {w}x{h} -> {repr(tlog)}")
            texts.append(txt or "")
        return texts

    # =========================
    # Paso 4) Clasificación multimodal
    # =========================
    def _to_tensor_224_from_rgb(self, rgb: np.ndarray) -> torch.Tensor:
        res = cv2.resize(rgb, (IMAGE_CROP_SIZE, IMAGE_CROP_SIZE), interpolation=cv2.INTER_LINEAR)
        return torch.from_numpy(res).permute(2, 0, 1).float() / 255.0

    def _prepare_crops(self, rgb: np.ndarray, rois: List[Tuple[int,int,int,int]]) -> List[torch.Tensor]:
        return [ self._to_tensor_224_from_rgb(self._crop(rgb, box)) for box in rois ]

    def _classify(self, crops: List[torch.Tensor], texts: List[str]):
        device_eff = self.device if (str(self.device).startswith("cuda") and self._use_amp) else torch.device("cpu")
        X = torch.stack(crops, dim=0).to(device_eff, non_blocking=False)
        with torch.inference_mode():
            try:
                with torch.autocast("cuda", enabled=(device_eff.type == "cuda" and self._use_amp)):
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

    # =========================
    # Paso 5) Filtro por confianza + NMS final
    # =========================
    def _process_one(self, pil_img: Image.Image):
        rgb = np.asarray(pil_img.convert("RGB"), dtype=np.uint8)

        mon = ResourceMonitor(device=str(self.device)) if self._perf else None
        if mon is not None:
            mon.start()
        t_all = __import__('time').perf_counter()

        # Detección
        t1 = __import__('time').perf_counter()
        det  = self._detect(pil_img)
        t_detect = (__import__('time').perf_counter() - t1) * 1000.0

        # Propuestas
        t2 = __import__('time').perf_counter()
        rois = self._collect_rois(rgb, det)
        t_collect = (__import__('time').perf_counter() - t2) * 1000.0
        if DEBUG_OCR_PRINTS:
            print(f"[audit] propuestas total={len(rois)}")
        if not rois:
            elapsed_ms = (__import__('time').perf_counter() - t_all) * 1000.0
            if self._perf:
                data = {
                    'elapsed_ms': round(elapsed_ms, 3),
                    'steps_ms': {'detect': round(t_detect, 3), 'collect': round(t_collect, 3)},
                    'counts': {'rois_total': 0, 'text_kept': 0, 'final': 0},
                }
                if mon is not None:
                    mon.stop(); data['resources'] = mon.summary()
                PerfLogger.log_event('audit_image', data, extra={'mode': 'AUDIT', 'empty': True})
            return pil_img, []

        # OCR
        t3 = __import__('time').perf_counter()
        texts_raw = self._ocr_rois(rgb, rois)
        t_ocr = (__import__('time').perf_counter() - t3) * 1000.0

        # LIMPIEZA + FILTRO de texto (más riguroso)
        t4 = __import__('time').perf_counter()
        keep_idx, texts_clean = [], []
        text_reasons = []
        for i, t in enumerate(texts_raw):
            if ALLOW_NO_TEXT:
                t_clean, _, _ = clean_ocr_text(t)   # limpiamos pero no descartamos por vacío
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
        t_filter = (__import__('time').perf_counter() - t4) * 1000.0

        if DEBUG_OCR_PRINTS and text_reasons:
            from collections import Counter
            cnt = Counter(text_reasons)
            print(f"[ocr/filter] descartes: {dict(cnt)}")

        if not rois_f:
            elapsed_ms = (__import__('time').perf_counter() - t_all) * 1000.0
            if self._perf:
                data = {
                    'elapsed_ms': round(elapsed_ms, 3),
                    'steps_ms': {
                        'detect': round(t_detect, 3), 'collect': round(t_collect, 3),
                        'ocr': round(t_ocr, 3), 'text_filter': round(t_filter, 3),
                    },
                    'counts': {'rois_total': len(rois), 'text_kept': 0, 'final': 0},
                }
                if mon is not None:
                    mon.stop(); data['resources'] = mon.summary()
                PerfLogger.log_event('audit_image', data, extra={'mode': 'AUDIT', 'empty': True})
            return pil_img, []

        # Clasificación multimodal
        t5 = __import__('time').perf_counter()
        crops = self._prepare_crops(rgb, rois_f)
        t_prep = (__import__('time').perf_counter() - t5) * 1000.0
        t6 = __import__('time').perf_counter()
        cls_ids, mm_scores = self._classify(crops, texts_f)
        t_cls = (__import__('time').perf_counter() - t6) * 1000.0

        # Filtro por confianza + NMS final
        t7 = __import__('time').perf_counter()
        fused=[]
        for box, cid, ms, t in zip(rois_f, cls_ids, mm_scores, texts_f):
            if ms >= CONFIDENCE_THRESHOLD:
                label = LABELS.get(int(cid), str(cid))
                fused.append((box, label, float(ms), t))

        if not fused:
            elapsed_ms = (__import__('time').perf_counter() - t_all) * 1000.0
            if self._perf:
                data = {
                    'elapsed_ms': round(elapsed_ms, 3),
                    'steps_ms': {
                        'detect': round(t_detect, 3), 'collect': round(t_collect, 3),
                        'ocr': round(t_ocr, 3), 'text_filter': round(t_filter, 3),
                        'prep_crops': round(t_prep, 3), 'classify': round(t_cls, 3),
                    },
                    'counts': {'rois_total': len(rois), 'text_kept': len(rois_f), 'final': 0},
                }
                if mon is not None:
                    mon.stop(); data['resources'] = mon.summary()
                PerfLogger.log_event('audit_image', data, extra={'mode': 'AUDIT', 'empty': True})
            return pil_img, []

        pre_boxes  = [p[0] for p in fused]
        pre_scores = [p[2] for p in fused]
        keep_idx = nms(pre_boxes, pre_scores, iou_thr=float(NMS_IOU))
        final = [fused[i] for i in keep_idx]
        t_nms = (__import__('time').perf_counter() - t7) * 1000.0

        if self._perf:
            elapsed_ms = (__import__('time').perf_counter() - t_all) * 1000.0
            data = {
                'elapsed_ms': round(elapsed_ms, 3),
                'steps_ms': {
                    'detect': round(t_detect, 3), 'collect': round(t_collect, 3),
                    'ocr': round(t_ocr, 3), 'text_filter': round(t_filter, 3),
                    'prep_crops': round(t_prep, 3), 'classify': round(t_cls, 3),
                    'nms': round(t_nms, 3),
                },
                'counts': {'rois_total': len(rois), 'text_kept': len(rois_f), 'final': len(final)},
            }
            if mon is not None:
                mon.stop(); data['resources'] = mon.summary()
            PerfLogger.log_event('audit_image', data, extra={'mode': 'AUDIT'})

        return pil_img, final
