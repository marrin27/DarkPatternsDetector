# audit_worker.py
# -*- coding: utf-8 -*-
"""
AuditQueueWorker — Modo Auditoría con fusión OCR↔visual (alineado con LIVE)

NOVEDADES (versión final):
- ✅ OCR full-frame por palabra (pytesseract.image_to_data) → palabras con bbox + conf.
- ✅ Agrupación en líneas (texto-primero) → ROIs con texto garantizado.
- ✅ Fusión con propuestas del detector visual: solo se mantienen las visuales que cubren palabras,
     y su caja se "snapea" al hull de las palabras cubiertas.
- ✅ Filtro duro de texto (ALLOW_NO_TEXT=False) con validación unificada (longitud, ratio alfanumérico, símbolos, etc.).
- ✅ Clasificación multimodal por región (imagen recortada + texto concatenado).
- ✅ NMS duro y límite de ROIs unificados con LIVE (constants.py).

Salida: (pil_image, [ (bbox, label_str, score_float, text_str), ... ])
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

# OCR / Depuración (idéntico a LIVE)
OCR_MIN_ALNUM            = C.OCR_MIN_ALNUM_CHARS
OCR_MIN_VALID_RATIO      = C.OCR_MIN_VALID_RATIO
OCR_MAX_SYMBOL_RATIO     = C.OCR_MAX_SYMBOL_RATIO
OCR_MIN_LEN              = C.OCR_MIN_LENGTH
OCR_MAX_CHARS            = C.MAX_TEXT_CHARS_PER_ROI
OCR_UPSCALE_MIN_DIM      = C.OCR_UPSCALE_MIN_DIM
DEBUG_OCR_PRINTS         = getattr(C, "DEBUG_OCR_PRINTS", False)
MAX_ROIS_PER_FRAME       = C.MAX_DETECTIONS
SIMPLE_LEXICON_CHECK     = getattr(C, "SIMPLE_LEXICON_CHECK", False)

# Fusión texto↔visual (idénticos a LIVE)
TEXT_FUSE_IOU_WORD       = getattr(C, "TEXT_FUSE_IOU_WORD", 0.10)   # solape palabra↔caja
TEXT_MIN_WORDS_PER_ROI   = getattr(C, "TEXT_MIN_WORDS_PER_ROI", 2)  # mínimo palabras
TEXT_LINE_MAX_VGAP       = getattr(C, "TEXT_LINE_MAX_VGAP", 8)      # gap vertical
TEXT_LINE_MAX_HGAP       = getattr(C, "TEXT_LINE_MAX_HGAP", 24)     # gap horizontal

# OCR full-frame
OCR_FULLFRAME_PSM        = getattr(C, "OCR_FULLFRAME_PSM", 6)       # bloque uniforme
OCR_FULLFRAME_MIN_DIM    = getattr(C, "OCR_FULLFRAME_MIN_DIM", 900) # lado corto mínimo

from config.ocr_setup import configure_tesseract, build_tessdata_config
from model import MultimodalFasterRCNN_EfficientB0
from utils.perf import perf_enabled, ResourceMonitor, PerfLogger

# =========================
# Geometría / NMS duro (igual que LIVE)
# =========================
def _area(b): x1,y1,x2,y2=b; return max(0, x2-x1) * max(0, y2-y1)

def iou(a: Tuple[int,int,int,int], b: Tuple[int,int,int,int]) -> float:
    ax1, ay1, ax2, ay2 = a
    bx1, by1, bx2, by2 = b
    inter_x1 = max(ax1, bx1); inter_y1 = max(ay1, by1)
    inter_x2 = min(ax2, bx2); inter_y2 = min(ay2, by2)
    iw = max(0, inter_x2 - inter_x1); ih = max(0, inter_y2 - inter_y1)
    inter = iw * ih
    if inter <= 0: return 0.0
    ua = max(1, (ax2-ax1)*(ay2-ay1)); ub = max(1, (bx2-bx1)*(by2-by1))
    return inter / float(ua + ub - inter)

def nms(boxes, scores, iou_thr=0.5, alpha=0.8):
    """
    NMS duro con reponderación por área:
      adj_score = score / (area ** alpha)
    """
    if not boxes:
        return []
    areas = [max(1.0, float(_area(b))) for b in boxes]
    adj_scores = [float(s) / (a ** float(alpha)) for s, a in zip(scores, areas)]
    idxs = list(range(len(boxes)))
    idxs.sort(key=lambda i: adj_scores[i], reverse=True)
    keep = []
    while idxs:
        i = idxs.pop(0)
        keep.append(i)
        bx1, by1, bx2, by2 = boxes[i]
        remain = []
        for j in idxs:
            ax1, ay1, ax2, ay2 = boxes[j]
            inter_x1 = max(bx1, ax1); inter_y1 = max(by1, ay1)
            inter_x2 = min(bx2, ax2); inter_y2 = min(by2, ay2)
            iw = max(0, inter_x2 - inter_x1); ih = max(0, inter_y2 - inter_y1)
            inter = iw * ih
            if inter <= 0:
                remain.append(j); continue
            ua = max(1, (bx2 - bx1) * (by2 - by1)) + max(1, (ax2 - ax1) * (ay2 - ay1)) - inter
            if (inter / float(ua)) < iou_thr:
                remain.append(j)
        idxs = remain
    return keep

# =========================
# OCR helpers (full-frame y ROI)
# =========================
def _tess_config_str(psm: int) -> str:
    return f"-l {TESSERACT_LANGS} --oem {int(TESSERACT_OEM)} --psm {int(psm)} --dpi {int(OCR_DPI)} {build_tessdata_config()}"

def _prep_for_ocr_full(rgb: np.ndarray) -> tuple[np.ndarray, float]:
    """
    Escala el lado corto a OCR_FULLFRAME_MIN_DIM si hace falta.
    Devuelve (imagen_escalada, factor_escala_respecto_original).
    """
    h, w = rgb.shape[:2]
    short = min(h, w)
    if short >= int(OCR_FULLFRAME_MIN_DIM):
        return rgb, 1.0
    s = float(OCR_FULLFRAME_MIN_DIM) / float(max(1, short))
    new_w = int(round(w * s)); new_h = int(round(h * s))
    up = cv2.resize(rgb, (new_w, new_h), interpolation=cv2.INTER_CUBIC)
    return up, s

def run_ocr_fullframe_words(rgb: np.ndarray) -> dict:
    """
    OCR a nivel de palabra en toda la imagen (image_to_data).
    Retorna el dict estándar de pytesseract (Output.DICT) y añade "_scale".
    """
    img_up, s = _prep_for_ocr_full(rgb)
    gray = cv2.cvtColor(img_up, cv2.COLOR_RGB2GRAY)
    cfg = _tess_config_str(OCR_FULLFRAME_PSM)
    data = pytesseract.image_to_data(gray, config=cfg, output_type=pytesseract.Output.DICT)
    data["_scale"] = s
    return data

def run_ocr_pytesseract_roi(roi_rgb: np.ndarray, dyn_psm: int) -> str:
    """
    OCR por ROI (fallback si fuese necesario re-OCRizar alguna caja concreta).
    """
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
# Limpieza + validación OCR (idéntico a LIVE)
# -------------------------
_re_alnum   = re.compile(r"[A-Za-z0-9]")
_re_symbol  = re.compile(r"[^A-Za-z0-9\s]")
_re_repeat  = re.compile(r"^(.)\1{3,}$")  # 'aaaa', '!!!!!', '____'
_re_spaces  = re.compile(r"\s+")

# Léxico opcional simple (para filtrar ruido extremo si activas SIMPLE_LEXICON_CHECK)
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

def _normalize_unicode_spaces(text: str) -> str:
    t = unicodedata.normalize("NFC", text or "")
    t = t.replace("\x0c", "")
    t = _re_spaces.sub(" ", t).strip()
    return t

def _lexicon_ok(tokens: List[str]) -> bool:
    if not SIMPLE_LEXICON_CHECK:
        return True
    for tok in tokens:
        if tok.lower() in COMMON_WORDS:
            return True
    return False

def clean_ocr_text(text: str) -> tuple[str, bool, dict]:
    """
    Devuelve: (texto_limpio, es_valido, métricas/razón)
    """
    t = _normalize_unicode_spaces(text)
    if len(t) > OCR_MAX_CHARS:
        t = t[:OCR_MAX_CHARS]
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
    if not _lexicon_ok(tokens):
        return t, False, {"reason": "lexicon_fail", "tokens": tokens[:6]}
    return t, True, {"len": L, "alnum": alnum, "valid_ratio": valid_ratio, "symbol_ratio": symbol_ratio}

# =========================
# OCR estructuras
# =========================
@dataclass
class OCRWord:
    text: str
    bbox: Tuple[int,int,int,int]  # x1,y1,x2,y2 (coords originales)
    conf: float                   # 0..1

def _extract_words_from_data(data: dict) -> List[OCRWord]:
    """Convierte el dict de image_to_data a lista de palabras con bbox reescalado a tamaño original."""
    s = float(data.get("_scale", 1.0) or 1.0)
    words: List[OCRWord] = []
    n = len(data.get("text", []))
    for i in range(n):
        txt = (data["text"][i] or "").strip()
        if not txt:
            continue
        try:
            conf = float(data["conf"][i])
        except Exception:
            conf = -1.0
        if conf < 0:
            continue
        x, y, w, h = data["left"][i], data["top"][i], data["width"][i], data["height"][i]
        if w <= 1 or h <= 1:
            continue
        # Deshacer escala:
        if s != 1.0:
            x = int(round(x / s)); y = int(round(y / s))
            w = int(round(w / s)); h = int(round(h / s))
        words.append(
            OCRWord(
                text=txt,
                bbox=(x, y, x + w, y + h),
                conf=min(max(conf / 100.0, 0.0), 1.0),
            )
        )
    return words

def _group_words_into_lines(words: List[OCRWord], W: int, H: int,
                            max_vgap: int = TEXT_LINE_MAX_VGAP,
                            max_hgap: int = TEXT_LINE_MAX_HGAP) -> List[Tuple[Tuple[int,int,int,int], str, List[OCRWord]]]:
    """
    Agrupa palabras cercanas en líneas/cajas. Devuelve [(bbox_line, texto_concatenado, palabras_en_la_linea)].
    """
    if not words: return []
    words = sorted(words, key=lambda w: (w.bbox[1], w.bbox[0]))

    def v_center(b): return (b[1] + b[3]) // 2

    lines: List[List[OCRWord]] = []
    current: List[OCRWord] = [words[0]]

    for w in words[1:]:
        prev = current[-1]
        same_line = abs(v_center(prev.bbox) - v_center(w.bbox)) <= max_vgap and (w.bbox[0] - prev.bbox[2]) <= max_hgap
        if same_line:
            current.append(w)
        else:
            lines.append(current)
            current = [w]
    if current:
        lines.append(current)

    merged = []
    for line in lines:
        xs1, ys1, xs2, ys2 = zip(*[w.bbox for w in line])
        b = (min(xs1), min(ys1), max(xs2), max(ys2))
        text = " ".join(w.text for w in line)
        merged.append((b, text, line))
    return merged

# =========================
# Worker de auditoría (cola)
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
        self._model: Optional[MultimodalFasterRCNN_EfficientB0] = model  # puedes compartir instancia con LIVE
        self._use_amp = torch.cuda.is_available() and (str(self.device).startswith("cuda"))
        self._perf = perf_enabled()

    @pyqtSlot()
    def start_worker(self):
        """Inicializa Tesseract y el modelo multimodal con detector activado."""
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
        """Modelo con detector listo (init_detector=True) y pesos desde checkpoint si no se proporciona modelo."""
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
        """Carga robusta: admite {'model': sd}, {'state_dict': sd} o sd directo; quita 'module.'; strict=False."""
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

        missing, unexpected = self._model.load_state_dict(new_sd, strict=False)
        if missing:
            print(f"[audit] Aviso: faltan claves en state_dict ({len(missing)}) (strict=False).")
        if unexpected:
            print(f"[audit] Aviso: claves inesperadas en state_dict ({len(unexpected)}).")

    def _tune_detector_for_recall(self):
        """Relaja RPN/ROIHeads para más propuestas (igual que LIVE)."""
        det = getattr(self._model, "detector", None) or self._model
        try:
            roi = getattr(det, "roi_heads", None)
            if roi is not None:
                if hasattr(roi, "score_thresh"): roi.score_thresh = 0.0
                if hasattr(roi, "nms_thresh"):    roi.nms_thresh = 0.9
                if hasattr(roi, "detections_per_img"): roi.detections_per_img = 300
            rpn = getattr(det, "rpn", None)
            if rpn is not None:
                # top-N ampliados
                for attr in ("pre_nms_top_n", "post_nms_top_n"):
                    if hasattr(rpn, attr) and isinstance(getattr(rpn, attr), dict):
                        getattr(rpn, attr)["training"] = 4000
                        getattr(rpn, attr)["testing"]  = 2000
                if hasattr(rpn, "pre_nms_top_n_train"): rpn.pre_nms_top_n_train = 4000
                if hasattr(rpn, "pre_nms_top_n_test"):  rpn.pre_nms_top_n_test  = 4000
                if hasattr(rpn, "post_nms_top_n_train"): rpn.post_nms_top_n_train = 2000
                if hasattr(rpn, "post_nms_top_n_test"):  rpn.post_nms_top_n_test  = 2000
                if hasattr(rpn, "nms_thresh"):           rpn.nms_thresh = 0.9
            print("[audit] Detector relajado para recall: OK")
        except Exception as e:
            print(f"[audit] Aviso: no se pudo relajar el detector: {e}")

    @pyqtSlot()
    def start(self):  # alias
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
        """Detiene el hilo consumidor y vacía la cola sin abortar procesamiento en curso."""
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
    # =========================
    def _proposals_text_and_visual(self, rgb: np.ndarray, det) -> List[Tuple[Tuple[int,int,int,int], str]]:
        """
        1) OCR full-frame → palabras (bbox + texto)
        2) Líneas de texto (texto-primero) → ROIs con texto
        3) Visual: cajas del detector que cubran ≥ TEXT_MIN_WORDS_PER_ROI palabras → snap al hull de palabras
        4) Unimos y aplicamos NMS por longitud de texto (proxy de score)
        """
        H, W = rgb.shape[:2]

        # --- (1) OCR full-frame ---
        data = run_ocr_fullframe_words(rgb)
        words = _extract_words_from_data(data)

        # --- (2) Líneas de texto (texto-primero) ---
        line_rois = _group_words_into_lines(words, W, H)
        text_props: List[Tuple[Tuple[int,int,int,int], str]] = []
        for b, t, ws in line_rois:
            if len(ws) >= TEXT_MIN_WORDS_PER_ROI:
                text_props.append((b, t))

        # --- (3) Visual → snap por palabras cubiertas ---
        if det is not None and det.get('boxes') is not None:
            boxes = det['boxes'].detach().cpu().tolist()
            dscores = det.get('scores')
            dscores = dscores.detach().cpu().tolist() if dscores is not None else [1.0] * len(boxes)
            vis_boxes, vis_scores = [], []
            for (x1, y1, x2, y2), s in zip(boxes, dscores):
                xi1, yi1, xi2, yi2 = map(int, (x1, y1, x2, y2))
                if xi1 >= xi2 or yi1 >= yi2:
                    continue
                xi1 = max(0, min(xi1, W - 1)); xi2 = max(0, min(xi2, W - 1))
                yi1 = max(0, min(yi1, H - 1)); yi2 = max(0, min(yi2, H - 1))
                vis_boxes.append((xi1, yi1, xi2, yi2))
                vis_scores.append(float(s))

            # NMS preliminar para no saturar
            if vis_boxes:
                keep_idx = nms(vis_boxes, vis_scores, iou_thr=float(NMS_IOU), alpha=0.8)
                vis_boxes = [vis_boxes[i] for i in keep_idx]

            # Filtrar por cobertura de palabras y snap al hull
            for vb in vis_boxes:
                covered = [w for w in words if iou(vb, w.bbox) >= float(TEXT_FUSE_IOU_WORD)]
                if len(covered) < TEXT_MIN_WORDS_PER_ROI:
                    continue
                xs1, ys1, xs2, ys2 = zip(*[w.bbox for w in covered])
                hb = (min(xs1), min(ys1), max(xs2), max(ys2))
                covered_sorted = sorted(covered, key=lambda w: (w.bbox[1], w.bbox[0]))
                text = " ".join(w.text for w in covered_sorted)
                text_props.append((hb, text))

        # --- (4) NMS y límite K ---
        if not text_props:
            return []
        boxes = [b for (b, _) in text_props]
        scores = [min(len(t), 100) / 100.0 for (_, t) in text_props]  # proxy: más texto → más representativo
        keep = nms(boxes, scores, iou_thr=float(NMS_IOU), alpha=0.5)
        fused = [text_props[i] for i in keep]

        k = int(MAX_ROIS_PER_FRAME) if MAX_ROIS_PER_FRAME else 100
        if k > 0 and len(fused) > k:
            order = sorted(range(len(fused)), key=lambda i: len(fused[i][1]), reverse=True)[:k]
            fused = [fused[i] for i in order]
        if DEBUG_OCR_PRINTS:
            print(f"[audit/fuse] líneas OCR: {len(line_rois)} | props finales: {len(fused)}")
        return fused

    # =========================
    # Paso 3) Filtro de texto (duro si ALLOW_NO_TEXT=False)
    # =========================
    def _filter_texts(self, props: List[Tuple[Tuple[int,int,int,int], str]]) -> List[Tuple[Tuple[int,int,int,int], str]]:
        out = []
        discards = []
        for b, t in props:
            t_clean, ok, info = clean_ocr_text(t)
            if ok or ALLOW_NO_TEXT:
                out.append((b, t_clean))
            else:
                discards.append(info.get("reason", "unk"))
        if DEBUG_OCR_PRINTS and discards:
            from collections import Counter
            print(f"[ocr/filter] descartes: {dict(Counter(discards))}")
        return out

    # =========================
    # Paso 4) Clasificación multimodal
    # =========================
    def _crop(self, rgb: np.ndarray, box: Tuple[int,int,int,int]) -> np.ndarray:
        x1,y1,x2,y2 = box
        H,W = rgb.shape[:2]
        x1=max(0,min(x1,W-1)); x2=max(0,min(x2,W-1))
        y1=max(0,min(y1,H-1)); y2=max(0,min(y2,H-1))
        if x2<=x1 or y2<=y1: return np.zeros((0,0,3), dtype=np.uint8)
        return rgb[y1:y2, x1:x2, :]

    @torch.inference_mode()
    def _classify(self, rgb: np.ndarray, pairs: List[Tuple[Tuple[int,int,int,int], str]]) -> List[Tuple[Tuple[int,int,int,int], int, float, str]]:
        crops = []
        texts = []
        for box, t in pairs:
            roi = self._crop(rgb, box)
            roi_res = cv2.resize(roi, (IMAGE_CROP_SIZE, IMAGE_CROP_SIZE), interpolation=cv2.INTER_AREA)
            crops.append(torch.from_numpy(roi_res).permute(2, 0, 1).float() / 255.0)
            texts.append(t)
        if not crops:
            return []
        device_eff = self.device if (str(self.device).startswith("cuda") and torch.cuda.is_available()) else torch.device("cpu")
        logits = self._model.mm_infer(crops, texts, device=device_eff)
        probs = torch.softmax(logits, dim=1)
        scores, labels = torch.max(probs, dim=1)
        out = []
        for (box, t), lab, sc in zip(pairs, labels.tolist(), scores.tolist()):
            out.append((box, int(lab), float(sc), t))
        return out

    # =========================
    # Paso 5) NMS final (post-clasificación)
    # =========================
    def _post_nms(self, preds: List[Tuple[Tuple[int,int,int,int], int, float, str]]) -> List[Tuple[Tuple[int,int,int,int], int, float, str]]:
        if not preds:
            return []
        pre_boxes  = [p[0] for p in preds]
        pre_scores = [p[2] for p in preds]
        keep_idx = nms(pre_boxes, pre_scores, iou_thr=float(NMS_IOU), alpha=0.8)
        return [preds[i] for i in keep_idx]

    # =========================
    # Orquestación por imagen
    # =========================
    def _process_one(self, pil_img: Image.Image):
        rgb = np.asarray(pil_img.convert("RGB"), dtype=np.uint8)

        mon = ResourceMonitor(device=str(self.device)) if self._perf else None
        if mon is not None:
            mon.start()
        t_all = __import__('time').perf_counter()

        # (1) Detección visual
        t1 = __import__('time').perf_counter()
        det  = self._detect(pil_img)
        t_detect = (__import__('time').perf_counter() - t1) * 1000.0

        # (2) Propuestas texto-primero + fusión con visual
        t2 = __import__('time').perf_counter()
        rois_txt = self._proposals_text_and_visual(rgb, det)    # [(bbox,text)]
        t_props = (__import__('time').perf_counter() - t2) * 1000.0

        if not rois_txt:
            elapsed_ms = (__import__('time').perf_counter() - t_all) * 1000.0
            if self._perf:
                data = {
                    'elapsed_ms': round(elapsed_ms, 3),
                    'steps_ms': {'detect': round(t_detect, 3), 'props_fusion': round(t_props, 3)},
                    'counts': {'rois_total': 0, 'text_kept': 0, 'final': 0},
                }
                if mon is not None:
                    mon.stop(); data['resources'] = mon.summary()
                PerfLogger.log_event('audit_image_done', data)
            return (pil_img, [])

        # (3) Filtro de texto
        t3 = __import__('time').perf_counter()
        pairs = self._filter_texts(rois_txt)                    # [(bbox,text)]
        t_filter = (__import__('time').perf_counter() - t3) * 1000.0

        if not pairs:
            elapsed_ms = (__import__('time').perf_counter() - t_all) * 1000.0
            if self._perf:
                data = {
                    'elapsed_ms': round(elapsed_ms, 3),
                    'steps_ms': {'detect': round(t_detect, 3), 'props_fusion': round(t_props, 3), 'text_filter': round(t_filter, 3)},
                    'counts': {'rois_total': len(rois_txt), 'text_kept': 0, 'final': 0},
                }
                if mon is not None:
                    mon.stop(); data['resources'] = mon.summary()
                PerfLogger.log_event('audit_image_done', data)
            return (pil_img, [])

        # (4) Clasificación multimodal
        t4 = __import__('time').perf_counter()
        preds = self._classify(rgb, pairs)                      # [(bbox,cls_id,score,text)]
        t_class = (__import__('time').perf_counter() - t4) * 1000.0

        if not preds:
            elapsed_ms = (__import__('time').perf_counter() - t_all) * 1000.0
            if self._perf:
                data = {
                    'elapsed_ms': round(elapsed_ms, 3),
                    'steps_ms': {'detect': round(t_detect, 3), 'props_fusion': round(t_props, 3), 'text_filter': round(t_filter, 3), 'class': round(t_class, 3)},
                    'counts': {'rois_total': len(rois_txt), 'text_kept': len(pairs), 'final': 0},
                }
                if mon is not None:
                    mon.stop(); data['resources'] = mon.summary()
                PerfLogger.log_event('audit_image_done', data)
            return (pil_img, [])

        # (5) NMS final + mapeo de etiquetas
        t5 = __import__('time').perf_counter()
        final_preds = self._post_nms(preds)
        t_nms = (__import__('time').perf_counter() - t5) * 1000.0

        # Formato final solicitado: (bbox, label_str, score_float, text_str)
        results = []
        for b, cls_id, sc, t in final_preds:
            results.append((b, LABELS.get(int(cls_id), str(cls_id)), float(sc), t))

        elapsed_ms = (__import__('time').perf_counter() - t_all) * 1000.0
        if self._perf:
            data = {
                'elapsed_ms': round(elapsed_ms, 3),
                'steps_ms': {
                    'detect': round(t_detect, 3),
                    'props_fusion': round(t_props, 3),
                    'text_filter': round(t_filter, 3),
                    'class': round(t_class, 3),
                    'post_nms': round(t_nms, 3),
                },
                'counts': {'rois_total': len(rois_txt), 'text_kept': len(pairs), 'final': len(results)},
            }
            if mon is not None:
                mon.stop(); data['resources'] = mon.summary()
            PerfLogger.log_event('audit_image_done', data)

        return (pil_img, results)
