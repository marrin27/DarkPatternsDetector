# audit_worker.py
# -*- coding: utf-8 -*-
"""
AuditQueueWorker — Modo Auditoría
----------------------------------
Mismo pipeline de inferencia y ROIs que vigilance_thread.py, línea por línea
(detección → propuestas → OCR por ROI → clasificación multimodal →
filtro por confianza → NMS final), pero adaptado a procesar imágenes encoladas
(bajo demanda) y emitir señales con el resultado.

Claves:
- Sin TrOCR. Solo pytesseract con timeout por ROI.
- Umbral de confianza normalizado (80 → 0.80 si llega en porcentaje).
- Filtro de texto ≥2 alfanuméricos salvo ALLOW_NO_TEXT.
- NMS idéntico al de vigilance (funciones iou/nms copiadas).
- Misma preparación de crops y normalización (resize a IMAGE_CROP_SIZE + /255).
"""

from __future__ import annotations
import queue, threading, re
from typing import List, Tuple, Optional

import cv2
import numpy as np
import torch
from PIL import Image
from PyQt6.QtCore import QObject, pyqtSignal, pyqtSlot
import pytesseract

# =========================
# Carga directa de constants (igual que vigilance_thread.py)
# =========================
from config import constants as C

DEVICE                    = C.DEVICE
CONFIDENCE_THRESHOLD      = float(C.CONFIDENCE_THRESHOLD)
# normaliza si viene en % (80 → 0.8), igual que en vigilance_thread.py
if CONFIDENCE_THRESHOLD > 1.0:
    CONFIDENCE_THRESHOLD /= 100.0

LABELS                    = dict(C.LABELS)
ALLOW_NO_TEXT             = bool(C.ALLOW_NO_TEXT)
TESSERACT_TIMEOUT_PER_ROI = float(C.TESSERACT_TIMEOUT_PER_ROI)
DOWNSCALE_FOR_DETECT      = float(C.DOWNSCALE_FOR_DETECT)
NMS_IOU                   = float(C.NMS_IOU)
IMAGE_CROP_SIZE           = int(C.IMAGE_CROP_SIZE)
TESSERACT_LANGS           = str(C.TESSERACT_LANGS)
TESSERACT_OEM             = int(C.TESSERACT_OEM)
TESSERACT_PSM             = int(C.TESSERACT_PSM)
OCR_DPI                   = int(C.OCR_DPI)

# Opcionales (mismos mínimos que vigilance_thread.py)
try:
    OCR_UPSCALE_MIN_DIM = int(C.OCR_UPSCALE_MIN_DIM)
except Exception:
    OCR_UPSCALE_MIN_DIM = 96
try:
    MAX_TEXT_CHARS_PER_ROI = int(C.MAX_TEXT_CHARS_PER_ROI)
except Exception:
    MAX_TEXT_CHARS_PER_ROI = 512
try:
    DEBUG_OCR_PRINTS = bool(C.DEBUG_OCR_PRINTS)
except Exception:
    DEBUG_OCR_PRINTS = True
try:
    MAX_ROIS_PER_FRAME = int(C.MAX_DETECTIONS)
except Exception:
    MAX_ROIS_PER_FRAME = 50

from config.ocr_setup import configure_tesseract, build_tessdata_config
from model import MultimodalFasterRCNN_EfficientB0


# =========================
# Geometría / NMS (copiado de vigilance_thread.py)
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
# OCR helpers (copiado/adaptado)
# =========================
def _tess_config_str(psm: int) -> str:
    return f"-l {TESSERACT_LANGS} --oem {int(TESSERACT_OEM)} --psm {int(psm)} --dpi {int(OCR_DPI)} {build_tessdata_config()}"

def run_ocr_pytesseract_once(roi_rgb: np.ndarray, dyn_psm: int) -> str:
    """OCR por ROI con timeout, reescalado mínimo y limpieza final (igual criterio que en vigilance)."""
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
# Worker (cola de auditoría)
# =========================
class AuditQueueWorker(QObject):
    """
    Procesa imágenes encoladas y emite:
      - processed(seq_id:int, result: tuple[PIL.Image, list[ (box,label,score,text) ] ])
      - queue_empty() cuando se vacía la cola
      - error(str)
      - ready() tras inicializar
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

    @pyqtSlot()
    def start_worker(self):
        """Inicializa Tesseract y el modelo multimodal con detector activado (igual que en vigilancia)."""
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
            # fallback a CPU si algo falla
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
        self._q.put((seq_id, pil_img))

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
                seq_id, pil_img = self._q.get(timeout=0.1)
            except queue.Empty:
                if self._pending == 0 and not self._last_empty:
                    self._last_empty = True
                    self.queue_empty.emit()
                continue
            try:
                self._last_empty = False
                result = self._process_one(pil_img)
                self.processed.emit(seq_id, result)
            except Exception as e:
                import traceback
                self.error.emit(traceback.format_exc() or str(e))
            finally:
                with self._pending_lock:
                    self._pending = max(0, self._pending - 1)

    # =========================
    # Paso 1) Detección (idéntico criterio a vigilancia)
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
            # fallback robusto a CPU si falla AMP/CUDA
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
        """Cajas del detector → NMS → top-K por área. Sin filtro por área mínima (igual que vigilancia)."""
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
            # mismo criterio que vigilancia: por área (desc)
            rois = sorted(rois, key=lambda b: (b[2] - b[0]) * (b[3] - b[1]), reverse=True)[:k]
        return rois

    # =========================
    # Paso 3) OCR por ROI (pytesseract con timeout)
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
            txt = (txt or "").strip()
            if len(txt) > int(MAX_TEXT_CHARS_PER_ROI):
                txt = txt[:int(MAX_TEXT_CHARS_PER_ROI)]
            if DEBUG_OCR_PRINTS:
                tlog = (txt[:120] + "…") if len(txt) > 120 else txt
                print(f"[ocr/audit] roi#{i} {w}x{h} -> {repr(tlog)}")
            texts.append(txt)
        return texts

    # =========================
    # Paso 4) Clasificación multimodal (mm_infer)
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
    # Paso 5) Filtro por confianza + NMS final (idéntico a vigilancia)
    # =========================
    def _process_one(self, pil_img: Image.Image):
        rgb = np.asarray(pil_img.convert("RGB"), dtype=np.uint8)

        # Detección
        det  = self._detect(pil_img)

        # ROIs
        rois = self._collect_rois(rgb, det)
        if DEBUG_OCR_PRINTS:
            print(f"[audit] propuestas total={len(rois)}")
        if not rois:
            return pil_img, []

        # OCR
        texts = self._ocr_rois(rgb, rois)

        # Filtro por texto ≥2 alfanuméricos (salvo ALLOW_NO_TEXT)
        keep = []
        for i, t in enumerate(texts):
            if ALLOW_NO_TEXT:
                keep.append(i)
            else:
                if len(re.findall(r"[A-Za-z0-9]", t or "")) >= 2:
                    keep.append(i)
        rois  = [rois[i]  for i in keep]
        texts = [texts[i] for i in keep]
        if not rois:
            return pil_img, []

        # Clasificación multimodal
        crops = self._prepare_crops(rgb, rois)
        cls_ids, mm_scores = self._classify(crops, texts)

        # Filtro por confianza + NMS final
        fused=[]
        for box, cid, ms, t in zip(rois, cls_ids, mm_scores, texts):
            if ms >= CONFIDENCE_THRESHOLD:
                label = LABELS.get(int(cid), str(cid))  # etiqueta textual
                fused.append((box, label, float(ms), t))

        if not fused:
            return pil_img, []

        pre_boxes  = [p[0] for p in fused]
        pre_scores = [p[2] for p in fused]
        keep_idx = nms(pre_boxes, pre_scores, iou_thr=float(NMS_IOU))
        final = [fused[i] for i in keep_idx]

        return pil_img, final
