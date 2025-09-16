# audit_worker.py
# -*- coding: utf-8 -*-
"""
AuditQueueWorker - audit mode aligned with the live vigilance pipeline.
- OCR full frame -> words -> lines/blocks (text-first proposals)
- Visual refinement per block (edge/MSER/consensus) -> visual support score
- Dual crop (visual + OCR) -> mm_infer -> fusion via gating/boost
- Class thresholds + NMS produce (box, label, score, text)

The audit worker shares the exact inference pipeline with vigilance_thread,
without temporal stability because images are processed independently.
"""

from __future__ import annotations
import os, queue, threading
from typing import Optional, Dict, Any

import numpy as np
import torch
from PIL import Image
from PyQt6.QtCore import QObject, pyqtSignal, pyqtSlot


# =========================
# Carga de constants
# =========================
from config import constants as C
from inference.vigilance_thread import generate_proposals, classify_proposals, apply_thresholds, nms

# Dispositivos / etiquetas
DEVICE                    = C.DEVICE
LABELS                    = C.LABELS
NMS_IOU                   = C.NMS_IOU

from config.ocr_setup import configure_tesseract
from model import MultimodalFasterRCNN_EfficientB0
from utils.perf import perf_enabled, ResourceMonitor, PerfLogger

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
    def _crop(self, rgb: np.ndarray, b: C.BBox) -> np.ndarray:
        x1,y1,x2,y2 = b
        H,W = rgb.shape[:2]
        x1=max(0,min(x1,W-1)); x2=max(0,min(x2,W-1))
        y1=max(0,min(y1,H-1)); y2=max(0,min(y2,H-1))
        if x2<=x1 or y2<=y1: return np.zeros((0,0,3), dtype=np.uint8)
        return rgb[y1:y2, x1:x2, :]

    @torch.inference_mode()
    def _process_one(self, pil_img: Image.Image):
        rgb = np.asarray(pil_img.convert("RGB"), dtype=np.uint8)

        mon = ResourceMonitor(device=str(self.device)) if self._perf else None
        if mon is not None: mon.start()
        t_all = __import__("time").perf_counter()

        t_props_start = __import__("time").perf_counter()
        props = generate_proposals(rgb)
        t_props = (__import__("time").perf_counter() - t_props_start) * 1000.0
        if not props:
            elapsed_ms = (__import__("time").perf_counter() - t_all) * 1000.0
            if self._perf:
                data = {"elapsed_ms": round(elapsed_ms, 3),
                        "steps_ms": {"props": round(t_props, 3)},
                        "counts": {"rois_total": 0, "final": 0}}
                if mon is not None: mon.stop(); data["resources"] = mon.summary()
                PerfLogger.log_event("audit_image_done", data, extra={"mode": "AUDIT", "empty": True})
            return (pil_img, [])

        t_cls_start = __import__("time").perf_counter()
        cls_ids, probs, fallback = classify_proposals(self._model, rgb, props, self.device, self._use_amp)
        if fallback:
            self._use_amp = False
        t_class = (__import__("time").perf_counter() - t_cls_start) * 1000.0

        prelim = apply_thresholds(props, cls_ids, probs)
        if not prelim:
            elapsed_ms = (__import__("time").perf_counter() - t_all) * 1000.0
            if self._perf:
                data = {"elapsed_ms": round(elapsed_ms, 3),
                        "steps_ms": {"props": round(t_props, 3), "classify": round(t_class, 3)},
                        "counts": {"rois_total": len(props), "final": 0}}
                if mon is not None: mon.stop(); data["resources"] = mon.summary()
                PerfLogger.log_event("audit_image_done", data, extra={"mode": "AUDIT", "empty_thr": True})
            return (pil_img, [])

        t_nms_start = __import__("time").perf_counter()
        nms_boxes = [p[0] for p in prelim]
        nms_scores = [p[2] for p in prelim]
        keep_idx = nms(nms_boxes, nms_scores, iou_thr=float(NMS_IOU))
        final = [prelim[i] for i in keep_idx]
        t_post = (__import__("time").perf_counter() - t_nms_start) * 1000.0

        elapsed_ms = (__import__("time").perf_counter() - t_all) * 1000.0
        if self._perf:
            data = {"elapsed_ms": round(elapsed_ms, 3),
                    "steps_ms": {"props": round(t_props, 3), "classify": round(t_class, 3), "post": round(t_post, 3)},
                    "counts": {"rois_total": len(props), "final": len(final)}}
            if mon is not None: mon.stop(); data["resources"] = mon.summary()
            PerfLogger.log_event("audit_image_done", data, extra={"mode": "AUDIT"})
        return (pil_img, final)
