"""
Pipeline paralelo con 4 etapas (captura → detección → OCR → clasificación)
con medición de tiempos detallada.

⚙️ **Nueva característica** (v 1.3 – 07‑ago‑2025)
    * Se añade *profiling* por etapa: `capture_ms`, `detect_ms`, `ocr_ms`,
      `clf_ms`, y `total_ms`.
    * El diccionario emitido por la señal `result_ready` incluye ahora
      `profile` y `elapsed` (alias de `total_ms`).
    * Se imprime en consola un resumen estilo:
      `[PROFILE] capture: 5.3 ms | detect: 92.7 ms | ocr: 37.9 ms | clf: 8.1 ms | total: 144.0 ms`

Esto permite verificar el *throughput* de cada etapa sin tocar `overlay_view.py`;
no obstante, allí también puedes leer `data["profile"]` si quieres mostrarlo
GUI.
"""

from __future__ import annotations

import time
from typing import List, Tuple
from threading import Thread, Event
from queue import Queue, Empty, Full

import cv2
import mss
import numpy as np
import pytesseract
import torch
from PIL import Image
from PyQt6.QtCore import QObject, pyqtSignal, pyqtSlot
from torchvision.transforms import Compose, Resize, ToTensor
from torchvision.transforms.functional import to_tensor

from .constants import DEVICE, CONFIDENCE_THRESHOLD, LABELS  # type: ignore
from train.model import MultimodalFasterRCNN_EfficientB0      # type: ignore

# --------------------------- Constantes ---------------------------
QUEUE_SIZE   = 2
CAPTURE_WAIT = 0.001  # pausa mínima cuando la cola de captura está llena


class InferenceWorker(QObject):
    """Pipeline de inferencia multimodal con *profiling* de tiempos por etapa."""

    result_ready = pyqtSignal(object)  # Dict con 'result', 'elapsed', 'profile'

    def __init__(self, model: MultimodalFasterRCNN_EfficientB0,
                 interval_ms: int = 350) -> None:
        super().__init__()
        self.model        = model
        self.interval_ms  = interval_ms
        self.running      = True
        self.stop_event   = Event()

        self.crop_tf = Compose([Resize((224, 224)), ToTensor()])

        # Colas del pipeline
        self.capture_queue: Queue = Queue(maxsize=QUEUE_SIZE)
        self.detect_queue:  Queue = Queue(maxsize=QUEUE_SIZE)
        self.ocr_queue:     Queue = Queue(maxsize=QUEUE_SIZE)
        self.clf_queue:     Queue = Queue(maxsize=QUEUE_SIZE)

        # Lanzamiento de hilos
        self.threads: List[Thread] = [
            Thread(target=self.capture_worker, daemon=True, name="CaptureThread"),
            Thread(target=self.detect_worker,  daemon=True, name="DetectThread"),
            Thread(target=self.ocr_worker,     daemon=True, name="OCRThread"),
            Thread(target=self.clf_worker,     daemon=True, name="ClfThread"),
        ]
        for th in self.threads:
            print(f"[DEBUG] Lanzando hilo: {th.name}")
            th.start()

    # --------------------------- API PyQt ---------------------------
    @pyqtSlot()
    def run(self) -> None:
        if not self.running or self.stop_event.is_set():
            return

        t0 = time.perf_counter()
        pil_img, frame = self._grab_screen()
        profile = {}
        profile['capture_ms'] = (time.perf_counter() - t0) * 1000
        try:
            # pasamos t0 para tiempo total y el dict profile para acumular
            self.capture_queue.put_nowait((pil_img, frame, t0, profile))
        except Full:
            time.sleep(CAPTURE_WAIT)

    def stop(self) -> None:
        self.running = False
        self.stop_event.set()
        for th in self.threads:
            th.join(timeout=1)

    # ----------------------- Helpers internos -----------------------
    def _grab_screen(self) -> Tuple[Image.Image, np.ndarray]:
        with mss.mss() as sct:
            monitor = sct.monitors[1]
            raw = sct.grab(monitor)
        frame = np.array(raw)[:, :, :3]
        pil_img = Image.fromarray(frame).convert("RGB")
        return pil_img, frame

    def _extract_ocr_regions(self, frame: np.ndarray):
        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        data = pytesseract.image_to_data(gray, output_type=pytesseract.Output.DICT,
                                         config='--oem 3 --psm 6')
        return [((l, t, l + w, t + h), txt.strip())
                for l, t, w, h, txt in zip(data['left'], data['top'],
                                           data['width'], data['height'],
                                           data['text']) if txt.strip()]

    def _prepare_region_crops(self, frame, detections, ocr_regions):
        crops, texts, valid_boxes = [], [], []
        for box in detections['boxes'].cpu():
            x1, y1, x2, y2 = map(int, box.tolist())
            crop = frame[y1:y2, x1:x2]
            if min(crop.shape[:2]) < 5:
                continue
            crops.append(self.crop_tf(Image.fromarray(cv2.cvtColor(crop, cv2.COLOR_BGR2RGB))))
            texts.append(' '.join(t for (ox1, oy1, ox2, oy2), t in ocr_regions
                                   if ox1 >= x1 and oy1 >= y1 and ox2 <= x2 and oy2 <= y2))
            valid_boxes.append((x1, y1, x2, y2))
        return valid_boxes, crops, texts

    def _run_detector(self, pil_img: Image.Image):
        with torch.no_grad():
            return self.model.detector([to_tensor(pil_img).to(DEVICE)])[0]

    def _classify_regions(self, crops: List[torch.Tensor], texts: List[str]):
        outputs = self.model.mm_infer(crops, texts)
        probs = torch.softmax(outputs, dim=1)
        scores, pred_labels = torch.max(probs, dim=1)
        return pred_labels, scores

    def _build_results(self, valid_boxes, pred_labels, scores, texts):
        results = []
        for box, label, score, text in zip(valid_boxes, pred_labels, scores, texts):
            if score.item() >= CONFIDENCE_THRESHOLD and label.item() < len(LABELS):
                results.append((box, LABELS[label.item()], score.item(), text))
        return results

    # ---------------------- Workers del pipeline ----------------------
    def capture_worker(self):
        while not self.stop_event.is_set():
            try:
                item = self.capture_queue.get(timeout=0.1)  # (pil_img, frame, t0, profile)
                self.detect_queue.put(item)
            except Empty:
                continue

    def detect_worker(self):
        while not self.stop_event.is_set():
            try:
                pil_img, frame, t0, profile = self.detect_queue.get(timeout=0.1)
            except Empty:
                continue

            t_detect_start = time.perf_counter()
            detections = self._run_detector(pil_img)
            profile['detect_ms'] = (time.perf_counter() - t_detect_start) * 1000
            self.ocr_queue.put((pil_img, frame, detections, t0, profile))

    def ocr_worker(self):
        while not self.stop_event.is_set():
            try:
                pil_img, frame, detections, t0, profile = self.ocr_queue.get(timeout=0.1)
            except Empty:
                continue

            t_ocr_start = time.perf_counter()
            ocr_regions = self._extract_ocr_regions(frame)
            profile['ocr_ms'] = (time.perf_counter() - t_ocr_start) * 1000
            self.clf_queue.put((pil_img, frame, detections, ocr_regions, t0, profile))

    def clf_worker(self):
        while not self.stop_event.is_set():
            try:
                pil_img, frame, detections, ocr_regions, t0, profile = self.clf_queue.get(timeout=0.1)
            except Empty:
                continue

            t_clf_start = time.perf_counter()
            valid_boxes, crops, texts = self._prepare_region_crops(frame, detections, ocr_regions)
            if crops:
                pred_labels, scores = self._classify_regions(crops, texts)
                detections_ready = self._build_results(valid_boxes, pred_labels, scores, texts)
            else:
                detections_ready = []
            profile['clf_ms'] = (time.perf_counter() - t_clf_start) * 1000

            total_ms = (time.perf_counter() - t0) * 1000
            profile['total_ms'] = total_ms

            # ---------- Emite señal con profiling ----------
            self.result_ready.emit({
                'result': ["no_regions"] if not detections_ready else (pil_img, detections_ready),
                'elapsed': total_ms,
                'profile': profile
            })

            # ---------- Log en consola ----------
            print(
                f"[PROFILE] capture: {profile.get('capture_ms', 0):.1f} ms | "
                f"detect: {profile.get('detect_ms', 0):.1f} ms | "
                f"ocr: {profile.get('ocr_ms', 0):.1f} ms | "
                f"clf: {profile.get('clf_ms', 0):.1f} ms | "
                f"total: {total_ms:.1f} ms"
            )
