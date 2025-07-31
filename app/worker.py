"""
Thread worker para capturar pantalla, hacer OCR y clasificación multimodal.
Se aísla de la UI para que pueda evolucionar (batch-size, FPS, etc.) sin tocar la vista.
"""
from __future__ import annotations
from typing import List, Tuple
from threading import Thread
from queue import Queue, Empty, Full
import time

import cv2
import mss
import numpy as np
import pytesseract
import torch
from PIL import Image
from PyQt6.QtCore import QObject, pyqtSignal, pyqtSlot
from torchvision.transforms import Compose, Resize, ToTensor
from torchvision.transforms.functional import to_tensor

from .constants import DEVICE, CONFIDENCE_THRESHOLD, LABELS
from train.model import MultimodalFasterRCNN_EfficientB0

class InferenceWorker(QObject):
    """Ejecuta el bucle de inferencia dentro de su propio QThread."""
    # Emite un Tuple[pil_img, detections] o ["no_regions"] si no hay resultados
    result_ready = pyqtSignal(object)

    def __init__(self, model: MultimodalFasterRCNN_EfficientB0, interval_ms: int = 2000) -> None:
        super().__init__()
        self.model = model
        self.interval_ms = interval_ms
        self.running = True
        # Transformación base para crops de ROI
        self.crop_transform = Compose([Resize((224, 224)), ToTensor()])

        # Queues para pipeline (captura -> OCR -> inferencia)
        self._capture_queue: Queue = Queue(maxsize=1)
        self._ocr_queue: Queue = Queue(maxsize=1)

        # Hilos de procesamiento por etapas
        self._ocr_thread = Thread(target=self._ocr_loop, daemon=True)
        self._infer_thread = Thread(target=self._infer_loop, daemon=True)
        self._ocr_thread.start()
        self._infer_thread.start()

    # ---------- MÉTODO PRINCIPAL (se conecta al QTimer) ----------
    @pyqtSlot()
    def run(self) -> None:
        """Captura la pantalla y la envía al pipeline."""
        if not self.running:
            return

        pil_img, frame = self._grab_screen()
        try:
            self._capture_queue.put_nowait((pil_img, frame))
        except Full:
            # Si la cola está llena descartamos la captura para mantener el ritmo
            pass

    # ------------------------ Helpers internas ------------------------
    def _grab_screen(self) -> Tuple[Image.Image, np.ndarray]:
        with mss.mss() as sct:
            monitor = sct.monitors[1]
            raw = sct.grab(monitor)
        frame = np.array(raw)[:, :, :3]                      # BGRA → BGR
        pil_img = Image.fromarray(frame).convert("RGB")
        return pil_img, frame

    def _extract_ocr_regions(self, frame: np.ndarray):
        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        data = pytesseract.image_to_data(gray, output_type=pytesseract.Output.DICT,
                                         config='--oem 3 --psm 6')
        return [((l, t, l + w, t + h), txt.strip())
                for l, t, w, h, txt in zip(data["left"], data["top"],
                                           data["width"], data["height"],
                                           data["text"]) if txt.strip()]

    def _prepare_region_crops(self, frame, detections, ocr_regions):
        crops, texts, valid_boxes = [], [], []
        for box in detections["boxes"].cpu():
            x1, y1, x2, y2 = map(int, box.tolist())
            crop = frame[y1:y2, x1:x2]
            if min(crop.shape[:2]) < 5:       # descartar regiones diminutas
                continue
            crops.append(self.crop_transform(Image.fromarray(cv2.cvtColor(crop, cv2.COLOR_BGR2RGB))))
            texts.append(" ".join(t for (ox1, oy1, ox2, oy2), t in ocr_regions
                                  if ox1 >= x1 and oy1 >= y1 and ox2 <= x2 and oy2 <= y2))
            valid_boxes.append((x1, y1, x2, y2))
        return valid_boxes, crops, texts

    def _run_detector(self, pil_img: Image.Image):
        """Ejecuta el detector base del modelo."""
        with torch.no_grad():
            return self.model.detector([to_tensor(pil_img).to(DEVICE)])[0]

    def _classify_regions(self, crops: List[torch.Tensor], texts: List[str]):
        """Clasifica cada región combinando imagen y texto."""
        outputs = self.model.mm_infer(crops, texts)
        probs = torch.softmax(outputs, dim=1)
        scores, pred_labels = torch.max(probs, dim=1)
        return pred_labels, scores

    def _build_results(self, valid_boxes, pred_labels, scores, texts):
        """Convierte los índices en nombres de clase y filtra por confianza."""
        result = []
        for box, label, score, text in zip(valid_boxes, pred_labels, scores, texts):
            if score.item() >= CONFIDENCE_THRESHOLD and label.item() < 13:
                result.append((box, LABELS[label.item()], score.item(), text))
        return result

    # -------------------------- Loops de pipeline --------------------------
    def _ocr_loop(self):
        """Extrae texto de las capturas y las pasa a la etapa de inferencia."""
        while True:
            if not self.running:
                time.sleep(0.05)
                continue
            try:
                pil_img, frame = self._capture_queue.get(timeout=0.1)
            except Empty:
                continue
            ocr_regions = self._extract_ocr_regions(frame)
            self._ocr_queue.put((pil_img, frame, ocr_regions))

    def _infer_loop(self):
        """Realiza detección y clasificación multimodal."""
        while True:
            if not self.running:
                time.sleep(0.05)
                continue
            try:
                pil_img, frame, ocr_regions = self._ocr_queue.get(timeout=0.1)
            except Empty:
                continue

            detections = self._run_detector(pil_img)
            valid_boxes, crops, texts = self._prepare_region_crops(frame, detections, ocr_regions)
            if not crops:
                self.result_ready.emit(["no_regions"])
                continue

            pred_labels, scores = self._classify_regions(crops, texts)
            result = self._build_results(valid_boxes, pred_labels, scores, texts)
            self.result_ready.emit(["no_regions"] if not result else (pil_img, result))
