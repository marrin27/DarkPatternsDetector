"""
Pipeline paralelo con 4 etapas usando queue.Queue + threading.Thread:
- Captura de pantalla
- Detección visual (Faster R-CNN)
- OCR por ROI (paralelo, robusto y controlado)
- Clasificación multimodal

@author: Mario Rincón Sanz
@version: 1.0
"""

from __future__ import annotations
from typing import List, Tuple
import time
import cv2
import mss
import numpy as np
import pytesseract
import concurrent.futures
import torch
from PIL import Image
from PyQt6.QtCore import QObject, pyqtSignal, pyqtSlot
from torchvision.transforms import Compose, Resize, ToTensor
from torchvision.transforms.functional import to_tensor

from .constants import DEVICE, CONFIDENCE_THRESHOLD, LABELS
from train.model import MultimodalFasterRCNN_EfficientB0

import threading
import queue

QUEUE_SIZE = 2
OCR_THREADS = 4  # Número de hilos OCR paralelo recomendados para la mayoría de CPUs

class InferenceWorker(QObject):
    """Ejecuta el bucle de inferencia dentro de su propio QThread."""
    # Emite un Tuple[pil_img, detections] o ["no_regions"] si no hay resultados
    result_ready = pyqtSignal(object)

    def __init__(self, model: MultimodalFasterRCNN_EfficientB0, interval_ms: int = 350) -> None:
        super().__init__()
        self.model = model
        self.interval_ms = interval_ms
        self.running = True
        # Transformación base para crops de ROI
        self.crop_transform = Compose([Resize((224, 224)), ToTensor()])
        self.cycle_count = 0
        self.start_time_global = time.perf_counter()

        self.capture_queue = queue.Queue(maxsize=QUEUE_SIZE)
        self.detect_queue  = queue.Queue(maxsize=QUEUE_SIZE)
        self.ocr_queue     = queue.Queue(maxsize=QUEUE_SIZE)
        self.clf_queue     = queue.Queue(maxsize=QUEUE_SIZE)

        self.threads = []
        self.stop_event = threading.Event()

        self.threads.append(threading.Thread(target=self.capture_worker, daemon=True, name="CaptureThread"))
        self.threads.append(threading.Thread(target=self.detect_worker,  daemon=True, name="DetectThread"))
        self.threads.append(threading.Thread(target=self.ocr_worker,     daemon=True, name="OCRThread"))
        self.threads.append(threading.Thread(target=self.clf_worker,     daemon=True, name="ClfThread"))
        for th in self.threads:
            print(f"[DEBUG] Lanzando hilo: {th.name}")
            th.start()

    @pyqtSlot()
    def run(self) -> None:
        if not self.running or self.stop_event.is_set():
            print("[DEBUG] run() ignorado: no running o stop_event activo")
            return

        # Paso 1: captura de pantalla
        pil_img, frame = self._grab_screen()

        # Paso 2: OCR para obtener texto en UI
        ocr_regions = self._extract_ocr_regions(frame)

        # Paso 3: detección de posibles elementos de interés
        detections = self._run_detector(pil_img)

        # Paso 4: recorte de regiones y asociación con texto
        valid_boxes, crops, texts = self._prepare_region_crops(frame, detections, ocr_regions)
        if not crops:
            self.result_ready.emit(["no_regions"])
            return

        # Paso 5: clasificación multimodal de cada ROI
        pred_labels, scores = self._classify_regions(crops, texts)

        # Paso 6: filtrado y empaquetado de resultados
        result = self._build_results(valid_boxes, pred_labels, scores, texts)

        self.result_ready.emit(["no_regions"] if not result else (pil_img, result))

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
