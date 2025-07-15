"""
Thread worker para capturar pantalla, hacer OCR y clasificación multimodal.
Ahora con métricas e impresión detallada de tiempos por bloque y FPS efectivo.
"""
from __future__ import annotations
import datetime
import time
from enum import Enum
from typing import List, Tuple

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
    result_ready = pyqtSignal(object)

    def __init__(self, model: MultimodalFasterRCNN_EfficientB0, interval_ms: int = 350) -> None:
        super().__init__()
        self.model = model
        self.interval_ms = interval_ms
        self.running = True
        self.crop_transform = Compose([Resize((224, 224)), ToTensor()])
        self.cycle_count = 0
        self.start_time_global = time.perf_counter()

    @pyqtSlot()
    def run(self) -> None:
        if not self.running:
            return

        t0 = time.perf_counter()

        # 1. Captura de pantalla
        t_capture_start = time.perf_counter()
        with mss.mss() as sct:
            monitor = sct.monitors[1]
            raw = sct.grab(monitor)
        frame = np.array(raw)[:, :, :3]
        pil_img = Image.fromarray(frame).convert("RGB")
        t_capture = (time.perf_counter() - t_capture_start) * 1000

        # 2. Detección visual
        t_det_start = time.perf_counter()
        with torch.no_grad():
            detections = self.model.detector([to_tensor(pil_img).to(DEVICE)])[0]
        t_det = (time.perf_counter() - t_det_start) * 1000

        # 3. OCR y recortes
        t_ocr_total = 0
        t_ocr_each = []
        crops, texts, valid_boxes = [], [], []
        t_crop_start = time.perf_counter()
        for box in detections["boxes"].cpu():
            x1, y1, x2, y2 = map(int, box.tolist())
            crop = frame[y1:y2, x1:x2]
            if min(crop.shape[:2]) < 5:
                continue
            crop_pil = Image.fromarray(cv2.cvtColor(crop, cv2.COLOR_BGR2RGB))
            crops.append(self.crop_transform(crop_pil))

            # OCR para cada recorte
            t_ocr_s = time.perf_counter()
            ocr_text = pytesseract.image_to_string(crop_pil, config='--oem 1 --psm 6').strip()
            t_ocr_e = (time.perf_counter() - t_ocr_s) * 1000
            t_ocr_each.append(t_ocr_e)
            t_ocr_total += t_ocr_e

            texts.append(ocr_text)
            valid_boxes.append((x1, y1, x2, y2))
        t_crop = (time.perf_counter() - t_crop_start) * 1000

        if not crops:
            elapsed = (time.perf_counter() - t0) * 1000
            self._print_timing(t_capture, t_det, t_ocr_total, t_crop, 0, elapsed, len(valid_boxes))
            self.result_ready.emit({'result': ["no_regions"], 'elapsed': elapsed})
            return

        # 4. Inferencia multimodal
        t_mm_start = time.perf_counter()
        outputs = self.model.mm_infer(crops, texts)
        pred_probs = torch.softmax(outputs, dim=1)
        scores, pred_labels = torch.max(pred_probs, dim=1)
        t_mm = (time.perf_counter() - t_mm_start) * 1000

        result = []
        for box, label, score, text in zip(valid_boxes, pred_labels, scores, texts):
            if score.item() >= CONFIDENCE_THRESHOLD and label.item() < 13:
                result.append((box, LABELS[label.item()], score.item(), text))

        elapsed = (time.perf_counter() - t0) * 1000

        self._print_timing(
            t_capture, t_det, t_ocr_total, t_crop, t_mm, elapsed, len(valid_boxes), t_ocr_each
        )

        self.result_ready.emit({
            'result': ["no_regions"] if not result else (pil_img, result),
            'elapsed': elapsed
        })

    def _print_timing(self, t_capture, t_det, t_ocr_total, t_crop, t_mm, elapsed, n_boxes, t_ocr_each=None):
        self.cycle_count += 1
        dt_global = time.perf_counter() - self.start_time_global
        fps = self.cycle_count / dt_global if dt_global > 0 else 0
        print("="*40)
        print(f"Ciclo {self.cycle_count:4d} | Cajas detectadas: {n_boxes}")
        print(f"  Captura pantalla:   {t_capture:6.1f} ms")
        print(f"  Detección visual:   {t_det:6.1f} ms")
        print(f"  Extracción+OCR:     {t_crop:6.1f} ms (solo OCR: {t_ocr_total:6.1f} ms)")
        if t_ocr_each is not None and len(t_ocr_each) > 0:
            print(f"    OCR por caja:     " + "  ".join([f"{t:.1f}ms" for t in t_ocr_each]))
        print(f"  Multimodal/CLF:     {t_mm:6.1f} ms")
        print(f"  Total ciclo:        {elapsed:6.1f} ms")
        print(f"  FPS efectivo:       {fps:6.2f}")
        print("="*40)
