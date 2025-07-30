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
    result_ready = pyqtSignal(object)

    def __init__(self, model: MultimodalFasterRCNN_EfficientB0, interval_ms: int = 350) -> None:
        super().__init__()
        self.model = model
        self.interval_ms = interval_ms
        self.running = True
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
        print("[DEBUG] run() -> Añadiendo timestamp a capture_queue")
        self.capture_queue.put(time.perf_counter())
        print(f"[DEBUG] capture_queue size tras put: {self.capture_queue.qsize()}")

    def capture_worker(self):
        while not self.stop_event.is_set():
            try:
                _ = self.capture_queue.get(timeout=0.1)
                print(f"[DEBUG][{threading.current_thread().name}] Obtenido item de capture_queue. Tamaño actual: {self.capture_queue.qsize()}")
            except queue.Empty:
                continue
            t0 = time.perf_counter()
            with mss.mss() as sct:
                monitor = sct.monitors[1]
                raw = sct.grab(monitor)
            frame = np.array(raw)[:, :, :3]
            pil_img = Image.fromarray(frame).convert("RGB")
            t_capture = (time.perf_counter() - t0) * 1000
            print(f"[DEBUG][{threading.current_thread().name}] Captura realizada. Frame shape: {frame.shape}")
            self.detect_queue.put((frame, pil_img, t_capture, time.perf_counter()))
            print(f"[DEBUG][{threading.current_thread().name}] detect_queue size tras put: {self.detect_queue.qsize()}")

    def detect_worker(self):
        while not self.stop_event.is_set():
            try:
                frame, pil_img, t_capture, t0 = self.detect_queue.get(timeout=0.1)
                print(f"[DEBUG][{threading.current_thread().name}] Obtenido item de detect_queue. Tamaño actual: {self.detect_queue.qsize()}")
            except queue.Empty:
                continue
            t_det_start = time.perf_counter()
            with torch.no_grad():
                detections = self.model.detector([to_tensor(pil_img).to(DEVICE)])[0]
            t_det = (time.perf_counter() - t_det_start) * 1000
            print(f"[DEBUG][{threading.current_thread().name}] Detección completada. Num cajas: {len(detections['boxes'])}")
            self.ocr_queue.put((frame, pil_img, detections, t_capture, t_det, t0))
            print(f"[DEBUG][{threading.current_thread().name}] ocr_queue size tras put: {self.ocr_queue.qsize()}")

    def ocr_worker(self):
        """
        Recibe imagen y detecciones, y hace OCR por cada ROI en paralelo (ThreadPool).
        """
        def process_ocr(crop_bgr):
            crop_pil = Image.fromarray(cv2.cvtColor(crop_bgr, cv2.COLOR_BGR2RGB))
            crop_tensor = self.crop_transform(crop_pil)
            t_ocr_s = time.perf_counter()
            ocr_text = pytesseract.image_to_string(crop_pil, config='--oem 1 --psm 6').strip()
            t_ocr_e = (time.perf_counter() - t_ocr_s) * 1000
            return crop_tensor, ocr_text, t_ocr_e

        while not self.stop_event.is_set():
            try:
                frame, pil_img, detections, t_capture, t_det, t0 = self.ocr_queue.get(timeout=0.1)
                print(f"[DEBUG][{threading.current_thread().name}] Obtenido item de ocr_queue. Tamaño actual: {self.ocr_queue.qsize()}")
            except queue.Empty:
                continue

            t_crop_start = time.perf_counter()
            crops, texts, valid_boxes, t_ocr_each = [], [], [], []
            crops_bgr = []

            for box in detections["boxes"].cpu():
                x1, y1, x2, y2 = map(int, box.tolist())
                crop = frame[y1:y2, x1:x2]
                if min(crop.shape[:2]) < 5:
                    continue
                crops_bgr.append(crop)
                valid_boxes.append((x1, y1, x2, y2))

            with concurrent.futures.ThreadPoolExecutor(max_workers=OCR_THREADS) as executor:
                results = list(executor.map(process_ocr, crops_bgr))
                for crop_tensor, ocr_text, t_ocr_ms in results:
                    crops.append(crop_tensor)
                    texts.append(ocr_text)
                    t_ocr_each.append(t_ocr_ms)

            t_crop = (time.perf_counter() - t_crop_start) * 1000
            t_ocr_total = sum(t_ocr_each)

            print(f"[DEBUG][{threading.current_thread().name}] OCR paralelo completado. {len(crops)} crops procesados. Tiempo total OCR: {t_ocr_total:.1f} ms")

            self.clf_queue.put((
                frame, pil_img, crops, texts, valid_boxes,
                t_capture, t_det, t_crop, t_ocr_total, t_ocr_each, t0
            ))
            print(f"[DEBUG][{threading.current_thread().name}] clf_queue size tras put: {self.clf_queue.qsize()}")

    def clf_worker(self):
        while not self.stop_event.is_set():
            try:
                (frame, pil_img, crops, texts, valid_boxes,
                 t_capture, t_det, t_crop, t_ocr_total, t_ocr_each, t0) = self.clf_queue.get(timeout=0.1)
                print(f"[DEBUG][{threading.current_thread().name}] Obtenido item de clf_queue. Tamaño actual: {self.clf_queue.qsize()}")
            except queue.Empty:
                continue

            if not crops:
                elapsed = (time.perf_counter() - t0) * 1000
                print(f"[DEBUG][{threading.current_thread().name}] No crops detectados. Se emite resultado vacío.")
                self._print_timing(t_capture, t_det, t_ocr_total, t_crop, 0, elapsed, len(valid_boxes))
                self.result_ready.emit({'result': ["no_regions"], 'elapsed': elapsed})
                continue

            t_mm_start = time.perf_counter()
            outputs = self.model.mm_infer(crops, texts)
            pred_probs = torch.softmax(outputs, dim=1)
            scores, pred_labels = torch.max(pred_probs, dim=1)
            t_mm = (time.perf_counter() - t_mm_start) * 1000

            result = []
            for box, label, score, text in zip(valid_boxes, pred_labels, scores, texts):
                if score.item() >= CONFIDENCE_THRESHOLD and label.item() < 15:
                    result.append((box, LABELS[label.item()], score.item(), text))

            elapsed = (time.perf_counter() - t0) * 1000
            print(f"[DEBUG][{threading.current_thread().name}] Clasificación multimodal completada. Resultados: {len(result)}")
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

    def stop(self):
        self.stop_event.set()
        for q in [self.capture_queue, self.detect_queue, self.ocr_queue, self.clf_queue]:
            try:
                while not q.empty():
                    q.get_nowait()
            except Exception:
                pass
        for th in self.threads:
            if th.is_alive():
                print(f"[DEBUG] Esperando cierre de hilo: {th.name}")
                th.join(timeout=1)
