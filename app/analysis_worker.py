# analysis_worker.py
from __future__ import annotations
from typing import List, Tuple
import numpy as np

from PyQt6.QtCore import QObject, pyqtSignal, pyqtSlot

# TIP: NO importes nada de QtGui aquí; sólo PyTorch/Numpy/PIL
import torch
from train.model import MultimodalFasterRCNN_EfficientB0

# Si usas OCR, importa lo que necesites dentro del hilo:
# p.ej. easyocr/pytesseract, etc.
# from ocr.xxx import ...  # <-- ajusta a tu proyecto

class AnalysisWorker(QObject):
    finished = pyqtSignal(list)   # lista de (PIL.Image, detecciones)
    error    = pyqtSignal(str)

    def __init__(self, images, device, checkpoint_path: str, num_classes: int = 15):
        super().__init__(None)
        self.images          = images     # lista de PIL.Image (RGB)
        self.device          = device
        self.checkpoint_path = checkpoint_path
        self.num_classes     = num_classes

    @pyqtSlot()
    def run(self):
        try:
            # Carga del modelo en este hilo (aislado del hilo GUI)
            model = MultimodalFasterRCNN_EfficientB0(num_classes=self.num_classes).to(self.device)
            checkpoint = torch.load(self.checkpoint_path, map_location=self.device)
            model.load_state_dict(checkpoint)
            model.eval()

            results: List[Tuple[object, list]] = []

            # ---------- Implementa aquí tu pipeline ----------
            # Debes replicar lo que haga tu InferenceWorker para una sola imagen:
            # - detectar regiones -> boxes
            # - extraer OCR si aplica -> texts
            # - clasificar regiones -> labels/scores
            # - ensamblar detecciones -> [((x1,y1,x2,y2), label, score, text), ...]
            #
            # Nota: Evita usar QImage/QPainter aquí (no thread-safe). Trabaja con PIL/NumPy/torch.
            for pil_img in self.images:
                # EJEMPLO-PLANTILLA (sustituye por tu lógica real):
                # detections = run_detector(model, pil_img)     # -> boxes
                # texts      = run_ocr(np.array(pil_img))       # -> por box
                # labels,scores = classify_regions(model2, crops, texts)
                # assembled  = build_results(boxes, labels, scores, texts)
                assembled = []  # <-- pon tus resultados reales aquí
                results.append((pil_img.copy(), assembled))
            # --------------------------------------------------

            self.finished.emit(results)
        except Exception as e:
            self.error.emit(str(e))
