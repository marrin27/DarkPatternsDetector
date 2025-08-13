# analysis_worker.py
from __future__ import annotations
from typing import List, Tuple, Sequence

import numpy as np
import cv2
import pytesseract
import torch
from PIL import Image
from PyQt6.QtCore import QObject, pyqtSignal, pyqtSlot
from torchvision.transforms import Compose, Resize, ToTensor
from torchvision.transforms.functional import to_tensor

# Constantes del proyecto
try:
    from app.constants import CONFIDENCE_THRESHOLD, LABELS
except Exception:
    try:
        from .constants import CONFIDENCE_THRESHOLD, LABELS
    except Exception:
        CONFIDENCE_THRESHOLD = 0.5
        LABELS = {0: "Unknown"}

from train.model import MultimodalFasterRCNN_EfficientB0

# Ajustes coherentes con LIVE
DOWNSCALE_FOR_DETECT = 0.75         # igual que en worker.py
TESSERACT_TIMEOUT_PER_ROI = 1.2     # s


class AnalysisWorker(QObject):
    """
    Ejecuta análisis por lotes para AUDIT:
      - carga el modelo en este hilo
      - por cada imagen: detector -> ROIs -> OCR por ROI -> clasificación -> resultados
    Cancelación: request_stop() hace que se aborte entre pasos.
    """
    finished = pyqtSignal(list)   # lista de (PIL.Image, detecciones)
    error    = pyqtSignal(str)

    def __init__(self, images: Sequence[Image.Image], device: str, checkpoint_path: str, num_classes: int = 15):
        super().__init__(None)
        self.images          = list(images)   # lista de PIL.Image (RGB)
        self.device          = device
        self.checkpoint_path = checkpoint_path
        self.num_classes     = num_classes
        self._stop           = False

        self._tf_crop = Compose([Resize((224, 224)), ToTensor()])

    # -------- control --------
    @pyqtSlot()
    def request_stop(self):
        self._stop = True

    # -------- ejecución --------
    @pyqtSlot()
    def run(self):
        try:
            # 1) Carga modelo en este hilo (evitar objetos Qt aquí)
            model = MultimodalFasterRCNN_EfficientB0(num_classes=self.num_classes).to(self.device)
            checkpoint = torch.load(self.checkpoint_path, map_location=self.device)
            model.load_state_dict(checkpoint)
            model.eval()

            results: List[Tuple[Image.Image, list]] = []

            # 2) Iterar capturas
            with torch.no_grad():
                for pil_img in self.images:
                    if self._stop:
                        break
                    assembled = self._process_single(model, pil_img)
                    results.append((pil_img.copy(), assembled))

            if not self._stop:
                self.finished.emit(results)
        except Exception as e:
            self.error.emit(str(e))

    # -------- una imagen --------
    def _process_single(self, model, pil_img: Image.Image):
        """
        Replica la lógica de worker.InferenceThread para una sola imagen.
        Devuelve: [((x1,y1,x2,y2), label:str, score:float, text:str), ...]
        """
        # Asegura RGB
        if pil_img.mode != "RGB":
            pil_img = pil_img.convert("RGB")
        frame = np.array(pil_img)[:, :, :3]

        # 1) Detección (posible downscale)
        det_in = pil_img
        scale_x = scale_y = 1.0
        if DOWNSCALE_FOR_DETECT < 1.0:
            w, h = pil_img.size
            new_w = int(w * DOWNSCALE_FOR_DETECT)
            new_h = int(h * DOWNSCALE_FOR_DETECT)
            det_in = pil_img.resize((new_w, new_h), Image.BILINEAR)
            scale_x = w / new_w
            scale_y = h / new_h

        detections = self._run_detector(model, det_in)
        if self._stop:
            return []

        # 2) ROIs
        boxes, crops = self._extract_valid_crops(frame, detections, scale_x, scale_y)
        if self._stop or not boxes:
            return []

        # 3) OCR por ROI (con timeout robusto)
        texts: List[str] = []
        for (x1, y1, x2, y2) in boxes:
            if self._stop:
                return []
            roi = frame[y1:y2, x1:x2]
            if roi.size == 0:
                texts.append("")
                continue
            try:
                gray = cv2.cvtColor(roi, cv2.COLOR_BGR2GRAY)
                data = pytesseract.image_to_data(
                    gray, output_type=pytesseract.Output.DICT,
                    config='--oem 3 --psm 6',
                    timeout=TESSERACT_TIMEOUT_PER_ROI
                )
                txt = " ".join([t for t in data.get('text', []) if t and t.strip()])
            except Exception:
                txt = ""
            texts.append(txt)

        # 4) Clasificación multimodal
        pred_labels, scores = self._classify_regions(model, crops, texts) if crops else ([], [])
        results = self._build_results(boxes, pred_labels, scores, texts)
        return results

    # -------- helpers (idénticos a LIVE) --------
    @torch.no_grad()
    def _run_detector(self, model, pil_img: Image.Image):
        return model.detector([to_tensor(pil_img).to(self.device)])[0]

    def _extract_valid_crops(self, frame: np.ndarray, detections, sx: float, sy: float):
        boxes_out: List[Tuple[int, int, int, int]] = []
        crops: List[torch.Tensor] = []
        if detections is None or detections.get('boxes') is None:
            return boxes_out, crops

        for box in detections['boxes'].cpu():
            x1, y1, x2, y2 = box.tolist()
            # reescala a tamaño original si se redujo
            x1 = int(x1 * sx); y1 = int(y1 * sy)
            x2 = int(x2 * sx); y2 = int(y2 * sy)

            # sanea límites
            x1 = max(0, min(x1, frame.shape[1]-1))
            x2 = max(0, min(x2, frame.shape[1]-1))
            y1 = max(0, min(y1, frame.shape[0]-1))
            y2 = max(0, min(y2, frame.shape[0]-1))
            if x2 - x1 < 5 or y2 - y1 < 5:
                continue

            crop = frame[y1:y2, x1:x2]
            crop_pil = Image.fromarray(cv2.cvtColor(crop, cv2.COLOR_BGR2RGB))
            crops.append(self._tf_crop(crop_pil))
            boxes_out.append((x1, y1, x2, y2))
        return boxes_out, crops

    def _classify_regions(self, model, crops: List[torch.Tensor], texts: List[str]):
        if not crops:
            return [], []
        outputs = model.mm_infer(crops, texts)
        probs = torch.softmax(outputs, dim=1)
        scores, pred_labels = torch.max(probs, dim=1)
        return pred_labels, scores

    def _build_results(self, boxes, pred_labels, scores, texts):
        out = []
        for (x1, y1, x2, y2), label, score, text in zip(boxes, pred_labels, scores, texts):
            s = float(score.item() if hasattr(score, "item") else score)
            li = int(label.item() if hasattr(label, "item") else label)
            if s >= CONFIDENCE_THRESHOLD and 0 <= li < len(LABELS):
                out.append(((x1, y1, x2, y2), LABELS[li], s, text))
        return out
