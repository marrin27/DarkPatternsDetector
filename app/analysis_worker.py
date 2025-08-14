# analysis_worker.py
from __future__ import annotations
from typing import List, Tuple, Sequence, Any

import numpy as np
import cv2
import pytesseract
import torch
from PIL import Image
from PyQt6.QtCore import QObject, pyqtSignal, pyqtSlot
from torchvision.transforms import Compose, Resize, ToTensor
from torchvision.transforms.functional import to_tensor

# NEW: Hugging Face TrOCR
from transformers import VisionEncoderDecoderModel, TrOCRProcessor

# Constantes del proyecto
try:
    from app.constants import CONFIDENCE_THRESHOLD, LABELS, DEVICE
except Exception:
    try:
        from .constants import CONFIDENCE_THRESHOLD, LABELS, DEVICE
    except Exception:
        CONFIDENCE_THRESHOLD = 0.5
        LABELS = {0: "Unknown"}
        DEVICE = "cuda" if torch.cuda.is_available() else "cpu"

from train.model import MultimodalFasterRCNN_EfficientB0

# ───────── Ajustes coherentes con LIVE ─────────
DOWNSCALE_FOR_DETECT = 0.75         # igual que en worker.py  (:contentReference[oaicite:2]{index=2})
TESSERACT_TIMEOUT_PER_ROI = 1.2     # s

# ───────── OCR TrOCR (config) ─────────
USE_TROCR_DEFAULT   = True                         # activar TrOCR por defecto
TROCR_DIR           = "./trocr-ui-small-ultra"     # carpeta guardada al entrenar
OCR_MAX_NEW_TOKENS  = 32
OCR_NUM_BEAMS       = 1                            # 1 = rápido
OCR_BATCH_SIZE      = 16                           # lote de ROIs
OCR_PAD_TO_MULTIPLE = None                         # None: que decida el processor

class AnalysisWorker(QObject):
    """
    Ejecuta análisis por lotes para AUDIT:
      - carga el modelo en este hilo
      - por cada imagen: detector -> ROIs -> OCR por ROI (TrOCR) -> clasificación -> resultados
    Cancelación: request_stop() hace que se aborte entre pasos.
    """
    finished = pyqtSignal(list)   # lista de (PIL.Image, detecciones)
    error    = pyqtSignal(str)

    def __init__(self, images: Sequence[Image.Image], device: str, checkpoint_path: str, num_classes: int = 15):
        super().__init__(None)
        self.images          = list(images)   # lista de PIL.Image (RGB)
        self.device          = device or DEVICE
        self.checkpoint_path = checkpoint_path
        self.num_classes     = num_classes
        self._stop           = False

        self._tf_crop = Compose([Resize((224, 224)), ToTensor()])

        # NEW: estado OCR
        self.use_trocr: bool = USE_TROCR_DEFAULT
        self._ocr_model: VisionEncoderDecoderModel | None = None
        self._ocr_proc: TrOCRProcessor | None = None

    # -------- control --------
    @pyqtSlot()
    def request_stop(self):
        self._stop = True

    # -------- ejecución --------
    @pyqtSlot()
    def run(self):
        try:
            # 0) Carga OCR (antes del detector para fallar rápido si no hay modelo)
            self._init_trocr()

            # 1) Carga modelo detector+MM en este hilo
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

    # -------- OCR init --------
    def _init_trocr(self):
        """Carga TrOCR si está disponible; si falla, desactiva y deja Tesseract como fallback."""
        if not self.use_trocr:
            return
        try:
            self._ocr_proc  = TrOCRProcessor.from_pretrained(TROCR_DIR)
            self._ocr_model = VisionEncoderDecoderModel.from_pretrained(TROCR_DIR).to(self.device)
            # por seguridad, fija ids si faltan en config
            if self._ocr_model.config.decoder_start_token_id is None:
                self._ocr_model.config.decoder_start_token_id = self._ocr_proc.tokenizer.bos_token_id
            if self._ocr_model.config.pad_token_id is None:
                self._ocr_model.config.pad_token_id = self._ocr_proc.tokenizer.pad_token_id
            self._ocr_model.eval()
        except Exception as e:
            print(f"[analysis_worker] ⚠️ No se pudo cargar TrOCR en '{TROCR_DIR}': {e}\nFallback a Tesseract.")
            self.use_trocr = False
            self._ocr_model = None
            self._ocr_proc = None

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

        # 3) OCR por ROI (batch TrOCR o fallback Tesseract)
        rois = []
        for (x1, y1, x2, y2) in boxes:
            roi = frame[y1:y2, x1:x2]
            rois.append(roi)

        texts: List[str] = self._ocr_rois(rois)

        # 4) Clasificación multimodal
        pred_labels, scores = self._classify_regions(model, crops, texts) if crops else ([], [])
        results = self._build_results(boxes, pred_labels, scores, texts)
        return results

    # -------- helpers (idénticos a LIVE + OCR batch) --------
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

    def _ocr_rois(self, rois_bgr: List[np.ndarray]) -> List[str]:
        """OCR por lotes: usa TrOCR si está disponible; si no, Tesseract."""
        if self.use_trocr and self._ocr_model is not None and self._ocr_proc is not None:
            texts: List[str] = []
            self._ocr_model.eval()
            # procesa en lotes
            for i in range(0, len(rois_bgr), OCR_BATCH_SIZE):
                batch = rois_bgr[i:i+OCR_BATCH_SIZE]
                pil_list = []
                for roi in batch:
                    if roi is None or roi.size == 0:
                        pil_list.append(Image.fromarray(np.zeros((8,8,3), dtype=np.uint8)))
                    else:
                        rgb = cv2.cvtColor(roi, cv2.COLOR_BGR2RGB)
                        pil_list.append(Image.fromarray(rgb))
                enc = self._ocr_proc(images=pil_list, return_tensors="pt", padding=True, pad_to_multiple_of=OCR_PAD_TO_MULTIPLE)
                pixel_values = enc["pixel_values"].to(self.device)
                gen = self._ocr_model.generate(
                    pixel_values=pixel_values,
                    max_new_tokens=OCR_MAX_NEW_TOKENS,
                    num_beams=OCR_NUM_BEAMS,
                    early_stopping=True
                )
                preds = self._ocr_proc.batch_decode(gen, skip_special_tokens=True)
                texts.extend([p.strip() for p in preds])
            return texts
        else:
            # Fallback: Tesseract (lo que tenías)
            out = []
            for roi in rois_bgr:
                if roi is None or roi.size == 0:
                    out.append("")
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
                out.append(txt)
            return out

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
