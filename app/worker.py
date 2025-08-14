# worker.py
from __future__ import annotations

import time
from typing import List, Tuple

import mss
import cv2
import numpy as np
import pytesseract
import torch
from PIL import Image
from PyQt6.QtCore import QThread, pyqtSignal, pyqtSlot
from torchvision.transforms import Compose, Resize, ToTensor
from torchvision.transforms.functional import to_tensor

# NEW: Hugging Face TrOCR
from transformers import VisionEncoderDecoderModel, TrOCRProcessor

from .constants import DEVICE, CONFIDENCE_THRESHOLD, LABELS
from train.model import MultimodalFasterRCNN_EfficientB0

# --- Ajustes de rendimiento/cancelación ---
DOWNSCALE_FOR_DETECT = 0.75   # 0.5-0.85 según GPU/CPU  (:contentReference[oaicite:3]{index=3})
TESSERACT_TIMEOUT_PER_ROI = 1.2

# --- OCR TrOCR (config) ---
USE_TROCR_DEFAULT   = True
TROCR_DIR           = "./trocr-ui-small-ultra"
OCR_MAX_NEW_TOKENS  = 32
OCR_NUM_BEAMS       = 1
OCR_BATCH_SIZE      = 16
OCR_PAD_TO_MULTIPLE = None

class InferenceThread(QThread):
    """
    Hilo LIVE *autosuficiente* (sin hilos internos).
    - Bucle en run(): mientras resume/!stop → _run_once()
    - Pausa: deja de ejecutar _run_once inmediatamente.
    - Stop: sale del bucle y retorna -> el hilo muere limpio.
    """
    result_ready = pyqtSignal(object)  # {'result': ..., 'elapsed': ms, 'profile': {...}}
    error        = pyqtSignal(str)

    def __init__(self, model: MultimodalFasterRCNN_EfficientB0, interval_ms: int = 350, parent=None):
        super().__init__(parent)
        self.setObjectName("LiveThread")
        self._model = model
        self._interval_ms = int(interval_ms)
        self._run_flag = False
        self._stop = False

        self._tf_crop = Compose([Resize((224, 224)), ToTensor()])

        # NEW: OCR state
        self.use_trocr: bool = USE_TROCR_DEFAULT
        self._ocr_model: VisionEncoderDecoderModel | None = None
        self._ocr_proc: TrOCRProcessor | None = None
        self._init_trocr()

    # -------- control externo --------
    @pyqtSlot()
    def pause(self):
        self._run_flag = False

    @pyqtSlot()
    def resume(self):
        self._run_flag = True

    @pyqtSlot(int)
    def update_interval(self, ms: int):
        self._interval_ms = max(50, min(2000, int(ms)))

    @pyqtSlot()
    def request_stop(self):
        self._stop = True
        self._run_flag = False

    # -------- OCR init --------
    def _init_trocr(self):
        if not self.use_trocr:
            return
        try:
            self._ocr_proc  = TrOCRProcessor.from_pretrained(TROCR_DIR)
            self._ocr_model = VisionEncoderDecoderModel.from_pretrained(TROCR_DIR).to(DEVICE)
            if self._ocr_model.config.decoder_start_token_id is None:
                self._ocr_model.config.decoder_start_token_id = self._ocr_proc.tokenizer.bos_token_id
            if self._ocr_model.config.pad_token_id is None:
                self._ocr_model.config.pad_token_id = self._ocr_proc.tokenizer.pad_token_id
            self._ocr_model.eval()
            print("[live] TrOCR cargado correctamente.")
        except Exception as e:
            print(f"[live] ⚠️ No se pudo cargar TrOCR en '{TROCR_DIR}': {e}\nFallback a Tesseract.")
            self.use_trocr = False
            self._ocr_model = None
            self._ocr_proc = None

    # -------- bucle principal --------
    def run(self):
        try:
            QThread.currentThread().setTerminationEnabled(True)
        except Exception:
            pass

        try:
            while not self._stop:
                if not self._run_flag:
                    self.msleep(15)   # ahorro CPU en pausa
                    continue
                self._run_once()
                # marcapasos básico (el overlay nos ajusta con update_interval)
                self.msleep(max(1, self._interval_ms // 3))
        except Exception as e:
            self.error.emit(str(e))

    # -------- una iteración completa (sin hilos internos) --------
    def _run_once(self):
        t0 = time.perf_counter()
        profile = {}

        # 1) Captura
        pil_img, frame = self._grab_screen()
        profile['capture_ms'] = (time.perf_counter() - t0) * 1000
        if self._stop or not self._run_flag:
            return

        # 2) Detección (opcionalmente reescalando)
        t1 = time.perf_counter()
        det_in = pil_img
        scale_x = scale_y = 1.0
        if DOWNSCALE_FOR_DETECT < 1.0:
            w, h = pil_img.size
            new_w = int(w * DOWNSCALE_FOR_DETECT)
            new_h = int(h * DOWNSCALE_FOR_DETECT)
            det_in = pil_img.resize((new_w, new_h), Image.BILINEAR)
            scale_x = w / new_w
            scale_y = h / new_h

        detections = self._run_detector(det_in)
        profile['detect_ms'] = (time.perf_counter() - t1) * 1000
        if self._stop or not self._run_flag:
            return

        # 3) Preparar ROIs (solo OCR por ROI, nada de OCR de pantalla completa)
        t2 = time.perf_counter()
        boxes, crops = self._extract_valid_crops(np.array(pil_img), detections, scale_x, scale_y)
        profile['prep_ms'] = (time.perf_counter() - t2) * 1000

        # 4) OCR por ROI (batch TrOCR o fallback Tesseract)
        t3 = time.perf_counter()
        rois = []
        for (x1, y1, x2, y2) in boxes:
            roi = frame[y1:y2, x1:x2]
            rois.append(roi)
        texts = self._ocr_rois(rois)
        profile['ocr_ms'] = (time.perf_counter() - t3) * 1000

        # 5) Clasificación multimodal
        t4 = time.perf_counter()
        pred_labels, scores = self._classify_regions(crops, texts) if crops else ([], [])
        results = self._build_results(boxes, pred_labels, scores, texts)
        profile['clf_ms'] = (time.perf_counter() - t4) * 1000

        total_ms = (time.perf_counter() - t0) * 1000
        profile['total_ms'] = total_ms

        payload = {
            'result': ["no_regions"] if not results else (pil_img, results),
            'elapsed': total_ms,
            'profile': profile
        }
        self.result_ready.emit(payload)

    # -------- helpers de visión --------
    def _grab_screen(self) -> Tuple[Image.Image, np.ndarray]:
        with mss.mss() as sct:
            monitor = sct.monitors[1]
            raw = sct.grab(monitor)
        frame = np.array(raw)[:, :, :3]
        pil_img = Image.fromarray(frame).convert("RGB")
        return pil_img, frame

    @torch.no_grad()
    def _run_detector(self, pil_img: Image.Image):
        return self._model.detector([to_tensor(pil_img).to(DEVICE)])[0]

    def _extract_valid_crops(self, frame: np.ndarray, detections, sx: float, sy: float):
        boxes_out: List[Tuple[int, int, int, int]] = []
        crops: List[torch.Tensor] = []
        if detections is None or detections.get('boxes') is None:
            return boxes_out, crops

        for box in detections['boxes'].cpu():
            x1, y1, x2, y2 = box.tolist()
            # reescala al tamaño original si hemos reducido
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
            self._ocr_model.eval()
            texts: List[str] = []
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
                pv = enc["pixel_values"].to(DEVICE)
                gen = self._ocr_model.generate(
                    pixel_values=pv,
                    max_new_tokens=OCR_MAX_NEW_TOKENS,
                    num_beams=OCR_NUM_BEAMS,
                    early_stopping=True
                )
                preds = self._ocr_proc.batch_decode(gen, skip_special_tokens=True)
                texts.extend([p.strip() for p in preds])
            return texts
        else:
            # Fallback: Tesseract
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

    def _classify_regions(self, crops: List[torch.Tensor], texts: List[str]):
        if not crops:
            return [], []
        outputs = self._model.mm_infer(crops, texts)
        probs = torch.softmax(outputs, dim=1)
        scores, pred_labels = torch.max(probs, dim=1)
        return pred_labels, scores

    def _build_results(self, boxes, pred_labels, scores, texts):
        out = []
        for (x1, y1, x2, y2), label, score, text in zip(boxes, pred_labels, scores, texts):
            s = float(score.item())
            li = int(label.item()) if hasattr(label, 'item') else int(label)
            if s >= CONFIDENCE_THRESHOLD and 0 <= li < len(LABELS):
                out.append(((x1, y1, x2, y2), LABELS[li], s, text))
        return out
