# worker.py
from __future__ import annotations
import os, json

# 🔧 BLOQUEA TF/Flax para evitar DLLs en Windows
os.environ.setdefault("TRANSFORMERS_NO_TF", "1")
os.environ.setdefault("TRANSFORMERS_NO_FLAX", "1")
os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")

import time
from typing import List, Tuple, Dict, Any

import mss
import cv2
import numpy as np
import pytesseract
import torch
from PIL import Image
from PyQt6.QtCore import QThread, pyqtSignal, pyqtSlot
from torchvision.transforms import Compose, Resize, ToTensor
from torchvision.transforms.functional import to_tensor

# ⛔️ De transformers sólo importaremos VisionEncoderDecoderModel y AutoTokenizer DENTRO de _init_trocr()

from config.constants import DEVICE, CONFIDENCE_THRESHOLD, DOWNSCALE_FOR_DETECT, LABELS, OCR_BATCH_SIZE, OCR_MAX_NEW_TOKENS, OCR_NUM_BEAMS, TESSERACT_TIMEOUT_PER_ROI, TROCR_DIR, USE_TROCR_DEFAULT
from train.model import MultimodalFasterRCNN_EfficientB0

# --- Preprocesado manual (idéntico al de analysis_worker) ---
def _load_preproc_cfg(model_dir: str) -> Dict[str, Any]:
    cfg_path = os.path.join(model_dir, "preprocessor_config.json")
    params = {
        "do_resize": True,
        "size": {"height": 384, "width": 384},
        "resample": 2,
        "do_rescale": True,
        "rescale_factor": 1.0/255.0,
        "do_normalize": True,
        "image_mean": [0.5, 0.5, 0.5],
        "image_std":  [0.5, 0.5, 0.5],
    }
    try:
        with open(cfg_path, "r", encoding="utf-8") as f:
            loaded = json.load(f)
        params.update(loaded or {})
    except Exception:
        pass
    size = params.get("size", {})
    if isinstance(size, int):
        params["size"] = {"height": size, "width": size}
    elif isinstance(size, dict):
        h = size.get("height", size.get("shortest_edge", 384))
        w = size.get("width",  size.get("shortest_edge", 384))
        params["size"] = {"height": int(h), "width": int(w)}
    else:
        params["size"] = {"height": 384, "width": 384}
    return params

def _preprocess_pils(pils: List[Image.Image], params: Dict[str, Any]) -> torch.Tensor:
    H = int(params["size"]["height"])
    W = int(params["size"]["width"])
    do_resize    = bool(params.get("do_resize", True))
    do_rescale   = bool(params.get("do_rescale", True))
    do_normalize = bool(params.get("do_normalize", True))
    rescale_k    = float(params.get("rescale_factor", 1.0/255.0))
    mean = np.array(params.get("image_mean", [0.5,0.5,0.5]), dtype=np.float32)
    std  = np.array(params.get("image_std",  [0.5,0.5,0.5]), dtype=np.float32)

    arrs = []
    for im in pils:
        if im.mode != "RGB":
            im = im.convert("RGB")
        if do_resize:
            im = im.resize((W, H), Image.BILINEAR)
        arr = np.asarray(im).astype(np.float32)
        if do_rescale:
            arr *= rescale_k
        if do_normalize:
            arr = (arr - mean) / std
        arr = np.transpose(arr, (2,0,1))  # (C,H,W)
        arrs.append(arr)
    x = torch.from_numpy(np.stack(arrs, axis=0))  # (B,3,H,W)
    return x

class InferenceThread(QThread):
    """
    Hilo LIVE *autosuficiente* (sin hilos internos).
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

        # OCR state
        self.use_trocr: bool = USE_TROCR_DEFAULT
        self._ocr_model = None      # VisionEncoderDecoderModel
        self._tok       = None      # AutoTokenizer
        self._pparams   = None      # dict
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

    # -------- OCR init (perezoso) --------
    def _init_trocr(self):
        if not self.use_trocr:
            return
        try:
            # Import perezoso y mínimo
            from transformers import VisionEncoderDecoderModel, AutoTokenizer

            self._ocr_model = VisionEncoderDecoderModel.from_pretrained(
                TROCR_DIR, local_files_only=True
            ).to(DEVICE)
            self._ocr_model.eval()

            # 🔹 1º intento: tokenizer RÁPIDO (evita dependencia de sentencepiece)
            try:
                self._tok = AutoTokenizer.from_pretrained(
                    TROCR_DIR, use_fast=True, local_files_only=True
                )
            except Exception as e_fast:
                # 🔹 2º intento: tokenizer LENTO (requiere sentencepiece)
                try:
                    self._tok = AutoTokenizer.from_pretrained(
                        TROCR_DIR, use_fast=False, local_files_only=True
                    )
                except Exception as e_slow:
                    print(
                        "[live] ⚠️ No se pudo cargar el tokenizer (fast ni slow). "
                        "Si vuelves a intentar el lento necesitas instalar 'sentencepiece':\n"
                        "    pip install sentencepiece\n"
                        f"Fast error: {e_fast}\nSlow error: {e_slow}"
                    )
                    raise

            self._pparams = _load_preproc_cfg(TROCR_DIR)

            if self._ocr_model.config.decoder_start_token_id is None:
                self._ocr_model.config.decoder_start_token_id = getattr(self._tok, "bos_token_id", None)
            if self._ocr_model.config.pad_token_id is None:
                self._ocr_model.config.pad_token_id = getattr(self._tok, "pad_token_id", None)

            print("[live] TrOCR cargado (preprocess manual; tokenizer fast si estaba disponible).")

        except Exception as e:
            print(f"[live] ⚠️ No se pudo cargar TrOCR en '{TROCR_DIR}': {e}\n[live] Fallback a Tesseract.")
            self.use_trocr = False
            self._ocr_model = None
            self._tok = None
            self._pparams = None

    # -------- bucle principal --------
    def run(self):
        try:
            QThread.currentThread().setTerminationEnabled(True)
        except Exception:
            pass

        try:
            while not self._stop:
                if not self._run_flag:
                    self.msleep(15)
                    continue
                self._run_once()
                self.msleep(max(1, self._interval_ms // 3))
        except Exception as e:
            self.error.emit(str(e))

    # -------- una iteración --------
    def _run_once(self):
        t0 = time.perf_counter()
        profile = {}

        # 1) Captura
        pil_img, frame = self._grab_screen()
        profile['capture_ms'] = (time.perf_counter() - t0) * 1000
        if self._stop or not self._run_flag:
            return

        # 2) Detección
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

        # 3) ROIs
        t2 = time.perf_counter()
        boxes, crops = self._extract_valid_crops(np.array(pil_img), detections, scale_x, scale_y)
        profile['prep_ms'] = (time.perf_counter() - t2) * 1000

        # 4) OCR por ROI
        t3 = time.perf_counter()
        rois = [frame[y1:y2, x1:x2] for (x1, y1, x2, y2) in boxes]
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

    # -------- helpers visión --------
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
            x1 = int(x1 * sx); y1 = int(y1 * sy)
            x2 = int(x2 * sx); y2 = int(y2 * sy)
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
        """OCR por lotes: TrOCR manual si está disponible; si no, Tesseract."""
        if self.use_trocr and self._ocr_model is not None and self._tok is not None and self._pparams is not None:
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
                pv = _preprocess_pils(pil_list, self._pparams).to(DEVICE)
                gen = self._ocr_model.generate(
                    pixel_values=pv,
                    max_new_tokens=OCR_MAX_NEW_TOKENS,
                    num_beams=OCR_NUM_BEAMS,
                    early_stopping=True
                )
                preds = self._tok.batch_decode(gen, skip_special_tokens=True)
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
