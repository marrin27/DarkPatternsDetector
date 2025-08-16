# analysis_worker.py
from __future__ import annotations
from typing import List, Tuple, Sequence, Any, Dict
import os, json

from config.constants import DOWNSCALE_FOR_DETECT, OCR_BATCH_SIZE, OCR_MAX_NEW_TOKENS, OCR_NUM_BEAMS, TESSERACT_TIMEOUT_PER_ROI, TROCR_DIR, USE_TROCR_DEFAULT

# 🔧 BLOQUEA backends TF/Flax (por si acaso) y evita paralelismo ruidoso de tokenizers
os.environ.setdefault("TRANSFORMERS_NO_TF", "1")
os.environ.setdefault("TRANSFORMERS_NO_FLAX", "1")
os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")

import numpy as np
import cv2
import pytesseract
import torch
from PIL import Image
from PyQt6.QtCore import QObject, pyqtSignal, pyqtSlot
from torchvision.transforms import Compose, Resize, ToTensor
from torchvision.transforms.functional import to_tensor

# ⛔️ No importes más módulos de transformers aquí. Sólo se hará dentro de _init_trocr()
#     y evitando por completo cualquier *ImageProcessor*.

# Constantes del proyecto
try:
    from config.constants import CONFIDENCE_THRESHOLD, LABELS, DEVICE
except Exception:
    try:
        from config.constants import CONFIDENCE_THRESHOLD, LABELS, DEVICE
    except Exception:
        CONFIDENCE_THRESHOLD = 0.5
        LABELS = {0: "Unknown"}
        DEVICE = "cuda" if torch.cuda.is_available() else "cpu"

from train.model import MultimodalFasterRCNN_EfficientB0



# ───────── Preprocesado manual (sin Processor) ─────────
def _load_preproc_cfg(model_dir: str) -> Dict[str, Any]:
    cfg_path = os.path.join(model_dir, "preprocessor_config.json")
    params = {
        "do_resize": True,
        "size": {"height": 384, "width": 384},
        "resample": 2,             # PIL.BILINEAR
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
    # normaliza estructura de size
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

class AnalysisWorker(QObject):
    """
    Ejecuta análisis por lotes para AUDIT:
      - carga el modelo en este hilo
      - por cada imagen: detector -> ROIs -> OCR por ROI (TrOCR manual) -> clasificación
    """
    finished = pyqtSignal(list)   # lista de (PIL.Image, detecciones)
    error    = pyqtSignal(str)

    def __init__(self, images: Sequence[Image.Image], device: str, checkpoint_path: str, num_classes: int = 15):
        super().__init__(None)
        self.images          = list(images)   # PIL.Image (RGB)
        self.device          = device or DEVICE
        self.checkpoint_path = checkpoint_path
        self.num_classes     = num_classes
        self._stop           = False

        self._tf_crop = Compose([Resize((224, 224)), ToTensor()])

        # Estado OCR
        self.use_trocr: bool = USE_TROCR_DEFAULT
        self._ocr_model = None   # VisionEncoderDecoderModel
        self._tok       = None   # AutoTokenizer
        self._pparams   = None   # dict con mean/std/size…

    # -------- control --------
    @pyqtSlot()
    def request_stop(self):
        self._stop = True

    # -------- ejecución --------
    @pyqtSlot()
    def run(self):
        try:
            # 0) Carga OCR TrOCR (manual y con fallback)
            self._init_trocr()

            # 1) Carga detector + MM en este hilo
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
        """
        Carga TrOCR sin usar ningún *ImageProcessor* de transformers:
        - VisionEncoderDecoderModel
        - AutoTokenizer (intenta FAST primero; si no, SLOW → requiere sentencepiece)
        - Preprocesado de pixel_values hecho a mano leyendo preprocessor_config.json
        """
        if not self.use_trocr:
            return
        try:
            # Import LAZY limitando módulos
            from transformers import VisionEncoderDecoderModel, AutoTokenizer

            # modelo desde carpeta local
            self._ocr_model = VisionEncoderDecoderModel.from_pretrained(
                TROCR_DIR, local_files_only=True
            ).to(self.device)
            self._ocr_model.eval()

            # 🔹 1º intento: tokenizer RÁPIDO (no requiere sentencepiece)
            try:
                self._tok = AutoTokenizer.from_pretrained(
                    TROCR_DIR, use_fast=True, local_files_only=True
                )
            except Exception as e_fast:
                # 🔹 2º intento: tokenizer LENTO (sí requiere sentencepiece)
                try:
                    self._tok = AutoTokenizer.from_pretrained(
                        TROCR_DIR, use_fast=False, local_files_only=True
                    )
                except Exception as e_slow:
                    print(
                        "[analysis] ⚠️ No se pudo cargar el tokenizer (fast ni slow). "
                        "Si vuelves a intentar el lento necesitas instalar 'sentencepiece':\n"
                        "    pip install sentencepiece\n"
                        f"Fast error: {e_fast}\nSlow error: {e_slow}"
                    )
                    raise

            # carga parámetros de preprocesado
            self._pparams = _load_preproc_cfg(TROCR_DIR)
            # ids de seguridad
            if self._ocr_model.config.decoder_start_token_id is None:
                self._ocr_model.config.decoder_start_token_id = getattr(self._tok, "bos_token_id", None)
            if self._ocr_model.config.pad_token_id is None:
                self._ocr_model.config.pad_token_id = getattr(self._tok, "pad_token_id", None)

            print("[analysis] TrOCR cargado (preprocess manual; tokenizer fast si estaba disponible).")

        except Exception as e:
            print(f"[analysis] ⚠️ No se pudo cargar TrOCR en '{TROCR_DIR}': {e}\n[analysis] Fallback a Tesseract.")
            self.use_trocr = False
            self._ocr_model = None
            self._tok = None
            self._pparams = None

    # -------- una imagen --------
    def _process_single(self, model, pil_img: Image.Image):
        """Devuelve: [((x1,y1,x2,y2), label:str, score:float, text:str), ...]"""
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
        rois = [frame[y1:y2, x1:x2] for (x1, y1, x2, y2) in boxes]
        texts: List[str] = self._ocr_rois(rois)

        # 4) Clasificación multimodal
        pred_labels, scores = self._classify_regions(model, crops, texts) if crops else ([], [])
        results = self._build_results(boxes, pred_labels, scores, texts)
        return results

    # -------- helpers --------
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
            texts: List[str] = []
            self._ocr_model.eval()
            for i in range(0, len(rois_bgr), OCR_BATCH_SIZE):
                batch = rois_bgr[i:i+OCR_BATCH_SIZE]
                pil_list = []
                for roi in batch:
                    if roi is None or roi.size == 0:
                        pil_list.append(Image.fromarray(np.zeros((8,8,3), dtype=np.uint8)))
                    else:
                        rgb = cv2.cvtColor(roi, cv2.COLOR_BGR2RGB)
                        pil_list.append(Image.fromarray(rgb))
                pixel_values = _preprocess_pils(pil_list, self._pparams).to(self.device)
                gen = self._ocr_model.generate(
                    pixel_values=pixel_values,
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
