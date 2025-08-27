# inference/audit_worker.py  — CORREGIDO
from __future__ import annotations

import os
import warnings
from typing import List, Tuple, Sequence, Dict

import numpy as np
import pytesseract
import torch
from PIL import Image
from PyQt6.QtCore import QObject, pyqtSignal, pyqtSlot

# ──────────────────────────────────────────────────────────────
# Entorno + filtros de warnings (antes de cargar nada de torch)
# ──────────────────────────────────────────────────────────────
os.environ.setdefault("TRANSFORMERS_NO_TF", "1")
os.environ.setdefault("TRANSFORMERS_NO_FLAX", "1")
os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")

# Silencia SOLO los avisos de renombrado (ruido de PyTorch)
warnings.filterwarnings(
    "ignore", category=UserWarning,
    message=r".*contains `beta`.*renamed internally to `bias`.*",
)
warnings.filterwarnings(
    "ignore", category=UserWarning,
    message=r".*contains `gamma`.*renamed internally to `weight`.*",
)

# Tu clase real
from train.model import MultimodalFasterRCNN_EfficientB0


# Utilidades locales (sin depender de constantes externas)
def _pil_batch_to_bchw(pils: List[Image.Image], size: int = 224) -> torch.Tensor:
    """PIL list -> tensor (B,3,size,size) float32 [0,1]."""
    arrs = [np.asarray(im.resize((size, size)), dtype=np.uint8) for im in pils]
    x = torch.from_numpy(np.stack(arrs, axis=0))            # (B,H,W,3)
    x = x.permute(0, 3, 1, 2).contiguous().float() / 255.0  # (B,3,H,W)
    return x


class AuditWorker(QObject):
    """
    Auditoría por lotes:
      1) Usa el detector interno (Faster R-CNN) si se inicializa con init_detector=True.
      2) Para cada ROI detectado, hace OCR (TrOCR si está disponible, si no Tesseract).
      3) Clasifica cada ROI con model.mm_infer(crops, texts, device).
    """

    finished = pyqtSignal(list)  # -> [(PIL.Image, [detecciones])]
    error = pyqtSignal(str)

    # Valores por defecto internos (para no “inventar” constantes del proyecto)
 
    def __init__(
        self,
        images: Sequence[Image.Image],
        device: str,
        checkpoint_path: str,
        num_classes: int = 15,
        # ⚠️ CAMBIO CLAVE: alinear con el checkpoint entrenado (vocab 119 547)
        text_model_name: str = "bert-base-multilingual-cased",
        use_trocr: bool = False,
        trocr_dir: str = ""
    ):
        super().__init__(None)
        self.images = list(images)
        self.device = torch.device(device if device else ("cuda" if torch.cuda.is_available() else "cpu"))
        self.checkpoint_path = checkpoint_path
        self.num_classes = int(num_classes)
        self.text_model_name = text_model_name
        self.use_trocr = bool(use_trocr)
        self.trocr_dir = trocr_dir
        self._stop = False

        # Estado OCR
        self._ocr_model = None
        self._tok = None

    # ───────────────────────────────────────────────
    # CARGA ROBUSTA DEL CHECKPOINT
    # ───────────────────────────────────────────────
    def _load_checkpoint(self, model: torch.nn.Module, path: str) -> None:
        ckpt = torch.load(path, map_location=self.device)

        # 1) localizar state_dict
        sd: Dict[str, torch.Tensor]
        if isinstance(ckpt, dict):
            for k in ("model_state_dict", "state_dict", "model", "weights"):
                if k in ckpt and isinstance(ckpt[k], dict):
                    sd = ckpt[k]
                    break
            else:
                sd = {k: v for k, v in ckpt.items() if hasattr(v, "size")}
        else:
            sd = {}

        # 2) quitar prefijos comunes
        def _strip(k: str) -> str:
            for p in ("module.", "model.", "net.", "network."):
                if k.startswith(p):
                    return k[len(p):]
            return k
        sd = {_strip(k): v for k, v in sd.items()}

        # 3) remapeos de nombres (compatibilidad)
        remap = [
            ("visual_encoder.",  "vision_encoder."),
            ("image_encoder.",   "vision_encoder."),
            ("backbone.",        "vision_encoder."),
            ("language_encoder.","text_encoder."),
            ("bert.",            "text_encoder."),
        ]
        new_sd: Dict[str, torch.Tensor] = {}
        for k, v in sd.items():
            nk = k
            for a, b in remap:
                if nk.startswith(a):
                    nk = nk.replace(a, b, 1)
            for anchor in ("vision_encoder.", "text_encoder.", "mm_head.", "detector.", "rpn.", "roi_heads."):
                if anchor in nk and not nk.startswith(anchor):
                    nk = nk[nk.index(anchor):]
                    break
            new_sd[nk] = v

        missing, unexpected = model.load_state_dict(new_sd, strict=False)
        print(f"[audit_worker] checkpoint → missing={len(missing)}, unexpected={len(unexpected)}")

    # ───────────────────────────────────────────────
    # OCR (TrOCR si lo tienes local; si no, Tesseract)
    # ───────────────────────────────────────────────
    def _init_trocr(self):
        if not self.use_trocr:
            return
        try:
            from transformers import VisionEncoderDecoderModel, AutoTokenizer
            self._ocr_model = VisionEncoderDecoderModel.from_pretrained(
                self.trocr_dir, local_files_only=True
            ).to(self.device)
            self._ocr_model.eval()
            try:
                self._tok = AutoTokenizer.from_pretrained(self.trocr_dir, use_fast=True, local_files_only=True)
            except Exception:
                self._tok = AutoTokenizer.from_pretrained(self.trocr_dir, use_fast=False, local_files_only=True)
        except Exception as e:
            print(f"[audit_worker] TrOCR desactivado: {e}")
            self._ocr_model, self._tok = None, None

    @pyqtSlot()
    def request_stop(self):
        self._stop = True

    # ───────────────────────────────────────────────
    # BUCLE PRINCIPAL
    # ───────────────────────────────────────────────
    @pyqtSlot()
    def run(self):
        try:
            self._init_trocr()

            # init_detector=True para poder usar forward() como detector
            model = MultimodalFasterRCNN_EfficientB0(
                num_classes=self.num_classes,
                text_model_name=self.text_model_name,  # ← usa BERT m-cased
                init_detector=True,
                text_dropout_p=0.10,
                text_max_len=128
            ).to(self.device)

            # Carga pesos finos (ROI classifier + parte visual y textual)
            self._load_checkpoint(model, self.checkpoint_path)
            model.eval()

            results = []
            with torch.no_grad():
                for pil_img in self.images:
                    if self._stop:
                        break
                    dets = self._process_image(model, pil_img)
                    results.append((pil_img.copy(), dets))

            if not self._stop:
                self.finished.emit(results)

        except Exception as e:
            self.error.emit(str(e))

    # ───────────────────────────────────────────────
    # PROCESADO DE UNA IMAGEN
    # ───────────────────────────────────────────────
    def _process_image(self, model: MultimodalFasterRCNN_EfficientB0, pil_img: Image.Image) -> list:
        # (opcional) downscale para acelerar el detector
        det_img = pil_img
        sx = sy = 1.0
        if 0.0 < self._DOWNSCALE_FOR_DETECT < 1.0:
            w, h = pil_img.size
            nw, nh = int(w * self._DOWNSCALE_FOR_DETECT), int(h * self._DOWNSCALE_FOR_DETECT)
            det_img = pil_img.resize((nw, nh), Image.BILINEAR)
            sx, sy = w / nw, h / nh

        # 1) Detección con el forward() del propio modelo
        boxes = self._detect_with_model(model, det_img)

        # Reescala si hubo downscale
        scaled = []
        for (x1, y1, x2, y2, sc) in boxes[: self._MAX_DETECTIONS]:
            x1 = int(round(x1 * sx)); x2 = int(round(x2 * sx))
            y1 = int(round(y1 * sy)); y2 = int(round(y2 * sy))
            scaled.append((x1, y1, x2, y2, sc))

        # 2) OCR por ROI
        texts = self._ocr_rois(pil_img, scaled)

        # 3) Clasificación multimodal con mm_infer (crops + texto)
        crops = [pil_img.crop((x1, y1, x2, y2)) for (x1, y1, x2, y2, _) in scaled]
        if crops:
            x = _pil_batch_to_bchw(crops, 224).to(self.device)
            logits = model.mm_infer(x, texts, device=self.device)
            probs = torch.softmax(logits, dim=-1)
            cls_ids = probs.argmax(dim=-1).tolist()
            mm_scores = probs.max(dim=-1).values.tolist()
        else:
            cls_ids, mm_scores = [], []

        # 4) Ensambla salida
        out = []
        for (x1, y1, x2, y2, sc), cid, ms, tx in zip(scaled, cls_ids, mm_scores, texts):
            out.append({
                "bbox": [x1, y1, x2, y2],
                "det_score": float(sc),
                "class_id": int(cid),
                "mm_score": float(ms),
                "ocr_text": tx or ""
            })
        return out

    # ───────────────────────────────────────────────
    # Detector basado en forward() (Faster R-CNN interno)
    # ───────────────────────────────────────────────
    def _detect_with_model(self, model: MultimodalFasterRCNN_EfficientB0, pil_img: Image.Image):
        arr = np.asarray(pil_img, dtype=np.uint8)
        t = torch.from_numpy(arr).float().to(self.device)   # (H,W,3)
        t = t.permute(2, 0, 1).unsqueeze(0) / 255.0         # (1,3,H,W)
        with torch.no_grad():
            preds = model(t)  # → list[dict] con 'boxes' y 'scores'
        boxes = []
        for d in preds:
            bb = d.get("boxes"); sc = d.get("scores")
            if bb is None or sc is None:
                continue
            for b, s in zip(bb, sc):
                s = float(s)
                if s >= self._CONF_THRESHOLD:
                    x1, y1, x2, y2 = [int(round(v)) for v in b.tolist()]
                    boxes.append((x1, y1, x2, y2, s))
        return boxes

    # ───────────────────────────────────────────────
    # OCR por ROI (TrOCR si disponible; si no, Tesseract)
    # ───────────────────────────────────────────────
    def _ocr_rois(self, pil_img: Image.Image, boxes: List[Tuple[int,int,int,int,float]]) -> List[str]:
        if not boxes:
            return []
        rois = [pil_img.crop((x1, y1, x2, y2)) for (x1, y1, x2, y2, _) in boxes]

        # TrOCR local
        if self._ocr_model is not None and self._tok is not None:
            texts: List[str] = []
            for i in range(0, len(rois), self._OCR_BATCH_SIZE):
                batch = rois[i:i+self._OCR_BATCH_SIZE]
                x = _pil_batch_to_bchw(batch, 224).to(self.device)
                with torch.no_grad():
                    gen = self._ocr_model.generate(
                        pixel_values=x,
                        num_beams=self._OCR_NUM_BEAMS,
                        max_new_tokens=self._OCR_MAX_NEW_TOKENS,
                        early_stopping=True,
                    )
                texts.extend(self._tok.batch_decode(gen, skip_special_tokens=True))
            return [t.strip() for t in texts]

        # Fallback: Tesseract
        texts = []
        for roi in rois:
            try:
                txt = pytesseract.image_to_string(roi, lang="eng", timeout=self._TESS_TIMEOUT)
            except Exception:
                txt = ""
            texts.append((txt or "").strip())
        return texts
