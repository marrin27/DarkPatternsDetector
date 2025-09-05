"""Worker de auditoría en cola para procesar capturas bajo demanda.

Pipeline por captura: detector → OCR por ROI (single-try, timeout) → 
clasificación multimodal → fusión + NMS/Soft-NMS.

VERSIÓN AJUSTADA A TUS RESTRICCIONES:
- Máx. 50 ROIs por detección (cap tras NMS)                  # CAMBIO
- Timeout OCR por ROI = 10s                                  # CAMBIO
- Máx. 512 caracteres de texto por ROI                       # CAMBIO

ELIMINADO:
- Skip por tamaño mínimo de ROI
- Cap de lado largo antes del OCR
- Propuestas por texto “cada N frames” → ahora siempre
"""

from __future__ import annotations
import os, queue, threading
from typing import List, Tuple, Dict, Optional

import cv2
import numpy as np
import torch
from PIL import Image
from PyQt6.QtCore import QObject, pyqtSignal, pyqtSlot

# ============================
# Constants (via config.constants; fallbacks)
# ============================
try:
    from config import constants as C
except Exception:
    class _C:
        CONFIDENCE_THRESHOLD = 0.0        # CAMBIO
        DOWNSCALE_FOR_DETECT = 0.75
        IMAGE_CROP_SIZE = 224
        LABELS = {}
        NMS_IOU = 0.5
        USE_SOFT_NMS = True
        SOFT_NMS_SIGMA = 0.5
        ALLOW_NO_TEXT = True             # CAMBIO
        MM_SCORE_WEIGHT = 1.0
        VISUAL_CUES_WEIGHT = 0.0
        TESSERACT_LANGS = "eng+spa"
        TESSERACT_OEM = 3
        TESSERACT_PSM = 6
        TESSERACT_TIMEOUT_PER_ROI = 10.0  # CAMBIO
        OCR_DPI = 300
        OCR_UPSCALE_MIN_DIM = 96
        OCR_SKIP_MIN_DIM = 0              # CAMBIO
        MAX_OCR_LONG_SIDE = None          # CAMBIO
        TEXT_PROPOSALS_EVERY_N_FRAMES = 1 # irrelevante (siempre ON)
        TEXT_MIN_CONF = 40
        TEXT_CLUSTER_EPS_PX = 40
        MAX_ROIS_PER_FRAME = 50           # CAMBIO
        DEBUG_OCR_PRINTS = True
        LOG_MAX_CHARS = 512               # CAMBIO
        MAX_TEXT_CHARS_PER_ROI = 512      # CAMBIO
    C = _C()

CONFIDENCE_THRESHOLD = float(getattr(C, "CONFIDENCE_THRESHOLD", 0.0))
DOWNSCALE_FOR_DETECT = float(getattr(C, "DOWNSCALE_FOR_DETECT", 0.75))
IMAGE_CROP_SIZE      = int(getattr(C, "IMAGE_CROP_SIZE", 224))
LABELS               = dict(getattr(C, "LABELS", {}))
NMS_IOU              = float(getattr(C, "NMS_IOU", 0.5))
USE_SOFT_NMS         = bool(getattr(C, "USE_SOFT_NMS", True))
SOFT_NMS_SIGMA       = float(getattr(C, "SOFT_NMS_SIGMA", 0.5))
ALLOW_NO_TEXT        = bool(getattr(C, "ALLOW_NO_TEXT", True))
MM_SCORE_WEIGHT      = float(getattr(C, "MM_SCORE_WEIGHT", 1.0))
VISUAL_CUES_WEIGHT   = float(getattr(C, "VISUAL_CUES_WEIGHT", 0.0))

# OCR knobs
TESSERACT_LANGS             = str(getattr(C, "TESSERACT_LANGS", "eng+spa"))
TESSERACT_PSM               = int(getattr(C, "TESSERACT_PSM", 6))
TESSERACT_OEM               = int(getattr(C, "TESSERACT_OEM", 3))
TESSERACT_TIMEOUT_PER_ROI   = float(getattr(C, "TESSERACT_TIMEOUT_PER_ROI", 10.0))  # CAMBIO
OCR_DPI                     = int(getattr(C, "OCR_DPI", 300))
OCR_UPSCALE_MIN_DIM         = int(getattr(C, "OCR_UPSCALE_MIN_DIM", 96))
OCR_SKIP_MIN_DIM            = int(getattr(C, "OCR_SKIP_MIN_DIM", 0))                 # CAMBIO
MAX_OCR_LONG_SIDE           = getattr(C, "MAX_OCR_LONG_SIDE", None)                  # CAMBIO
TEXT_PROPOSALS_EVERY_N_FRAMES = int(getattr(C, "TEXT_PROPOSALS_EVERY_N_FRAMES", 1))
TEXT_MIN_CONF               = int(getattr(C, "TEXT_MIN_CONF", 40))
TEXT_CLUSTER_EPS_PX         = int(getattr(C, "TEXT_CLUSTER_EPS_PX", 40))
MAX_ROIS_PER_FRAME          = int(getattr(C, "MAX_ROIS_PER_FRAME", 50))              # CAMBIO
DEBUG_OCR_PRINTS            = bool(getattr(C, "DEBUG_OCR_PRINTS", True))
LOG_MAX_CHARS               = int(getattr(C, "LOG_MAX_CHARS", 512))                  # CAMBIO
MAX_TEXT_CHARS_PER_ROI      = int(getattr(C, "MAX_TEXT_CHARS_PER_ROI", 512))        # CAMBIO

# ============================
# Helpers compartidos
# ============================
from inference.vigilance_thread import (
    propose_rois_from_text,
    nms,
    soft_nms_gaussian,
    visual_cues_score,
)

# Tesseract path/config
try:
    from config.ocr_setup import configure_tesseract, build_tessdata_config
except Exception:
    from config.ocr_setup import configure_tesseract, build_tessdata_config  # type: ignore

import pytesseract

# ============================
# Model
# ============================
try:
    from model import MultimodalFasterRCNN_EfficientB0
except Exception:
    raise RuntimeError("Falta importar MultimodalFasterRCNN_EfficientB0")

def _to_tensor_224_from_rgb(rgb: np.ndarray) -> torch.Tensor:
    res = cv2.resize(rgb, (IMAGE_CROP_SIZE, IMAGE_CROP_SIZE), interpolation=cv2.INTER_LINEAR)
    return torch.from_numpy(res).permute(2, 0, 1).float() / 255.0

def _autocast_safe(enabled: bool, device_type: str = "cuda"):
    try:
        return torch.autocast(device_type=device_type, enabled=bool(enabled))
    except Exception:
        try:
            from torch.cuda.amp import autocast as _amp_autocast
            return _amp_autocast(enabled=bool(enabled))
        except Exception:
            class _Noop:
                def __enter__(self): return self
                def __exit__(self, a,b,c): return False
            return _Noop()

# ============================
# OCR por ROI — UN SOLO INTENTO / ROI (con timeout)
# ============================
_RUNTIME_TESS_LANGS = TESSERACT_LANGS

def _tess_config_str(psm: int) -> str:
    return f"-l {_RUNTIME_TESS_LANGS} --oem {TESSERACT_OEM} --psm {psm} --dpi {OCR_DPI} {build_tessdata_config()}"

def _ocr_once(roi_rgb: np.ndarray, dyn_psm: int) -> str:
    """Un único OCR por ROI con timeout. CAMBIO: sin cap de lado largo, sin skips."""
    try:
        if roi_rgb.ndim == 3:
            gray = cv2.cvtColor(roi_rgb, cv2.COLOR_RGB2GRAY)
            rgb  = roi_rgb
        else:
            gray = roi_rgb
            rgb  = cv2.cvtColor(gray, cv2.COLOR_GRAY2RGB)

        # CAMBIO: no limitar lado largo (MAX_OCR_LONG_SIDE desactivado)

        # Upscale útil si es pequeña (mejora no restrictiva)
        h, w = gray.shape[:2]
        target_min = max(int(OCR_UPSCALE_MIN_DIM), 120)
        if min(h, w) < target_min:
            s = float(target_min) / float(max(1, min(h, w)))
            new_w = max(1, int(round(w * s))); new_h = max(1, int(round(h * s)))
            rgb = cv2.resize(rgb, (new_w, new_h), interpolation=cv2.INTER_CUBIC)
            gray = cv2.resize(gray, (new_w, new_h), interpolation=cv2.INTER_CUBIC)

        cfg = _tess_config_str(int(dyn_psm))
        txt = pytesseract.image_to_string(gray, config=cfg, timeout=float(TESSERACT_TIMEOUT_PER_ROI))
        return (txt or "").replace("\x0c", "").strip()
    except Exception as e:
        if DEBUG_OCR_PRINTS:
            print(f"[ocr/audit] single-try error: {e}")
        return ""

# ============================
# Worker
# ============================
class AuditQueueWorker(QObject):
    processed   = pyqtSignal(int, object)
    queue_empty = pyqtSignal()
    error       = pyqtSignal(str)
    ready       = pyqtSignal()

    _use_amp = torch.cuda.is_available()

    def __init__(self, device: str, checkpoint_path: str, num_classes: int = 15,
                 text_model_name: str = "bert-base-multilingual-cased", parent=None):
        super().__init__(parent)
        self.device = torch.device(device if device else ("cuda" if torch.cuda.is_available() else "cpu"))
        self.checkpoint_path = checkpoint_path
        self.num_classes = int(num_classes)
        self.text_model_name = text_model_name

        self._q: "queue.Queue[Tuple[int, Image.Image]]" = queue.Queue()
        self._pending = 0
        self._pending_lock = threading.Lock()
        self._consumer_thr: Optional[threading.Thread] = None
        self._stop = False
        self._started = False
        self._last_empty = False
        self._model: Optional[MultimodalFasterRCNN_EfficientB0] = None
        self._frame_idx = 0

    # API
    @pyqtSlot()
    def start_worker(self):
        if self._started:
            return
        try:
            configure_tesseract(strict=False)
            # Fijar idiomas disponibles (no aborta si falla)
            try:
                cfg = f"--psm {TESSERACT_PSM} --oem {TESSERACT_OEM} {build_tessdata_config()}"
                avail = pytesseract.get_languages(config=cfg)
                if avail:
                    chosen = "eng+spa" if ("eng" in avail and "spa" in avail) else ("eng" if "eng" in avail else avail[0])
                    global _RUNTIME_TESS_LANGS
                    _RUNTIME_TESS_LANGS = chosen
            except Exception:
                pass
            self._init_model()
        except Exception as e:
            self.error.emit(f"Error inicializando auditoría: {e}")
            return
        self._stop = False
        self._consumer_thr = threading.Thread(target=self._consume_loop, name="AuditConsumer", daemon=True)
        self._consumer_thr.start()
        self._started = True
        self.ready.emit()

    def _init_model(self):
        self._model = MultimodalFasterRCNN_EfficientB0(
            num_classes=self.num_classes,
            text_model_name=self.text_model_name
        )
        # cargar checkpoint…
        self._model.eval()
        self._use_amp = torch.cuda.is_available()

    @pyqtSlot()
    def start(self):  # compat
        self.start_worker()

    @pyqtSlot(object, int)
    def enqueue(self, pil_img: Image.Image, seq_id: int):
        if self._stop: return
        with self._pending_lock:
            self._pending += 1
        self._q.put((seq_id, pil_img))

    @pyqtSlot()
    def request_stop(self):
        self._stop = True
        try:
            while not self._q.empty():
                self._q.get_nowait()
        except Exception:
            pass
        try:
            thr = self._consumer_thr
            self._consumer_thr = None
            if thr and thr.is_alive():
                thr.join(timeout=3.0)
        except Exception:
            pass

    def pending(self) -> int:
        with self._pending_lock:
            return self._pending

    # Loop
    def _consume_loop(self):
        while not self._stop:
            try:
                seq_id, pil_img = self._q.get(timeout=0.1)
            except queue.Empty:
                if self._pending == 0 and not self._last_empty:
                    self._last_empty = True
                    self.queue_empty.emit()
                continue
            try:
                self._last_empty = False
                result = self._process_one(pil_img)
                self.processed.emit(seq_id, result)
            except Exception as e:
                try:
                    import traceback
                    self.error.emit(traceback.format_exc())
                except Exception:
                    self.error.emit(str(e))
            finally:
                with self._pending_lock:
                    self._pending = max(0, self._pending - 1)

    # Core por captura
    @torch.inference_mode()
    def _detect(self, pil_img: Image.Image):
        pil_s = pil_img
        if float(DOWNSCALE_FOR_DETECT) != 1.0:
            w,h = pil_img.size
            pil_s = pil_img.resize((int(w*DOWNSCALE_FOR_DETECT), int(h*DOWNSCALE_FOR_DETECT)), Image.BILINEAR)
        arr = np.asarray(pil_s.convert("RGB"), dtype=np.uint8)
        x = torch.from_numpy(arr).permute(2,0,1).float()/255.0
        device_eff = self.device if (self.device.type=="cuda" and self._use_amp) else torch.device("cpu")
        x = x.to(device_eff, non_blocking=False)
        try:
            with _autocast_safe(enabled=(device_eff.type=="cuda" and self._use_amp), device_type="cuda"):
                out = self._model.detector([x])[0]
        except Exception:
            device_eff = torch.device("cpu")
            x = x.to(device_eff)
            with torch.no_grad():
                out = self._model.detector([x])[0]
            self._use_amp = False
        if float(DOWNSCALE_FOR_DETECT) != 1.0 and out.get("boxes") is not None:
            out["boxes"] = out["boxes"] / float(DOWNSCALE_FOR_DETECT)
        return out

    def _collect_rois(self, rgb: np.ndarray, det) -> List[Tuple[int,int,int,int]]:
        """Detector + OCR-clusters, NMS y cap a 50 ROIs (sin presupuestos)."""
        H,W = rgb.shape[:2]
        rois: List[Tuple[int,int,int,int]] = []

        # detector proposals
        if det is not None and det.get("boxes") is not None:
            boxes = det["boxes"].detach().cpu().tolist()
            for (x1,y1,x2,y2) in boxes:
                xi1,yi1,xi2,yi2 = map(int,(x1,y1,x2,y2))
                if xi1>=xi2 or yi1>=yi2: continue
                xi1=max(0,min(xi1,W-1)); xi2=max(0,min(xi2,W-1))
                yi1=max(0,min(yi1,H-1)); yi2=max(0,min(yi2,H-1))
                rois.append((xi1,yi1,xi2,yi2))

        # CAMBIO: propuestas por texto SIEMPRE (no “cada N frames”)
        try:
            rois.extend(propose_rois_from_text(rgb))
        except Exception as e:
            if DEBUG_OCR_PRINTS:
                print(f"[audit/text-proposals] fallo: {e}")

        if not rois:
            return []

        keep_idx = nms(rois, [1.0]*len(rois), iou_thr=float(NMS_IOU))
        rois = [rois[i] for i in keep_idx]

        # CAMBIO: tope duro a 50 ROIs por detección
        k = int(MAX_ROIS_PER_FRAME) if MAX_ROIS_PER_FRAME is not None else 50
        if k > 0 and len(rois) > k:
            rois = sorted(rois, key=lambda b: (b[2]-b[0])*(b[3]-b[1]), reverse=True)[:k]
        return rois

    def _crop(self, rgb: np.ndarray, box: Tuple[int,int,int,int]) -> np.ndarray:
        x1,y1,x2,y2 = box
        H,W = rgb.shape[:2]
        x1=max(0,min(x1,W-1)); x2=max(0,min(x2,W-1))
        y1=max(0,min(y1,H-1)); y2=max(0,min(y2,H-1))
        if x2<=x1 or y2<=y1: return np.zeros((0,0,3), dtype=np.uint8)
        return rgb[y1:y2, x1:x2, :]

    def _ocr_rois(self, rgb: np.ndarray, rois: List[Tuple[int,int,int,int]]) -> List[str]:
        """OCR por ROI (single-try), timeout 10s, sin saltos por tamaño, 512 chars máx."""
        texts=[]
        for i, box in enumerate(rois):
            crop = self._crop(rgb, box)
            h,w = crop.shape[:2] if crop.size else (0,0)
            # CAMBIO: no saltar por min-dim
            dyn_psm = 7 if min(h,w) < (int(OCR_UPSCALE_MIN_DIM)+20) else int(TESSERACT_PSM)
            txt = _ocr_once(crop, dyn_psm)
            txt = (txt or "").strip()
            if len(txt) > int(MAX_TEXT_CHARS_PER_ROI):    # CAMBIO
                txt = txt[:int(MAX_TEXT_CHARS_PER_ROI)]
            if DEBUG_OCR_PRINTS:
                tlog = (txt[:int(LOG_MAX_CHARS)] + "…") if len(txt) > int(LOG_MAX_CHARS) else txt
                print(f"[ocr/audit] roi#{i} {w}x{h} -> {repr(tlog)}")
            texts.append(txt)
        return texts

    def _prepare_crops(self, rgb: np.ndarray, rois: List[Tuple[int,int,int,int]]) -> List[torch.Tensor]:
        return [ _to_tensor_224_from_rgb(self._crop(rgb, b)) for b in rois ]

    def _classify(self, crops: List[torch.Tensor], texts: List[str]):
        device_eff = self.device if (self.device.type=="cuda" and self._use_amp) else torch.device("cpu")
        X = torch.stack(crops, dim=0).to(device_eff, non_blocking=False)
        with torch.inference_mode():
            try:
                with _autocast_safe(enabled=(device_eff.type=="cuda" and self._use_amp), device_type="cuda"):
                    logits = self._model.mm_infer(X, texts, device=device_eff)
            except Exception:
                device_eff = torch.device("cpu")
                X = X.to(device_eff)
                logits = self._model.mm_infer(X, texts, device=device_eff)
                self._use_amp = False
            probs = torch.softmax(logits, dim=-1)
            cls = probs.argmax(dim=-1).tolist()
            sc  = probs.max(dim=-1).values.tolist()
        return cls, sc

    def _process_one(self, pil_img: Image.Image):
        self._frame_idx += 1
        rgb = np.asarray(pil_img.convert("RGB"), dtype=np.uint8)

        # 1) Detect
        det = self._detect(pil_img)

        # 2) ROIs
        rois = self._collect_rois(rgb, det)
        if not rois:
            return pil_img, []

        # 3) OCR
        texts = self._ocr_rois(rgb, rois)

        # 4) Filtro por texto (ALLOW_NO_TEXT=True → no restringe)
        keep_idx = []
        for i, txt in enumerate(texts):
            if txt.strip() or ALLOW_NO_TEXT:
                keep_idx.append(i)
        if not keep_idx:
            keep_idx = list(range(len(rois)))
            if DEBUG_OCR_PRINTS:
                print("[audit] OCR vacío en todas las ROIs — fallback visual-only")
        rois  = [rois[i]  for i in keep_idx]
        texts = [texts[i] for i in keep_idx]

        # 5) Clasificación
        crops = self._prepare_crops(rgb, rois)
        cls_ids, mm_scores = self._classify(crops, texts)

        # 6) Fusión y NMS final
        H,W = rgb.shape[:2]
        fused=[]
        s = max(1e-6, MM_SCORE_WEIGHT + VISUAL_CUES_WEIGHT)
        mw = MM_SCORE_WEIGHT / s
        vw = VISUAL_CUES_WEIGHT / s
        for box, cid, ms, t in zip(rois, cls_ids, mm_scores, texts):
            vc = visual_cues_score(rgb, box, (H,W))
            score = float(np.clip(mw*float(ms) + vw*float(vc), 0.0, 1.0))
            label = LABELS.get(int(cid), str(cid))  # CAMBIO: sin umbral
            fused.append((box, label, score, t))

        if not fused:
            return pil_img, []

        pre_boxes  = [p[0] for p in fused]
        pre_scores = [p[2] for p in fused]
        if USE_SOFT_NMS:
            keep = soft_nms_gaussian(pre_boxes, pre_scores, iou_thr=float(NMS_IOU), sigma=float(SOFT_NMS_SIGMA))
        else:
            keep = nms(pre_boxes, pre_scores, iou_thr=float(NMS_IOU))
        final = [fused[i] for i in keep]
        return pil_img, final
