"""
vigilance_thread.py — LIVE con OCR por pytesseract, propuestas basadas en texto,
fusión multimodal+visuales y Soft-NMS.

(Se mantienen tus funcionalidades. Solo se añaden:)
- Filtro por confianza mínima 0.80                                    # CAMBIO
- Filtro de texto (≥2 alfanuméricos) salvo ALLOW_NO_TEXT               # CAMBIO
- Normalización de umbral si llega en porcentaje                       # CAMBIO
"""

from __future__ import annotations
import threading, time, os, re  # CAMBIO: re para el filtro OCR
from typing import List, Tuple, Optional

import cv2
import numpy as np
import torch
import mss
from PIL import Image
from PyQt6.QtCore import QThread, pyqtSignal, pyqtSlot
import pytesseract
from config.ocr_setup import configure_tesseract, build_tessdata_config

# =========================
# Carga directa de constants
# =========================
from config import constants as C

DEVICE                    = C.DEVICE
CONFIDENCE_THRESHOLD      = C.CONFIDENCE_THRESHOLD
# CAMBIO: normaliza si viene en % (80 → 0.8)
if CONFIDENCE_THRESHOLD > 1.0:
    CONFIDENCE_THRESHOLD /= 100.0

LABELS                    = C.LABELS
ALLOW_NO_TEXT             = bool(C.ALLOW_NO_TEXT)  # CAMBIO
TESSERACT_TIMEOUT_PER_ROI = C.TESSERACT_TIMEOUT_PER_ROI
DOWNSCALE_FOR_DETECT      = C.DOWNSCALE_FOR_DETECT
NMS_IOU                   = C.NMS_IOU
IMAGE_CROP_SIZE           = C.IMAGE_CROP_SIZE
TESSERACT_LANGS           = C.TESSERACT_LANGS
TESSERACT_OEM             = C.TESSERACT_OEM
TESSERACT_PSM             = C.TESSERACT_PSM
OCR_DPI                   = C.OCR_DPI

# Opcionales con valores mínimos por si no estuvieran
try:
    OCR_UPSCALE_MIN_DIM = int(C.OCR_UPSCALE_MIN_DIM)
except Exception:
    OCR_UPSCALE_MIN_DIM = 96
try:
    MAX_TEXT_CHARS_PER_ROI = int(C.MAX_TEXT_CHARS_PER_ROI)
except Exception:
    MAX_TEXT_CHARS_PER_ROI = 512
try:
    DEBUG_OCR_PRINTS = bool(C.DEBUG_OCR_PRINTS)
except Exception:
    DEBUG_OCR_PRINTS = True
try:
    MAX_ROIS_PER_FRAME = int(C.MAX_DETECTIONS)
except Exception:
    MAX_ROIS_PER_FRAME = 50

# =========================
# Geometría / NMS
# =========================
from typing import List as _List, Tuple as _Tuple

def iou(a: _Tuple[int,int,int,int], b: _Tuple[int,int,int,int]) -> float:
    ax1, ay1, ax2, ay2 = a
    bx1, by1, bx2, by2 = b
    inter_x1 = max(ax1, bx1); inter_y1 = max(ay1, by1)
    inter_x2 = min(ax2, bx2); inter_y2 = min(ay2, by2)
    iw = max(0, inter_x2 - inter_x1); ih = max(0, inter_y2 - inter_y1)
    inter = iw * ih
    if inter <= 0: return 0.0
    ua = max(1, (ax2-ax1)*(ay2-ay1)); ub = max(1, (bx2-bx1)*(by2-by1))
    return inter / float(ua + ub - inter)

def nms(boxes: _List[_Tuple[int,int,int,int]], scores: _List[float], iou_thr=0.5):
    keep=[]
    idxs=list(range(len(boxes)))
    idxs.sort(key=lambda i: scores[i], reverse=True)
    while idxs:
        i=idxs.pop(0)
        keep.append(i)
        idxs=[j for j in idxs if iou(boxes[i], boxes[j]) < iou_thr]
    return keep

# =========================
# OCR helpers
# =========================
def _tess_config_str(psm: int) -> str:
    return f"-l {TESSERACT_LANGS} --oem {int(TESSERACT_OEM)} --psm {int(psm)} --dpi {int(OCR_DPI)} {build_tessdata_config()}"

def run_ocr_pytesseract2(roi_rgb: np.ndarray, dyn_psm: int) -> str:
    """OCR por ROI con timeout. Sin cap de lado largo."""
    if roi_rgb.ndim == 3:
        gray = cv2.cvtColor(roi_rgb, cv2.COLOR_RGB2GRAY)
    else:
        gray = roi_rgb
    h, w = gray.shape[:2]
    target_min = max(int(OCR_UPSCALE_MIN_DIM), 120)
    if min(h, w) < target_min:
        s = float(target_min) / float(max(1, min(h, w)))
        new_w = max(1, int(round(w * s))); new_h = max(1, int(round(h * s)))
        gray = cv2.resize(gray, (new_w, new_h), interpolation=cv2.INTER_CUBIC)
    cfg = _tess_config_str(dyn_psm)
    try:
        txt = pytesseract.image_to_string(gray, config=cfg, timeout=float(TESSERACT_TIMEOUT_PER_ROI))
        return (txt or "").replace("\x0c", "").strip()
    except Exception:
        return ""

# =========================
# Hilo principal
# =========================
class VigilanceThread(QThread):
    result_ready = pyqtSignal(object)
    error        = pyqtSignal(str)

    def __init__(self, model, interval_ms: int = 350, parent=None):
        super().__init__(parent)
        self.setObjectName("LiveThread")
        self._model = model
        self._interval_ms = int(interval_ms)
        self._stop = False
        self._run_flag = False
        self._wake = threading.Event()
        self._sct: Optional[mss.mss] = None
        self._use_amp = torch.cuda.is_available() and (str(DEVICE).startswith("cuda"))
        self._downscale = float(DOWNSCALE_FOR_DETECT)

    @pyqtSlot()
    def pause(self):  self._run_flag=False; self._wake.clear()

    @pyqtSlot()
    def resume(self): self._run_flag=True;  self._wake.set()

    @pyqtSlot(int)
    def update_interval(self, ms: int): self._interval_ms = max(80, min(2000, int(ms)))

    @pyqtSlot()
    def request_stop(self):
        self._stop=True; self._run_flag=False; self._wake.set()

    def _grab_screen(self) -> tuple[Image.Image, np.ndarray]:
        if self._sct is None:
            self._sct = mss.mss()
        mons = getattr(self._sct, 'monitors', None) or []
        idx = 1 if (isinstance(mons, list) and len(mons) > 1) else 0
        region = mons[idx] if mons else None
        if region is None:
            raise RuntimeError('MSS no encontró monitores')
        bgra = np.array(self._sct.grab(region), dtype=np.uint8)
        bgr  = bgra[:, :, :3]
        rgb  = bgr[:, :, ::-1].copy()
        return Image.fromarray(rgb, "RGB"), rgb

    @torch.inference_mode()
    def _detect(self, pil_img: Image.Image):
        pil_s = pil_img
        if self._downscale != 1.0:
            w,h=pil_img.size
            pil_s = pil_img.resize((int(w*self._downscale), int(h*self._downscale)), Image.BILINEAR)
        arr = np.asarray(pil_s, dtype=np.uint8).copy()
        x = torch.from_numpy(arr).permute(2,0,1).float()/255.0
        device_eff = DEVICE if (str(DEVICE).startswith("cuda") and self._use_amp) else torch.device("cpu")
        x = x.to(device_eff, non_blocking=False)
        try:
            with torch.autocast("cuda", enabled=(device_eff.type=="cuda" and self._use_amp)):
                out = self._model.detector([x])[0]
        except Exception:
            device_eff = torch.device("cpu")
            x = x.to(device_eff)
            with torch.no_grad():
                out = self._model.detector([x])[0]
            self._use_amp = False
        if self._downscale != 1.0 and out.get('boxes') is not None:
            out['boxes'] = out['boxes'] / self._downscale
        return out

    def _collect_rois(self, rgb: np.ndarray, det) -> List[Tuple[int,int,int,int]]:
        """Une propuestas del detector y aplica NMS. Sin filtro por área mínima."""
        H,W = rgb.shape[:2]
        rois: list[tuple[int,int,int,int]] = []

        # 1) Cajas del detector
        if det is not None and det.get('boxes') is not None:
            boxes = det['boxes'].detach().cpu().tolist()
            for (x1,y1,x2,y2) in boxes:
                xi1, yi1, xi2, yi2 = map(int, (x1,y1,x2,y2))
                if xi1>=xi2 or yi1>=yi2: continue
                xi1=max(0,min(xi1,W-1)); xi2=max(0,min(xi2,W-1))
                yi1=max(0,min(yi1,H-1)); yi2=max(0,min(yi2,H-1))
                rois.append((xi1,yi1,xi2,yi2))  # (sin filtro por área)

        if not rois:
            return []

        # 2) NMS
        keep_idx = nms(rois, [1.0]*len(rois), iou_thr=float(NMS_IOU))
        rois = [rois[i] for i in keep_idx]

        # 3) Límite de ROIs
        k = int(MAX_ROIS_PER_FRAME) if MAX_ROIS_PER_FRAME is not None else 50
        if k > 0 and len(rois) > k:
            rois = sorted(rois, key=lambda b: (b[2]-b[0])*(b[3]-b[1]), reverse=True)[:k]
        return rois

    def _to_tensor_224_from_rgb(self, rgb: np.ndarray) -> torch.Tensor:
        res = cv2.resize(rgb, (IMAGE_CROP_SIZE, IMAGE_CROP_SIZE), interpolation=cv2.INTER_LINEAR)
        return torch.from_numpy(res).permute(2, 0, 1).float() / 255.0

    def _prepare_crops(self, rgb: np.ndarray, rois: List[Tuple[int,int,int,int]]) -> List[torch.Tensor]:
        return [ self._to_tensor_224_from_rgb(self._crop(rgb, box)) for box in rois ]

    def _crop(self, rgb: np.ndarray, box: Tuple[int,int,int,int]) -> np.ndarray:
        x1,y1,x2,y2 = box
        H,W = rgb.shape[:2]
        x1=max(0,min(x1,W-1)); x2=max(0,min(x2,W-1))
        y1=max(0,min(y1,H-1)); y2=max(0,min(y2,H-1))
        if x2<=x1 or y2<=y1: return np.zeros((0,0,3), dtype=np.uint8)
        return rgb[y1:y2, x1:x2, :]

    def _ocr_rois(self, rgb: np.ndarray, rois: List[Tuple[int,int,int,int]]) -> List[str]:
        """OCR por ROI — timeout y truncado a 512 chars. Sin 'skip' por tamaño."""
        texts=[]
        for i, box in enumerate(rois):
            roi = self._crop(rgb, box)
            h,w = roi.shape[:2] if roi.size else (0,0)
            dyn_psm = 7 if min(h,w) < (int(OCR_UPSCALE_MIN_DIM)+20) else int(TESSERACT_PSM)
            txt = run_ocr_pytesseract2(roi, dyn_psm)
            txt = (txt or "").strip()
            if len(txt) > int(MAX_TEXT_CHARS_PER_ROI):
                txt = txt[:int(MAX_TEXT_CHARS_PER_ROI)]
            if DEBUG_OCR_PRINTS:
                tlog = (txt[:120] + "…") if len(txt) > 120 else txt
                print(f"[ocr/live] roi#{i} {w}x{h} -> {repr(tlog)}")
            texts.append(txt)
        return texts

    def _classify(self, crops: List[torch.Tensor], texts: List[str]):
        device_eff = DEVICE if (str(DEVICE).startswith("cuda") and self._use_amp) else torch.device("cpu")
        X = torch.stack(crops, dim=0).to(device_eff, non_blocking=False)
        with torch.inference_mode():
            try:
                with torch.autocast("cuda", enabled=(device_eff.type=="cuda" and self._use_amp)):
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

    def _run_once(self):
        # 0) Captura
        pil, rgb = self._grab_screen()

        # 1) ROIs
        det  = self._detect(pil)
        rois = self._collect_rois(rgb, det)
        if DEBUG_OCR_PRINTS: print(f"[live] propuestas total={len(rois)}")
        if not rois:
            self.result_ready.emit({'result': (pil, [])})
            return

        # 2) OCR
        texts = self._ocr_rois(rgb, rois)

        # 3) Filtro por texto ≥2 alfanuméricos (salvo ALLOW_NO_TEXT)         # CAMBIO
        keep = []
        for i, t in enumerate(texts):
            if ALLOW_NO_TEXT:
                keep.append(i)
            else:
                if len(re.findall(r"[A-Za-z0-9]", t or "")) >= 2:
                    keep.append(i)
        rois  = [rois[i]  for i in keep]
        texts = [texts[i] for i in keep]
        if not rois:
            self.result_ready.emit({'result': (pil, [])})
            return

        # 4) Clasificación multimodal
        crops = [self._crop(rgb, b) for b in rois]
        crops = [self._to_tensor_224_from_rgb(c) for c in crops]
        cls_ids, mm_scores = self._classify(crops, texts)

        # 5) Filtro por confianza + NMS final                               # CAMBIO
        fused=[]
        for box, cid, ms, t in zip(rois, cls_ids, mm_scores, texts):
            if ms >= CONFIDENCE_THRESHOLD:
                label = LABELS.get(int(cid), str(cid))
                fused.append((box, label, float(ms), t))

        if not fused:
            self.result_ready.emit({'result': (pil, [])})
            return

        pre_boxes  = [p[0] for p in fused]
        pre_scores = [p[2] for p in fused]
        keep_idx = nms(pre_boxes, pre_scores, iou_thr=float(NMS_IOU))
        final = [fused[i] for i in keep_idx]

        self.result_ready.emit({'result': (pil, final)})

    def run(self):
        try: torch.set_grad_enabled(False)
        except: pass
        try:
            configure_tesseract(True)
        except Exception as e:
            self.error.emit(f"Error config Tesseract: {e}"); return

        self._run_flag = True
        while not self._stop:
            if not self._run_flag:
                self._wake.wait(timeout=0.05)
                continue
            t0 = time.perf_counter()
            try:
                self._run_once()
            except Exception as e:
                self.error.emit(str(e))
            dt = max(0.0, self._interval_ms/1000.0 - (time.perf_counter()-t0))
            time.sleep(dt)
