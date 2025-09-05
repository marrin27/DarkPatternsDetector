"""
vigilance_thread.py — LIVE con OCR por pytesseract, propuestas basadas en texto,
fusión multimodal+visuales y Soft-NMS.

VERSIÓN AJUSTADA A TUS RESTRICCIONES:
- Máx. ROIs por detección = MAX_ROIS_PER_FRAME (=50)             # CAMBIO
- Timeout OCR por ROI = TESSERACT_TIMEOUT_PER_ROI (=10s)         # CAMBIO
- Máx. 512 caracteres de texto por ROI                           # CAMBIO

ELIMINADO:
- Skips por tamaño mínimo de ROI
- Cap de lado largo antes del OCR
- Propuestas por texto “cada N frames” (ahora en cada iteración)
- Umbral de confianza (CONFIDENCE_THRESHOLD=0.0)

Se conserva:
- AMP con degradación segura
- Selección tolerante de idiomas Tesseract
- NMS/Soft-NMS
"""

from __future__ import annotations
import threading, time, os
from typing import List, Tuple, Optional

import cv2
import numpy as np
import torch
import mss
from PIL import Image
from PyQt6.QtCore import QThread, pyqtSignal, pyqtSlot
import pytesseract
from pytesseract import Output as TessOutput

from config.ocr_setup import configure_tesseract, build_tessdata_config

# =========================
# Fallbacks y carga de constants
# =========================
def _fallback_constants():
    return dict(
        DEVICE=torch.device("cuda" if torch.cuda.is_available() else "cpu"),
        CONFIDENCE_THRESHOLD=0.0,               # CAMBIO
        IMAGE_CROP_SIZE=224,
        DOWNSCALE_FOR_DETECT=0.75,
        TESSERACT_TIMEOUT_PER_ROI=10.0,         # CAMBIO
        TESSERACT_LANGS="eng+spa",
        TESSERACT_OEM=3,
        TESSERACT_PSM=6,
        OCR_SKIP_MIN_DIM=0,                     # CAMBIO (desactivado)
        OCR_UPSCALE_MIN_DIM=96,
        OCR_DPI=300,
        OCR_MAX_ATTEMPTS=2,
        MAX_OCR_LONG_SIDE=None,                 # CAMBIO (desactivado)
        TEXT_PROPOSALS_EVERY_N_FRAMES=1,        # irrelevante (siempre ON)
        TEXT_MIN_CONF=40,
        TEXT_CLUSTER_EPS_PX=40,
        LABELS={},
        NMS_IOU=0.5,
        USE_SOFT_NMS=True,
        SOFT_NMS_SIGMA=0.5,
        VISUAL_CUES_WEIGHT=0.0,
        MM_SCORE_WEIGHT=1.0,
        ALLOW_NO_TEXT=True,                     # CAMBIO
        MAX_ROIS_PER_FRAME=50,                  # CAMBIO
        DEBUG_OCR_PRINTS=True,
        LOG_MAX_CHARS=512,                      # CAMBIO
        MAX_TEXT_CHARS_PER_ROI=512,             # CAMBIO
    )

_c = _fallback_constants()
try:
    from config import constants as _CFG
except Exception:
    _CFG = None

def _cfg_get(name, default):
    return getattr(_CFG, name, default) if _CFG is not None else default

DEVICE                   = _cfg_get("DEVICE", _c["DEVICE"])  # type: ignore
CONFIDENCE_THRESHOLD     = _cfg_get("CONFIDENCE_THRESHOLD", _c["CONFIDENCE_THRESHOLD"])  # type: ignore
LABELS                   = _cfg_get("LABELS", _c["LABELS"])  # type: ignore
TESSERACT_TIMEOUT_PER_ROI= _cfg_get("TESSERACT_TIMEOUT_PER_ROI", _c["TESSERACT_TIMEOUT_PER_ROI"])  # type: ignore
DOWNSCALE_FOR_DETECT     = _cfg_get("DOWNSCALE_FOR_DETECT", _c["DOWNSCALE_FOR_DETECT"])  # type: ignore
NMS_IOU                  = _cfg_get("NMS_IOU", _c["NMS_IOU"])  # type: ignore
USE_SOFT_NMS             = _cfg_get("USE_SOFT_NMS", _c["USE_SOFT_NMS"])  # type: ignore
SOFT_NMS_SIGMA           = _cfg_get("SOFT_NMS_SIGMA", _c["SOFT_NMS_SIGMA"])  # type: ignore
ALLOW_NO_TEXT            = _cfg_get("ALLOW_NO_TEXT", _c["ALLOW_NO_TEXT"])  # type: ignore
TEXT_MIN_CONF            = _cfg_get("TEXT_MIN_CONF", _c["TEXT_MIN_CONF"])  # type: ignore
TEXT_CLUSTER_EPS_PX      = _cfg_get("TEXT_CLUSTER_EPS_PX", _c["TEXT_CLUSTER_EPS_PX"])  # type: ignore
IMAGE_CROP_SIZE          = _cfg_get("IMAGE_CROP_SIZE", _c["IMAGE_CROP_SIZE"])  # type: ignore
TESSERACT_LANGS          = _cfg_get("TESSERACT_LANGS", _c["TESSERACT_LANGS"])  # type: ignore
TESSERACT_OEM            = _cfg_get("TESSERACT_OEM", _c["TESSERACT_OEM"])  # type: ignore
TESSERACT_PSM            = _cfg_get("TESSERACT_PSM", _c["TESSERACT_PSM"])  # type: ignore
OCR_SKIP_MIN_DIM         = _cfg_get("OCR_SKIP_MIN_DIM", _c["OCR_SKIP_MIN_DIM"])  # type: ignore
OCR_UPSCALE_MIN_DIM      = _cfg_get("OCR_UPSCALE_MIN_DIM", _c["OCR_UPSCALE_MIN_DIM"])  # type: ignore
OCR_DPI                  = _cfg_get("OCR_DPI", _c["OCR_DPI"])  # type: ignore
DEBUG_OCR_PRINTS         = _cfg_get("DEBUG_OCR_PRINTS", _c["DEBUG_OCR_PRINTS"])  # type: ignore
MM_SCORE_WEIGHT          = _cfg_get("MM_SCORE_WEIGHT", _c["MM_SCORE_WEIGHT"])  # type: ignore
VISUAL_CUES_WEIGHT       = _cfg_get("VISUAL_CUES_WEIGHT", _c["VISUAL_CUES_WEIGHT"])  # type: ignore
MAX_ROIS_PER_FRAME       = _cfg_get("MAX_ROIS_PER_FRAME", _c["MAX_ROIS_PER_FRAME"])  # type: ignore
TEXT_PROPOSALS_EVERY_N_FRAMES = _cfg_get("TEXT_PROPOSALS_EVERY_N_FRAMES", _c["TEXT_PROPOSALS_EVERY_N_FRAMES"])  # type: ignore
MAX_OCR_LONG_SIDE        = _cfg_get("MAX_OCR_LONG_SIDE", _c["MAX_OCR_LONG_SIDE"])  # type: ignore
OCR_MAX_ATTEMPTS         = _cfg_get("OCR_MAX_ATTEMPTS", _c["OCR_MAX_ATTEMPTS"])  # type: ignore
LOG_MAX_CHARS            = _cfg_get("LOG_MAX_CHARS", _c["LOG_MAX_CHARS"])  # type: ignore
MAX_TEXT_CHARS_PER_ROI   = _cfg_get("MAX_TEXT_CHARS_PER_ROI", _c["MAX_TEXT_CHARS_PER_ROI"])  # type: ignore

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

def soft_nms_gaussian(boxes: _List[_Tuple[int,int,int,int]], scores: _List[float], iou_thr=0.5, sigma=0.5):
    import math
    scores = scores[:]
    idxs=list(range(len(boxes)))
    keep=[]
    while idxs:
        best=max(idxs, key=lambda i:scores[i]); idxs.remove(best); keep.append(best)
        for j in list(idxs):
            ov = iou(boxes[best], boxes[j])
            if ov>iou_thr:
                scores[j] *= math.exp(-(ov*ov)/float(sigma))
    return keep

# =========================
# Propuestas por texto
# =========================
def _tess_config_str(psm: int) -> str:
    return f"-l {TESSERACT_LANGS} --oem {int(TESSERACT_OEM)} --psm {int(psm)} --dpi {int(OCR_DPI)} {build_tessdata_config()}"

def run_ocr_pytesseract2(roi_rgb: np.ndarray, dyn_psm: int) -> str:
    """OCR por ROI con timeout y hasta OCR_MAX_ATTEMPTS preprocesos.
    CAMBIO: sin cap por lado largo."""
    if roi_rgb.ndim == 3:
        rgb = roi_rgb
        gray = cv2.cvtColor(roi_rgb, cv2.COLOR_RGB2GRAY)
    else:
        gray = roi_rgb
        rgb = cv2.cvtColor(gray, cv2.COLOR_GRAY2RGB)
    h, w = gray.shape[:2]

    # CAMBIO: no limitar lado largo (MAX_OCR_LONG_SIDE desactivado)

    # Upscale útil si es pequeño (no es restricción; mejora legibilidad)
    target_min = max(int(OCR_UPSCALE_MIN_DIM), 120)
    if min(h, w) < target_min:
        scale = float(target_min) / float(max(1, min(h, w)))
        new_w = max(1, int(round(w * scale))); new_h = max(1, int(round(h * scale)))
        rgb = cv2.resize(rgb, (new_w, new_h), interpolation=cv2.INTER_CUBIC)
        gray = cv2.resize(gray, (new_w, new_h), interpolation=cv2.INTER_CUBIC)

    cfg = _tess_config_str(dyn_psm)
    attempts_left = int(max(1, int(OCR_MAX_ATTEMPTS))) if isinstance(OCR_MAX_ATTEMPTS, (int,float)) else 2

    # 1) Gray directo
    if attempts_left > 0:
        try:
            txt = pytesseract.image_to_string(gray, config=cfg, timeout=float(TESSERACT_TIMEOUT_PER_ROI))
            txt = (txt or "").replace("\x0c", "").strip()
            if txt: return txt
        except Exception:
            pass
        attempts_left -= 1

    # 2) Otsu (+ invertida)
    if attempts_left > 0:
        try:
            gray_blur = cv2.GaussianBlur(gray, (3, 3), 0)
            _, bw = cv2.threshold(gray_blur, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
            for img in [bw, cv2.bitwise_not(bw)]:
                try:
                    txt = pytesseract.image_to_string(img, config=cfg, timeout=float(TESSERACT_TIMEOUT_PER_ROI))
                    txt = (txt or "").replace("\x0c", "").strip()
                    if txt: return txt
                except Exception:
                    pass
        except Exception:
            pass

    # 3) Adaptativa si quedan intentos
    if int(OCR_MAX_ATTEMPTS) >= 3:
        try:
            ad = cv2.adaptiveThreshold(gray, 255, cv2.ADAPTIVE_THRESH_GAUSSIAN_C,
                                       cv2.THRESH_BINARY, 31, 9)
            txt = pytesseract.image_to_string(ad, config=cfg, timeout=float(TESSERACT_TIMEOUT_PER_ROI))
            txt = (txt or "").replace("\x0c", "").strip()
            if txt: return txt
        except Exception:
            pass
    return ""

def _words_from_tesseract(rgb: np.ndarray) -> list[tuple[int,int,int,int,str,float]]:
    """Extrae palabras con conf≥TEXT_MIN_CONF. CAMBIO: no se filtra por tamaño mínimo."""
    try:
        cfg = _tess_config_str(TESSERACT_PSM)
        data = pytesseract.image_to_data(rgb, output_type=TessOutput.DICT, config=cfg, timeout=float(TESSERACT_TIMEOUT_PER_ROI))
    except Exception:
        return []
    n = len(data.get('text', []))
    words = []
    for i in range(n):
        try:
            text = (data['text'][i] or '').strip()
            conf = float(data['conf'][i]) if str(data['conf'][i]).strip() not in ('', '-1') else -1
            x = int(data['left'][i]); y = int(data['top'][i]); w = int(data['width'][i]); h = int(data['height'][i])
        except Exception:
            continue
        if not text or len(text) < 2: continue
        if conf < float(TEXT_MIN_CONF): continue
        # CAMBIO: sin filtro por w/h mínimos
        words.append((x, y, x + w, y + h, text, conf))
    return words

# ======== Clustering texto → cajas ========
def _boxes_center_distance(b1, b2) -> float:
    x1 = (b1[0]+b1[2]) * 0.5; y1 = (b1[1]+b1[3]) * 0.5
    x2 = (b2[0]+b2[2]) * 0.5; y2 = (b2[1]+b2[3]) * 0.5
    return float(np.hypot(x1 - x2, y1 - y2))

def _merge_boxes(a, b):
    return (min(a[0], b[0]), min(a[1], b[1]), max(a[2], b[2]), max(a[3], b[3]))

def _cluster_boxes_greedy(words: list[tuple[int,int,int,int,str,float]], eps_px: int) -> list[tuple[int,int,int,int]]:
    if not words: return []
    clusters: List[Tuple[int,int,int,int]] = []
    for (x1,y1,x2,y2,_,_) in words:
        assigned = False
        for i, c in enumerate(clusters):
            if _boxes_center_distance(c, (x1,y1,x2,y2)) <= eps_px:
                clusters[i] = _merge_boxes(clusters[i], (x1,y1,x2,y2))
                assigned = True
                break
        if not assigned:
            clusters.append((x1,y1,x2,y2))
    return clusters

def _cluster_boxes_dbscan(words: list[tuple[int,int,int,int,str,float]], eps_px: int, min_samples: int = 1) -> list[tuple[int,int,int,int]]:
    try:
        from sklearn.cluster import DBSCAN  # type: ignore
        if not words: return []
        pts = np.array([[(w[0]+w[2])/2.0, (w[1]+w[3])/2.0] for w in words], dtype=np.float32)
        db = DBSCAN(eps=float(eps_px), min_samples=min_samples, metric='euclidean')
        labels = db.fit_predict(pts)
        rois = []
        used_noise = False
        for lab in set(labels.tolist()):
            if lab == -1:
                used_noise = True
                continue
            idxs = np.where(labels == lab)[0].tolist()
            xs1=[words[i][0] for i in idxs]; ys1=[words[i][1] for i in idxs]
            xs2=[words[i][2] for i in idxs]; ys2=[words[i][3] for i in idxs]
            x1=min(xs1); y1=min(ys1); x2=max(xs2); y2=max(ys2)
            w = x2-x1; h=y2-y1
            x1=int(max(0, x1-0.10*w)); y1=int(max(0, y1-0.10*h))
            x2=int(x2+0.10*w);        y2=int(y2+0.10*h)
            rois.append((x1,y1,x2,y2))
        if used_noise:
            for i, lab in enumerate(labels):
                if lab == -1:
                    x1,y1,x2,y2,_,_ = words[i]
                    rois.append((int(x1),int(y1),int(x2),int(y2)))
        return rois
    except Exception:
        return _cluster_boxes_greedy(words, eps_px)

def propose_rois_from_text(rgb: np.ndarray) -> List[Tuple[int,int,int,int]]:
    words = _words_from_tesseract(rgb)
    if not words:
        return []
    H,W = rgb.shape[:2]
    try:
        eps = int(max(16, min(TEXT_CLUSTER_EPS_PX, 0.05 * max(W, H))))
    except Exception:
        eps = 40
    try:
        rois = _cluster_boxes_dbscan(words, eps_px=eps, min_samples=1)
    except Exception:
        rois = [(int(x1),int(y1),int(x2),int(y2)) for (x1,y1,x2,y2,_,_) in words]
    if not rois:
        return []
    keep = nms(rois, [1.0]*len(rois), iou_thr=0.6)
    return [rois[i] for i in keep]

# =========================
# Pistas visuales (stub)
# =========================
def visual_cues_score(roi_rgb: np.ndarray, roi_box: Tuple[int,int,int,int], full_hw: Tuple[int,int]) -> float:
   return 0.0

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
        self._frame_idx = 0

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
        """Une detector + OCR-clustered y aplica NMS. Sin presupuestos; solo cap=50."""
        H,W = rgb.shape[:2]
        rois: list[tuple[int,int,int,int]] = []

        # 1) Detector
        if det is not None and det.get('boxes') is not None:
            boxes = det['boxes'].detach().cpu().tolist()
            for (x1,y1,x2,y2) in boxes:
                xi1, yi1, xi2, yi2 = map(int, (x1,y1,x2,y2))
                if xi1>=xi2 or yi1>=yi2: continue
                xi1=max(0,min(xi1,W-1)); xi2=max(0,min(xi2,W-1))
                yi1=max(0,min(yi1,H-1)); yi2=max(0,min(yi2,H-1))
                rois.append((xi1,yi1,xi2,yi2))

        # 2) Propuestas por texto — CAMBIO: siempre, no “cada N frames”
        try:
            rois.extend(propose_rois_from_text(rgb))  # CAMBIO
        except Exception as e:
            if DEBUG_OCR_PRINTS:
                print(f"[text-proposals] fallo en propuestas OCR: {e}")

        if not rois:
            return []

        # 3) NMS
        keep_idx = nms(rois, [1.0]*len(rois), iou_thr=float(NMS_IOU))
        rois = [rois[i] for i in keep_idx]

        # 4) Límite de 50 ROIs por detección — CAMBIO
        try:
            k = int(MAX_ROIS_PER_FRAME)
        except Exception:
            k = 50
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
        """OCR por ROI — solo timeout 10s/ROI y truncado a 512 chars. Sin 'skip' por tamaño."""
        texts=[]
        for i, box in enumerate(rois):
            roi = self._crop(rgb, box)
            h,w = roi.shape[:2] if roi.size else (0,0)
            # CAMBIO: no saltar por min-dim

            dyn_psm = 7 if min(h,w) < (int(OCR_UPSCALE_MIN_DIM)+20) else int(TESSERACT_PSM)
            txt = run_ocr_pytesseract2(roi, dyn_psm)
            txt = (txt or "").strip()
            if len(txt) > int(MAX_TEXT_CHARS_PER_ROI):   # CAMBIO
                txt = txt[:int(MAX_TEXT_CHARS_PER_ROI)]

            if DEBUG_OCR_PRINTS:
                tlog = (txt[:int(LOG_MAX_CHARS)] + "…") if len(txt) > int(LOG_MAX_CHARS) else txt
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
        pil, rgb = self._grab_screen()

        # 1) ROIs
        det = self._detect(pil)
        rois = self._collect_rois(rgb, det)
        if DEBUG_OCR_PRINTS: print(f"[live] propuestas total={len(rois)}")

        if not rois:
            self.result_ready.emit({'result': (pil, [])})
            return

        # 2) OCR
        texts = self._ocr_rois(rgb, rois)

        # 3) Filtro opcional por texto (ALLOW_NO_TEXT=True → no restringe)
        keep_idx = [i for i, txt in enumerate(texts) if (txt.strip() or ALLOW_NO_TEXT)]
        if not keep_idx:
            keep_idx = list(range(len(rois)))

        rois  = [rois[i]  for i in keep_idx]
        texts = [texts[i] for i in keep_idx]

        # 4) Clasificación multimodal
        crops = [self._crop(rgb, b) for b in rois]
        crops = [self._to_tensor_224_from_rgb(c) for c in crops]
        cls_ids, mm_scores = self._classify(crops, texts)

        # 5) Fusión + NMS
        H,W = rgb.shape[:2]
        fused=[]
        s = max(1e-6, MM_SCORE_WEIGHT + VISUAL_CUES_WEIGHT)
        mw = MM_SCORE_WEIGHT / s
        vw = VISUAL_CUES_WEIGHT / s
        for box, cid, ms, t in zip(rois, cls_ids, mm_scores, texts):
            cues = visual_cues_score(rgb, box, (H,W))
            fused_score = float(np.clip(mw * float(ms) + vw * cues, 0.0, 1.0))
            # CAMBIO: no filtrar por score (CONFIDENCE_THRESHOLD=0.0)
            label = LABELS.get(int(cid), str(cid))
            fused.append((box, label, fused_score, t))

        if not fused:
            self.result_ready.emit({'result': (pil, [])})
            return

        pre_boxes  = [p[0] for p in fused]
        pre_scores = [p[2] for p in fused]
        if bool(USE_SOFT_NMS):
            keep = soft_nms_gaussian(pre_boxes, pre_scores, iou_thr=float(NMS_IOU), sigma=float(SOFT_NMS_SIGMA))
        else:
            keep = nms(pre_boxes, pre_scores, iou_thr=float(NMS_IOU))
        final = [fused[i] for i in keep]

        self.result_ready.emit({'result': (pil, final)})

    def run(self):
        try: torch.set_grad_enabled(False)
        except: pass
        # Configurar tesseract
        try:
            configure_tesseract(True)
        except Exception as e:
            self.error.emit(f"Error config Tesseract: {e}"); return

        if DEBUG_OCR_PRINTS:
            try:
                cmd = getattr(pytesseract.pytesseract, "tesseract_cmd", None)
                print(f"[tesseract/live] cmd={cmd} langs={TESSERACT_LANGS}")
            except Exception:
                pass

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
