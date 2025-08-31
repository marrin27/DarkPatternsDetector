# inference/audit_worker.py — Auditoría con cola FIFO (OPTIMIZADO)
from __future__ import annotations

import os
import warnings
import queue
import threading
from concurrent.futures import ThreadPoolExecutor, as_completed
from typing import List, Tuple, Dict, Optional

import numpy as np
import pytesseract
import torch
from PIL import Image
from PyQt6.QtCore import QObject, pyqtSignal, pyqtSlot

# ──────────────────────────────────────────────────────────────
# Entorno + filtros de warnings (menos ruido en consola)
# ──────────────────────────────────────────────────────────────
os.environ.setdefault("TRANSFORMERS_NO_TF", "1")
os.environ.setdefault("TRANSFORMERS_NO_FLAX", "1")
os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")
warnings.filterwarnings(
    "ignore", category=UserWarning,
    message=r".*contains `beta`.*renamed internally to `bias`.*",
)
warnings.filterwarnings(
    "ignore", category=UserWarning,
    message=r".*contains `gamma`.*renamed internally to `weight`.*",
)

# Modelo multimodal
from train.model import MultimodalFasterRCNN_EfficientB0


def _pil_to_chw_float(im: Image.Image, size: int = 224) -> torch.Tensor:
    """
    Convierte PIL (RGB) → tensor (3,size,size) float32 en [0,1].
    Optimizaciones:
      - Evita copias innecesarias (np.asarray directo)
      - .contiguous() para layout estable al apilar en batch
    """
    if im.mode != "RGB":
        im = im.convert("RGB")
    im = im.resize((size, size), Image.BILINEAR)
    arr = np.asarray(im, dtype=np.uint8)
    t = torch.from_numpy(arr).permute(2, 0, 1).contiguous().float() / 255.0
    return t


class AuditQueueWorker(QObject):
    """
    Trabajador persistente con COLA FIFO para procesar capturas de Auditoría:
      - Carga el modelo 1 vez (detector + clasificador multimodal).
      - Por cada imagen encolada: detecta → OCR → clasifica → emite resultado.
      - Mantiene el orden FIFO (seq_id creciente).
      - Señaliza cuando la cola queda vacía.

    Señales:
      - processed(seq_id: int, result_tuple): (PIL.Image, detecciones_formateadas)
      - queue_empty(): no quedan tareas pendientes
      - error(str): error de ejecución
      - ready(): el trabajador terminó de inicializar (modelo cargado)
    """

    processed = pyqtSignal(int, object)
    queue_empty = pyqtSignal()
    error = pyqtSignal(str)
    ready = pyqtSignal()

    # Parámetros internos por defecto
    _DET_THRESHOLD = 0.50
    _CONFIDENCE_THRESHOLD = 0.50   # para la salida multimodal
    _OCR_BATCH = 8
    _OCR_MAX_NEW_TOKENS = 24
    _OCR_NUM_BEAMS = 2
    _TESS_TIMEOUT = 2.5            # segundos por ROI con Tesseract
    _DOWNSCALE_FOR_DETECT = 1.0    # =1.0 sin downscale; <1.0 acelera detector (reescala bboxes)

    def __init__(
        self,
        device: str,
        checkpoint_path: str,
        num_classes: int = 15,
        text_model_name: str = "bert-base-multilingual-cased",
        use_trocr: bool = False,
        trocr_dir: str = "",
        parent: Optional[QObject] = None,
    ):
        super().__init__(parent)
        self.device = torch.device(device if device else ("cuda" if torch.cuda.is_available() else "cpu"))
        self.checkpoint_path = checkpoint_path
        self.num_classes = int(num_classes)
        self.text_model_name = text_model_name
        self.use_trocr = bool(use_trocr)
        self.trocr_dir = trocr_dir

        # Estado
        self._stop = False
        self._started = False
        self._q: "queue.Queue[tuple[int, Image.Image]]" = queue.Queue()
        self._pending = 0
        self._pending_lock = threading.Lock()

        # OCR
        self._ocr_model = None
        self._tok = None

        # Modelo multimodal (se crea en init_worker)
        self._model: Optional[MultimodalFasterRCNN_EfficientB0] = None
        self._use_amp = torch.cuda.is_available() and str(self.device).startswith("cuda")

        # Hilo interno de consumo
        self._consumer_thr: Optional[threading.Thread] = None

        # ThreadPool para Tesseract (CPU) — acelera OCR en fallback.
        # Nota: TrOCR ya va por lotes en GPU, así que no lo paralelizamos.
        self._tess_pool: Optional[ThreadPoolExecutor] = None
        self._tess_workers = max(1, (os.cpu_count() or 2) - 1)

        # Config Tesseract preparada una sola vez (evita construir strings cada ROI)
        self._tess_cfg = '--oem 3 --psm 6'

    # ───────────────────────────────────────────────
    # API pública: start / enqueue / pending / stop
    # ───────────────────────────────────────────────
    @pyqtSlot()
    def start_worker(self):
        """Inicializa el modelo y arranca el hilo consumidor (solo 1 vez)."""
        if self._started:
            return
        try:
            self._init_trocr()
            self._init_model()
            if not self.use_trocr:
                # Paralelización de Tesseract en CPU si no hay TrOCR
                self._tess_pool = ThreadPoolExecutor(max_workers=self._tess_workers, thread_name_prefix="tesseract")
        except Exception as e:
            self.error.emit(f"Error inicializando auditoría: {e}")
            return

        self._stop = False
        self._consumer_thr = threading.Thread(target=self._consume_loop, name="AuditConsumer", daemon=True)
        self._consumer_thr.start()
        self._started = True
        self.ready.emit()

    @pyqtSlot(object, int)
    def enqueue(self, pil_img: Image.Image, seq_id: int):
        """Añade una captura a la cola con su id de secuencia."""
        if self._stop:
            return
        with self._pending_lock:
            self._pending += 1
        self._q.put((seq_id, pil_img))

    @pyqtSlot()
    def request_stop(self):
        self._stop = True
        # Vaciar cola para terminar rápido
        try:
            while not self._q.empty():
                self._q.get_nowait()
        except Exception:
            pass
        # Cerrar pool de Tesseract
        try:
            if self._tess_pool:
                self._tess_pool.shutdown(wait=False, cancel_futures=True)
        except Exception:
            pass

    def pending(self) -> int:
        with self._pending_lock:
            return self._pending

    # ───────────────────────────────────────────────
    # Inicialización (modelo y OCR)
    # ───────────────────────────────────────────────
    def _init_model(self):
        import torch
        self._model = MultimodalFasterRCNN_EfficientB0(
            num_classes=self.num_classes,
            text_model_name=self.text_model_name,
            init_detector=True
        ).to(self.device)

        # Cargar checkpoint con tolerancia de shapes
        ckpt = torch.load(self.checkpoint_path, map_location=self.device)
        if isinstance(ckpt, dict):
            sd = None
            for k in ("model_state_dict", "state_dict", "model", "weights"):
                if k in ckpt and isinstance(ckpt[k], dict):
                    sd = ckpt[k]
                    break
            if sd is None:
                sd = {k: v for k, v in ckpt.items() if hasattr(v, "size")}
        else:
            sd = {}

        def _strip(k: str) -> str:
            for p in ("module.", "model.", "net.", "network."):
                if k.startswith(p):
                    return k[len(p):]
            return k

        sd_raw = {_strip(k): v for k, v in sd.items()}
        remap = [
            ("visual_encoder.", "vision_encoder."), ("image_encoder.", "vision_encoder."),
            ("backbone.", "vision_encoder."), ("language_encoder.", "text_encoder."), ("bert.", "text_encoder.")
        ]
        new_sd: Dict[str, torch.Tensor] = {}
        for k, v in sd_raw.items():
            nk = k
            for a, b in remap:
                if nk.startswith(a):
                    nk = nk.replace(a, b, 1)
            for anchor in ("vision_encoder.", "text_encoder.", "mm_head.", "detector.", "rpn.", "roi_heads."):
                if anchor in nk and not nk.startswith(anchor):
                    nk = nk[nk.index(anchor):]
                    break
            new_sd[nk] = v

        model_sd = self._model.state_dict()
        filtered_sd = {k: v for k, v in new_sd.items()
                       if (k in model_sd and hasattr(v, "shape") and v.shape == model_sd[k].shape)}
        self._model.load_state_dict(filtered_sd, strict=False)
        self._model.eval()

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
            print(f"[audit] TrOCR desactivado: {e}")
            self._ocr_model, self._tok = None, None
            self.use_trocr = False

    # ───────────────────────────────────────────────
    # Consumidor: procesa la cola FIFO
    # ───────────────────────────────────────────────
    def _consume_loop(self):
        torch.set_grad_enabled(False)
        while not self._stop:
            try:
                seq_id, pil_img = self._q.get(timeout=0.1)
            except queue.Empty:
                continue

            try:
                result_tuple = self._process_one(pil_img)
                self.processed.emit(seq_id, result_tuple)
            except Exception as e:
                self.error.emit(str(e))
            finally:
                with self._pending_lock:
                    self._pending -= 1
                    left = self._pending

                # Señal de cola vacía justo al pasar a 0
                if left == 0:
                    self.queue_empty.emit()

    # ───────────────────────────────────────────────
    # Procesado de UNA imagen: detecta → OCR → clasifica
    # ───────────────────────────────────────────────
    def _process_one(self, pil_img: Image.Image):
        assert self._model is not None, "Modelo no inicializado"

        # (opcional) downscale para acelerar detector
        det_img = pil_img
        sx = sy = 1.0
        if 0.0 < self._DOWNSCALE_FOR_DETECT < 1.0:
            w, h = pil_img.size
            nw, nh = int(w * self._DOWNSCALE_FOR_DETECT), int(h * self._DOWNSCALE_FOR_DETECT)
            det_img = pil_img.resize((nw, nh), Image.BILINEAR)
            sx, sy = w / nw, h / nh

        # 1) Detección con el forward() del modelo
        arr = np.asarray(det_img, dtype=np.uint8)
        t = torch.from_numpy(arr).float()                 # (H,W,3)
        t = t.permute(2, 0, 1).unsqueeze(0) / 255.0       # (1,3,H,W)
        # → Enviar a GPU (si hay) con pinned+non_blocking para menor latencia
        if self.device.type == "cuda":
            t = t.pin_memory().to(self.device, non_blocking=True)
        else:
            t = t.to(self.device)
        with torch.inference_mode(), torch.autocast("cuda", enabled=self._use_amp):
            preds = self._model(t)  # list[dict] con 'boxes' y 'scores'

        boxes = []
        dets = preds[0] if isinstance(preds, (list, tuple)) else preds
        bb = dets.get("boxes"); sc = dets.get("scores")
        if bb is not None and sc is not None:
            for b, s in zip(bb, sc):
                s = float(s)
                if s >= self._DET_THRESHOLD:
                    x1, y1, x2, y2 = [int(round(v)) for v in b.tolist()]
                    boxes.append([x1, y1, x2, y2, s])

        # Reescalar si hubo downscale
        if sx != 1.0 or sy != 1.0:
            for b in boxes:
                b[0] = int(round(b[0] * sx)); b[2] = int(round(b[2] * sx))
                b[1] = int(round(b[1] * sy)); b[3] = int(round(b[3] * sy))

        # 2) OCR
        texts = self._ocr_rois(pil_img, boxes)

        # 3) Clasificación multimodal
        if boxes:
            crops = [pil_img.crop((x1, y1, x2, y2)) for (x1, y1, x2, y2, _) in boxes]
            X = torch.stack([_pil_to_chw_float(c, 224) for c in crops], dim=0)
            if self.device.type == "cuda":
                X = X.pin_memory().to(self.device, non_blocking=True)
            else:
                X = X.to(self.device)
            with torch.inference_mode(), torch.autocast("cuda", enabled=self._use_amp):
                logits = self._model.mm_infer(X, texts, device=self.device)
                probs = torch.softmax(logits, dim=-1)
                cls_ids = probs.argmax(dim=-1).tolist()
                mm_scores = probs.max(dim=-1).values.tolist()
        else:
            cls_ids, mm_scores = [], []

        # Empaquetado final [(bbox,label,score,text), ...]
        results = []
        for (x1, y1, x2, y2, det_sc), cid, ms, tx in zip(boxes, cls_ids, mm_scores, texts):
            if float(ms) >= self._CONFIDENCE_THRESHOLD:
                results.append(((x1, y1, x2, y2), int(cid), float(ms), tx or ""))

        return (pil_img.copy(), results)

    # ───────────────────────────────────────────────
    # OCR: TrOCR por lotes (GPU) o Tesseract en ThreadPool (CPU)
    # ───────────────────────────────────────────────
    def _ocr_rois(self, pil_img: Image.Image, boxes: List[List[int]]) -> List[str]:
        if not boxes:
            return []
        rois = [pil_img.crop((x1, y1, x2, y2)) for (x1, y1, x2, y2, _) in boxes]

        # TrOCR local si está disponible (se mantiene por lotes, ya optimizado en GPU)
        if self._ocr_model is not None and self._tok is not None:
            texts: List[str] = []
            for i in range(0, len(rois), self._OCR_BATCH):
                batch = rois[i:i + self._OCR_BATCH]
                X = torch.stack([_pil_to_chw_float(im, 224) for im in batch], dim=0)
                if self.device.type == "cuda":
                    X = X.pin_memory().to(self.device, non_blocking=True)
                else:
                    X = X.to(self.device)
                with torch.inference_mode(), torch.autocast("cuda", enabled=self._use_amp):
                    gen = self._ocr_model.generate(
                        pixel_values=X,
                        num_beams=self._OCR_NUM_BEAMS,
                        max_new_tokens=self._OCR_MAX_NEW_TOKENS,
                        early_stopping=True,
                    )
                texts.extend(self._tok.batch_decode(gen, skip_special_tokens=True))
            return [t.strip() for t in texts]

        # Fallback: Tesseract (paralelizado en CPU)
        if not rois:
            return []
        texts = [""] * len(rois)

        def _tess_proc(idx_roi: int, roi: Image.Image) -> Tuple[int, str]:
            # Convertimos a escala de grises (suele ayudar a Tesseract)
            try:
                gray = roi.convert("L")
                txt = pytesseract.image_to_string(gray, lang="eng", timeout=self._TESS_TIMEOUT, config=self._tess_cfg)
                return idx_roi, (txt.strip() if txt else "")
            except Exception:
                return idx_roi, ""

        futures = []
        if self._tess_pool is None:
            # Sin pool (debería casi no ocurrir): proceso en serie
            for i, roi in enumerate(rois):
                texts[i] = _tess_proc(i, roi)[1]
            return texts

        for i, roi in enumerate(rois):
            futures.append(self._tess_pool.submit(_tess_proc, i, roi))
        for fut in as_completed(futures):
            i, txt = fut.result()
            texts[i] = txt
        return texts
