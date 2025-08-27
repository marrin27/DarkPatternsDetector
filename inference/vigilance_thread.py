# inference/vigilance_thread.py — HILO LIVE OPTIMIZADO (sin descartar OCR en recortes pequeños)
from __future__ import annotations
import os, json, time, threading
from typing import List, Tuple, Dict, Any

os.environ.setdefault("TRANSFORMERS_NO_TF", "1")
os.environ.setdefault("TRANSFORMERS_NO_FLAX", "1")
os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")

import mss, cv2, numpy as np, pytesseract, torch
from PIL import Image
from PyQt6.QtCore import QThread, pyqtSignal, pyqtSlot

from config.constants import (
    DEVICE, CONFIDENCE_THRESHOLD, DOWNSCALE_FOR_DETECT, LABELS,
    OCR_BATCH_SIZE, OCR_MAX_NEW_TOKENS, OCR_NUM_BEAMS,
    TESSERACT_TIMEOUT_PER_ROI, TROCR_DIR, USE_TROCR_DEFAULT
)

# --------- TrOCR helpers ----------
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
    H = int(params["size"]["height"]); W = int(params["size"]["width"])
    do_resize, do_rescale, do_normalize = params.get("do_resize", True), params.get("do_rescale", True), params.get("do_normalize", True)
    rescale_k = float(params.get("rescale_factor", 1.0/255.0))
    mean = np.array(params.get("image_mean", [0.5,0.5,0.5]), dtype=np.float32)
    std  = np.array(params.get("image_std",  [0.5,0.5,0.5]), dtype=np.float32)

    arrs = []
    for im in pils:
        if im.mode != "RGB":
            im = im.convert("RGB")
        if do_resize:
            im = im.resize((W, H), Image.BILINEAR)
        arr = np.asarray(im).astype(np.float32)
        if do_rescale: arr *= rescale_k
        if do_normalize: arr = (arr - mean) / std
        arr = np.transpose(arr, (2,0,1))
        arrs.append(arr)
    return torch.from_numpy(np.stack(arrs, axis=0))

def _to_tensor_224_from_rgb(rgb: np.ndarray) -> torch.Tensor:
    res = cv2.resize(rgb, (224, 224), interpolation=cv2.INTER_LINEAR)
    return torch.from_numpy(res).permute(2, 0, 1).float() / 255.0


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
        self._sct = mss.mss()
        self.use_trocr: bool = USE_TROCR_DEFAULT
        self._ocr_model = None; self._tok = None; self._pparams = None
        self._init_trocr()
        self._DET_SCORE_THRESH = 0.50
        self._use_amp = torch.cuda.is_available() and (str(DEVICE).startswith("cuda"))

    @pyqtSlot()   
    def pause(self): self._run_flag = False; self._wake.clear()
    
    @pyqtSlot()   
    def resume(self): self._run_flag = True; self._wake.set()
    
    @pyqtSlot(int)
    def update_interval(self, ms: int): self._interval_ms = max(50, min(2000, int(ms)))
    
    @pyqtSlot()   
    def request_stop(self): self._stop=True; self._run_flag=False; self._wake.set()

    def _init_trocr(self):
        if not self.use_trocr: return
        try:
            from transformers import VisionEncoderDecoderModel, AutoTokenizer
            self._ocr_model = VisionEncoderDecoderModel.from_pretrained(TROCR_DIR, local_files_only=True).to(DEVICE)
            self._ocr_model.eval()
            self._tok = AutoTokenizer.from_pretrained(TROCR_DIR, use_fast=True, local_files_only=True)
            self._pparams = _load_preproc_cfg(TROCR_DIR)
            if self._ocr_model.config.decoder_start_token_id is None:
                self._ocr_model.config.decoder_start_token_id = getattr(self._tok, "bos_token_id", None)
            if self._ocr_model.config.pad_token_id is None:
                self._ocr_model.config.pad_token_id = getattr(self._tok, "pad_token_id", None)
        except Exception as e:
            print(f"[live] ⚠️ TrOCR no cargado: {e}. Fallback a Tesseract.")
            self.use_trocr = False

    def run(self):
        try: torch.set_grad_enabled(False)
        except Exception: pass
        try:
            while not self._stop:
                if not self._run_flag:
                    self._wake.wait(timeout=0.1); continue
                start = time.perf_counter()
                try: self._run_once()
                except Exception as e: self.error.emit(str(e))
                elapsed = (time.perf_counter()-start)*1000.0
                sleep_ms = max(0.0, self._interval_ms - elapsed)
                if sleep_ms>0: time.sleep(sleep_ms/1000.0)
        finally:
            try: self._sct.close()
            except Exception: pass

    def _run_once(self):
        t0=time.perf_counter()
        pil_img, frame_rgb = self._grab_screen_fast()
        detections = self._run_detector(pil_img)
        boxes,crops = self._extract_valid_crops_fast(frame_rgb, detections)
        texts = self._ocr_rois([frame_rgb[y1:y2,x1:x2][:,:,::-1] for (x1,y1,x2,y2) in boxes])
        pred_labels,scores = self._classify_regions(crops,texts) if crops else ([],[])
        results=self._build_results(boxes,pred_labels,scores,texts)
        payload={'result':["no_regions"] if not results else (pil_img,results),
                 'elapsed':(time.perf_counter()-t0)*1000.0}
        self.result_ready.emit(payload)

    def _grab_screen_fast(self)->Tuple[Image.Image,np.ndarray]:
        raw=self._sct.grab(self._sct.monitors[1]); bgra=np.asarray(raw,dtype=np.uint8)
        rgb=bgra[...,:3][:,:,::-1]; return Image.fromarray(rgb,"RGB"),rgb

    @torch.inference_mode()
    def _run_detector(self,pil_img:Image.Image):
        x=torch.from_numpy(np.asarray(pil_img)).permute(2,0,1).float()/255.0
        x=x.to(DEVICE,non_blocking=True)
        with torch.autocast("cuda",enabled=self._use_amp):
            out=self._model.detector([x])[0]
        return out

    def _extract_valid_crops_fast(self,frame_rgb:np.ndarray,detections):
        boxes_out,crops=[],[]
        if detections is None or detections.get('boxes') is None: return boxes_out,crops
        boxes=detections['boxes'].detach().cpu().tolist()
        scores=detections.get('scores').detach().cpu().tolist() if detections.get('scores') is not None else [1.0]*len(boxes)
        H,W=frame_rgb.shape[:2]
        for (x1,y1,x2,y2),s in zip(boxes,scores):
            if s<self._DET_SCORE_THRESH: continue
            x1,y1,x2,y2=map(int,[x1,y1,x2,y2])
            if x1>=x2 or y1>=y2: continue
            x1=max(0,min(x1,W-1));x2=max(0,min(x2,W-1))
            y1=max(0,min(y1,H-1));y2=max(0,min(y2,H-1))
            crop_rgb=frame_rgb[y1:y2,x1:x2]
            crops.append(_to_tensor_224_from_rgb(crop_rgb)); boxes_out.append((x1,y1,x2,y2))
        return boxes_out,crops

    def _ocr_rois(self,rois_bgr:List[np.ndarray])->List[str]:
        if not rois_bgr: return []
        if self.use_trocr and self._ocr_model and self._tok and self._pparams:
            texts=[""]*len(rois_bgr); batch_pils=[];idxs=[]
            for i,roi in enumerate(rois_bgr):
                pil=Image.fromarray(cv2.cvtColor(roi,cv2.COLOR_BGR2RGB))
                batch_pils.append(pil);idxs.append(i)
                if len(batch_pils)==OCR_BATCH_SIZE:
                    pv=_preprocess_pils(batch_pils,self._pparams).to(DEVICE,non_blocking=True)
                    with torch.autocast("cuda",enabled=self._use_amp):
                        gen=self._ocr_model.generate(pixel_values=pv,max_new_tokens=OCR_MAX_NEW_TOKENS,num_beams=OCR_NUM_BEAMS,early_stopping=True)
                    preds=self._tok.batch_decode(gen,skip_special_tokens=True)
                    for j,txt in zip(idxs,preds): texts[j]=txt.strip()
                    batch_pils.clear();idxs.clear()
            if batch_pils:
                pv=_preprocess_pils(batch_pils,self._pparams).to(DEVICE,non_blocking=True)
                with torch.autocast("cuda",enabled=self._use_amp):
                    gen=self._ocr_model.generate(pixel_values=pv,max_new_tokens=OCR_MAX_NEW_TOKENS,num_beams=OCR_NUM_BEAMS,early_stopping=True)
                preds=self._tok.batch_decode(gen,skip_special_tokens=True)
                for j,txt in zip(idxs,preds): texts[j]=txt.strip()
            return texts
        else:
            texts=[]
            for roi in rois_bgr:
                try:
                    gray=cv2.cvtColor(roi,cv2.COLOR_BGR2GRAY)
                    data=pytesseract.image_to_data(gray,output_type=pytesseract.Output.DICT,config='--oem 3 --psm 6',timeout=TESSERACT_TIMEOUT_PER_ROI)
                    txt=" ".join([t for t in data.get('text',[]) if t.strip()])
                except Exception: txt=""
                texts.append(txt)
            return texts

    def _classify_regions(self,crops:List[torch.Tensor],texts:List[str]):
        x=torch.stack(crops,dim=0).to(DEVICE,non_blocking=True)
        with torch.autocast("cuda",enabled=self._use_amp):
            outputs=self._model.mm_infer(x,texts,device=DEVICE)
            probs=torch.softmax(outputs,dim=1)
            scores,preds=torch.max(probs,dim=1)
        return preds,scores

    def _build_results(self,boxes,preds,scores,texts):
        out=[]
        for (x1,y1,x2,y2),lab,sc,txt in zip(boxes,preds,scores,texts):
            s=float(sc.item()); l=int(lab.item())
            if s>=CONFIDENCE_THRESHOLD and 0<=l<len(LABELS):
                out.append(((x1,y1,x2,y2),LABELS[l],s,txt))
        return out
