# datasets.py
# -*- coding: utf-8 -*-
from __future__ import annotations
import json, random, math, re, unicodedata
from pathlib import Path
from typing import Tuple, List, Dict, Any

from PIL import Image, ImageOps
import torch
from torch.utils.data import Dataset
from torchvision import transforms as T


def _safe_autocontrast(img: Image.Image) -> Image.Image:
    """
    AutoContrast seguro:
    - Si torchvision.functional.autocontrast existe, úsalo (suele ser más rápido).
    - Si falla, cae a PIL.ImageOps.autocontrast (siempre disponible).
    """
    try:
        from torchvision.transforms.functional import autocontrast as tv_autocontrast
        return tv_autocontrast(img)
    except Exception:
        return ImageOps.autocontrast(img)


def _expand_bbox(x, y, w, h, img_w, img_h, ctx: float):
    """
    Expande [x,y,w,h] con un contexto proporcional 'ctx' (0..1).
    Crece en ambas direcciones un % de w y h y recorta a límites de imagen.
    """
    cx = x + w / 2.0
    cy = y + h / 2.0
    nw = w * (1.0 + 2.0 * ctx)
    nh = h * (1.0 + 2.0 * ctx)
    nx = cx - nw / 2.0
    ny = cy - nh / 2.0
    nx = max(0.0, nx); ny = max(0.0, ny)
    nx2 = min(img_w, nx + nw); ny2 = min(img_h, ny + nh)
    nw = max(1.0, nx2 - nx); nh = max(1.0, ny2 - ny)
    return int(round(nx)), int(round(ny)), int(round(nw)), int(round(nh))


class DarkPatternRegionDataset(Dataset):
    """
    Dataset COCO-like por REGIÓN (anotación = bbox + ocr_text + category_id).
    - Recorta cada bbox con 'context' (0..1).
    - Aplica augment/normalización a la imagen recortada.
    - Devuelve (crop_tensor, label, texto_normalizado).

    Mejoras clave para mBERT:
    - NO se hace .lower() si usamos encoders *cased*.
    - Normaliza Unicode a NFC (acentos, símbolos) y colapsa espacios.
    """
    def __init__(
        self,
        json_path: str,
        image_root: str,
        image_size: int = 512,
        context: float = 0.12,
        text_dropout_p: float = 0.10,
        augment: bool = True,
        aug_strength: float = 0.50,
        post_erase_p: float = 0.10,
        max_text_len: int = 128,
        seed: int = 42,
        # NUEVO: control de texto para mBERT
        text_case: str = "auto",          # "auto" | "preserve" | "lower"
        unicode_norm: bool = True
    ):
        super().__init__()
        self.json_path = json_path
        self.image_root = Path(image_root)
        self.size = int(image_size)
        self.context = max(0.0, min(1.0, float(context)))
        self.text_dropout_p = max(0.0, min(1.0, float(text_dropout_p)))
        self.augment = bool(augment)
        self.aug_strength = float(aug_strength)
        self.post_erase_p = float(post_erase_p)
        self.max_text_len = int(max_text_len)
        self.text_case = text_case
        self.unicode_norm = unicode_norm
        random.seed(seed)

        data = json.load(open(self.json_path, "r", encoding="utf-8"))
        self.images = {img["id"]: img for img in data.get("images", [])}
        self.anns: List[Dict[str, Any]] = data.get("annotations", [])
        cats = data.get("categories", [])
        self.num_classes = max([c["id"] for c in cats]) + 1 if cats else len(set(a["category_id"] for a in self.anns))

        # --------- Transforms ----------
        # Pre-augment sobre PIL (contraste, flips, jitter suaves)
        s = self.aug_strength
        self.pre_aug = T.Compose([
            T.Lambda(_safe_autocontrast),
            T.RandomHorizontalFlip(p=0.2 if self.augment else 0.0),
            T.RandomApply([T.ColorJitter(brightness=0.2*s, contrast=0.2*s, saturation=0.15*s, hue=0.02*s)], p=0.6 if self.augment else 0.0),
            T.Resize((self.size, self.size), interpolation=T.InterpolationMode.BILINEAR),
        ])
        # Tensor + normalización
        self.to_tensor = T.ToTensor()
        self.normalize = T.Normalize(mean=[0.485, 0.456, 0.406],
                                     std =[0.229, 0.224, 0.225])
        # Post-augment sobre tensor (optionally RandomErasing)
        self.post_aug = T.RandomErasing(p=self.post_erase_p, scale=(0.02, 0.12), ratio=(0.2, 2.0), value=0.0, inplace=False)

    # ---------------- texto ----------------
    def _normalize_text_for_encoder(self, text: str) -> str:
        # Unicode NFC para acentos/símbolos consistentes
        if self.unicode_norm:
            text = unicodedata.normalize("NFC", text)
        # Colapsa espacios y recorta
        text = re.sub(r"\s+", " ", text).strip()
        # Política de mayúsculas:
        # - "lower": fuerce minúsculas (útil para encoders uncased)
        # - "preserve": respeta el casing (mBERT cased)
        # - "auto": heurística: si parece todo mayúsculas por OCR, bájalo a 'Title Case' para no gritar
        if self.text_case == "lower":
            text = text.lower()
        elif self.text_case == "auto":
            if len(text) >= 6 and sum(ch.isupper() for ch in text if ch.isalpha()) / max(1, sum(ch.isalpha() for ch in text)) > 0.8:
                # mucho ALL CAPS por banners -> suaviza
                text = text.title()
        # "preserve": no tocar
        return text

    def _maybe_text_dropout(self, text: str) -> str:
        if self.augment and random.random() < self.text_dropout_p:
            return ""  # simula fallo de OCR
        return self._normalize_text_for_encoder(text)

    def __len__(self):
        return len(self.anns)

    def __getitem__(self, i: int):
        ann = self.anns[i]
        img_info = self.images[int(ann["image_id"])]
        path = self.image_root / img_info["file_name"]
        img = Image.open(path).convert("RGB")
        W, H = img.size

        # Recorte con contexto
        x, y, w, h = ann["bbox"]  # COCO [x,y,w,h]
        nx, ny, nw, nh = _expand_bbox(float(x), float(y), float(w), float(h), W, H, self.context)
        crop = img.crop((nx, ny, nx+nw, ny+nh))

        # Augment + resize
        crop = self.pre_aug(crop)

        # Tensor + normalización + (opcional) RandomErasing
        crop_t = self.to_tensor(crop)
        crop_t = self.normalize(crop_t)
        if self.augment:
            crop_t = self.post_aug(crop_t)

        label = int(ann["category_id"])
        text: str = ann.get("ocr_text", "")
        text = self._maybe_text_dropout(text)

        return crop_t, torch.tensor(label, dtype=torch.long), text
