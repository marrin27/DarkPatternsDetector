# model.py
# -*- coding: utf-8 -*-
from __future__ import annotations
import os
import torch
import torch.nn as nn
import torch.nn.functional as F
from torchvision.models import efficientnet_b0, EfficientNet_B0_Weights
from torchvision.models.detection import FasterRCNN, FasterRCNN_ResNet50_FPN_Weights
from torchvision.models.detection._utils import overwrite_eps
from torchvision.models.detection.backbone_utils import resnet_fpn_backbone
from torchvision.models.detection.faster_rcnn import FastRCNNPredictor
from torchvision.ops.misc import FrozenBatchNorm2d
from transformers import AutoModel, AutoTokenizer  # Supports BERT/mBERT/XLM-R
from config.constants import DETECTOR_SCORE_THR


device = torch.device("cuda" if torch.cuda.is_available() else "cpu")


def build_region_detector(pretrained: bool = True):
    """Class-agnostic Faster R-CNN (ResNet50-FPN): background vs. candidate region.

    With pretrained=True it starts from COCO weights (for training). The class of
    each region is decided afterwards by the multimodal classifier.
    """
    # Same architecture with and without pretrained weights, so that detector.pth
    # loads exactly as it was trained (frozen batch norm, as in the COCO model).
    backbone = resnet_fpn_backbone(backbone_name="resnet50", weights=None,
                                   norm_layer=FrozenBatchNorm2d, trainable_layers=3)
    model = FasterRCNN(backbone, num_classes=91, min_size=640, max_size=1088)
    if pretrained:
        model.load_state_dict(FasterRCNN_ResNet50_FPN_Weights.COCO_V1.get_state_dict(
            progress=True, check_hash=True))
    overwrite_eps(model, 0.0)
    in_features = model.roi_heads.box_predictor.cls_score.in_features
    model.roi_heads.box_predictor = FastRCNNPredictor(in_features, 2)
    return model

class MultimodalFasterRCNN_EfficientB0(nn.Module):
    """Per-REGION (ROI) multimodal classifier: cropped image + OCR text.
    - Vision: EfficientNet-B0 (last blocks fine-tuned).
    - Text: AutoModel/AutoTokenizer (BERT multilingual cased).
    - Fusion: concat visual(1280) + textual(H) -> MLP -> logits [B, C].
    """
    def __init__(
        self,
        num_classes: int,
        text_model_name: str = "bert-base-multilingual-cased",
        text_dropout_p: float = 0.10,
        text_max_len: int = 128
    ):
        super().__init__()
        # Optional region detector (Faster R-CNN), attached with load_detector()
        self.detector = None

        # ===== Visual branch: EfficientNet-B0 =====
        backbone = efficientnet_b0(weights=EfficientNet_B0_Weights.IMAGENET1K_V1)
        self.vision_encoder = backbone.features  # [B, 1280, h', w']
        self.visual_out_dim = 1280
        # Freeze all parameters...
        for p in self.vision_encoder.parameters():
            p.requires_grad = False
        # ...and unfreeze the last 5 blocks (final B0 blocks)
        for idx in [-5, -4, -3, -2, -1]:
            if idx < -len(self.vision_encoder):
                continue
            for p in self.vision_encoder[idx].parameters():
                p.requires_grad = True

        # ===== Text branch: AutoModel (BERT/mBERT/XLM-R) =====
        self.text_model_name = text_model_name
        self.text_encoder = AutoModel.from_pretrained(text_model_name)
        self.tokenizer = AutoTokenizer.from_pretrained(text_model_name, use_safetensors=False)
        self.text_out_dim = self.text_encoder.config.hidden_size  # usually 768
        self.max_len = int(text_max_len)

        # Partial fine-tuning: unfreeze pooler + last 6 encoder layers
        for p in self.text_encoder.parameters():
            p.requires_grad = False
        num_layers = getattr(self.text_encoder.config, "num_hidden_layers", 12)
        unfreeze_from = max(0, num_layers - 6)
        # Unfreeze pooler weights if present
        for name, p in self.text_encoder.named_parameters():
            if "pooler" in name:
                p.requires_grad = True
        # Unfreeze the last encoder layers
        try:
            layers = self.text_encoder.encoder.layer
            for i in range(unfreeze_from, len(layers)):
                for p in layers[i].parameters():
                    p.requires_grad = True
        except Exception:
            # Generic fallback if the layer structure differs
            for name, p in self.text_encoder.named_parameters():
                if any(f"encoder.layer.{i}." in name for i in range(unfreeze_from, num_layers)):
                    p.requires_grad = True

        # Dropouts for regularisation
        self.text_dropout = nn.Dropout(p=text_dropout_p)
        self.visual_dropout = nn.Dropout(p=0.10)

        # ===== Multimodal head (fusion MLP) =====
        fusion_in = self.visual_out_dim + self.text_out_dim  # 1280 + 768
        self.mm_head = nn.Sequential(
            nn.Linear(fusion_in, 1024),
            nn.ReLU(inplace=True),
            nn.BatchNorm1d(1024),
            nn.Dropout(0.30),
            nn.Linear(1024, 512),
            nn.ReLU(inplace=True),
            nn.Dropout(0.20),
            nn.Linear(512, num_classes)
        )

    def load_detector(self, path: str) -> bool:
        """Attach a detector trained with training/train_detector.py, if the file exists."""
        if not path or not os.path.isfile(path):
            return False
        detector = build_region_detector(pretrained=False)
        detector.load_state_dict(torch.load(path, map_location="cpu"))
        self.detector = detector.to(next(self.mm_head.parameters()).device).eval()
        return True

    @property
    def region_detector(self):
        """detect() if a detector is loaded, otherwise None."""
        return self.detect if self.detector is not None else None

    @torch.inference_mode()
    def detect(self, rgb, score_thr: float = DETECTOR_SCORE_THR) -> list:
        """Candidate boxes (x1, y1, x2, y2) in an RGB uint8 array."""
        dev = next(self.detector.parameters()).device
        image = torch.from_numpy(rgb.copy()).permute(2, 0, 1).float().to(dev) / 255.0
        out = self.detector([image])[0]
        keep = out["scores"] >= score_thr
        return [tuple(int(round(v)) for v in box) for box in out["boxes"][keep].tolist()]

    def _encode_crops(self, crops_tensor: torch.Tensor) -> torch.Tensor:
        # Extract visual features and average them spatially
        feats = self.vision_encoder(crops_tensor)                 # [B, 1280, h', w']
        pooled = F.adaptive_avg_pool2d(feats, (1, 1)).flatten(1)  # [B, 1280]
        return self.visual_dropout(pooled)

    def _encode_texts(self, texts: list, device: torch.device) -> torch.Tensor:
        # Tokenise texts in batch and take the [CLS] token embedding (position 0)
        enc = self.tokenizer(texts, padding=True, truncation=True,
                             max_length=self.max_len, return_tensors="pt").to(device)
        # Use the hidden state of the first token (CLS) of the last layer
        text_feats = self.text_encoder(**enc).last_hidden_state[:, 0, :]  # [B, H]
        return self.text_dropout(text_feats)

    # model.py
    def mm_infer(self, crops, texts: list, device: torch.device) -> torch.Tensor:
        if isinstance(crops, list):
            crops = torch.stack(crops, dim=0)
        crops = crops.to(device)
        visual  = self._encode_crops(crops)
        textual = self._encode_texts(texts, device)
        # --- text weighting gain
        gain = 1.0  # default 1.0
        textual = textual * float(gain)
        fused = torch.cat([visual, textual], dim=1)
        return self.mm_head(fused)

