# model.py
# -*- coding: utf-8 -*-
from __future__ import annotations
import torch
import torch.nn as nn
import torch.nn.functional as F
import torchvision
from torchvision.models import efficientnet_b0, EfficientNet_B0_Weights
from transformers import AutoModel, AutoTokenizer  # Soporta BERT/mBERT/XLM-R


device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

class MultimodalFasterRCNN_EfficientB0(nn.Module):
    """
    Clasificador multimodal por REGIÓN (ROI): imagen recortada + texto OCR.
    - Visión: EfficientNet-B0 (últimos bloques finos).
    - Texto: AutoModel/AutoTokenizer (BERT multilingual cased).
    - Fusión: concat visual(1280) + textual(H) -> MLP -> logits [B, C].
    """
    def __init__(
        self,
        num_classes: int,
        text_model_name: str = "bert-base-multilingual-cased",
        init_detector: bool = False,
        text_dropout_p: float = 0.10,
        text_max_len: int = 128
    ):
        super().__init__()
        # (Opcional) detector para auditoría full-image (no se usa en training ROI)
        self.detector = None
        if init_detector:
            self.detector = torchvision.models.detection.fasterrcnn_resnet50_fpn(
                weights=torchvision.models.detection.FasterRCNN_ResNet50_FPN_Weights.DEFAULT
            )
            self.detector.eval()

        # ===== Rama visual: EfficientNet-B0 =====
        backbone = efficientnet_b0(weights=EfficientNet_B0_Weights.IMAGENET1K_V1)
        self.vision_encoder = backbone.features  # [B, 1280, h', w']
        self.visual_out_dim = 1280
        # Congela todos los parámetros...
        for p in self.vision_encoder.parameters():
            p.requires_grad = False
        # ...y libera los últimos 5 bloques (bloques finales de B0)
        for idx in [-5, -4, -3, -2, -1]:
            if idx < -len(self.vision_encoder):
                continue
            for p in self.vision_encoder[idx].parameters():
                p.requires_grad = True

        # ===== Rama textual: AutoModel (BERT/mBERT/XLM-R) =====
        self.text_model_name = text_model_name
        self.text_encoder = AutoModel.from_pretrained(text_model_name)
        self.tokenizer = AutoTokenizer.from_pretrained(text_model_name, use_safetensors=False)
        self.text_out_dim = self.text_encoder.config.hidden_size  # normalmente 768
        self.max_len = int(text_max_len)

        # Fine-tuning parcial: descongela pooler + últimas 6 capas del encoder
        for p in self.text_encoder.parameters():
            p.requires_grad = False
        num_layers = getattr(self.text_encoder.config, "num_hidden_layers", 12)
        unfreeze_from = max(0, num_layers - 6)
        # Descongela pesos de pooler si existe
        for name, p in self.text_encoder.named_parameters():
            if "pooler" in name:
                p.requires_grad = True
        # Descongela últimas capas del encoder
        try:
            layers = self.text_encoder.encoder.layer
            for i in range(unfreeze_from, len(layers)):
                for p in layers[i].parameters():
                    p.requires_grad = True
        except Exception:
            # Fallback genérico si la estructura de layers es diferente
            for name, p in self.text_encoder.named_parameters():
                if any(f"encoder.layer.{i}." in name for i in range(unfreeze_from, num_layers)):
                    p.requires_grad = True

        # Dropouts para regularización
        self.text_dropout = nn.Dropout(p=text_dropout_p)
        self.visual_dropout = nn.Dropout(p=0.10)

        # ===== Cabeza multimodal (MLP de fusión) =====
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

    @torch.no_grad()
    def forward(self, images):
        # Forward solo usado si init_detector=True (detección en imagen completa)
        if self.detector is None:
            raise RuntimeError("Detector no inicializado. Use --init_detector si lo necesita.")
        return self.detector(images)

    def _encode_crops(self, crops_tensor: torch.Tensor) -> torch.Tensor:
        # Extrae características visuales y las promedia espacialmente
        feats = self.vision_encoder(crops_tensor)                 # [B, 1280, h', w']
        pooled = F.adaptive_avg_pool2d(feats, (1, 1)).flatten(1)  # [B, 1280]
        return self.visual_dropout(pooled)

    def _encode_texts(self, texts: list, device: torch.device) -> torch.Tensor:
        # Tokeniza textos en batch y obtiene embedding del token [CLS] (posición 0)
        enc = self.tokenizer(texts, padding=True, truncation=True,
                             max_length=self.max_len, return_tensors="pt").to(device)
        # Usamos la hidden state del primer token (CLS) de la última capa
        text_feats = self.text_encoder(**enc).last_hidden_state[:, 0, :]  # [B, H]
        return self.text_dropout(text_feats)

    def mm_infer(self, crops, texts: list, device: torch.device) -> torch.Tensor:
        """
        Realiza inferencia multimodal: recibe batch de crops de imagen y lista de textos,
        devuelve logits [B, num_classes].
        """
        if isinstance(crops, list):
            crops = torch.stack(crops, dim=0)
        crops = crops.to(device)
        visual = self._encode_crops(crops)
        textual = self._encode_texts(texts, device)
        fused = torch.cat([visual, textual], dim=1)
        logits = self.mm_head(fused)
        return logits
