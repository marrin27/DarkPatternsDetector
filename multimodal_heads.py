import torch
import torch.nn as nn
from torchvision.models import efficientnet_b0, EfficientNet_B0_Weights
from transformers import DistilBertModel, DistilBertTokenizer
import torchvision
from torchvision.models.detection.roi_heads import RoIHeads
from torchvision.models.detection.rpn import AnchorGenerator
from torchvision.ops import MultiScaleRoIAlign
from transformers import BertModel, BertTokenizer
from torchvision.models import efficientnet_b0

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

class MultimodalHead(nn.Module):
    """
    Cabeza multimodal que combina características visuales y textuales.
    """
    def __init__(self, visual_dim, text_dim, num_classes):
        """
        Inicializa la cabeza multimodal con dimensiones de entrada y salida.
        """
        super().__init__()
        self.text_encoder = BertModel.from_pretrained("bert-base-multilingual-cased")
        for param in self.text_encoder.parameters():
            param.requires_grad = False
        self.tokenizer = BertTokenizer.from_pretrained("bert-base-multilingual-cased", use_safetensors=False)
        self.fc = nn.Linear(visual_dim + text_dim, num_classes)

    def forward(self, roi_feats, texts):
        """
        Combina características visuales y textuales para generar predicciones.
        """
        tokens = self.tokenizer(texts, padding=True, truncation=True, return_tensors="pt", max_length=128)
        input_ids = tokens.input_ids.to(roi_feats.device)
        attention_mask = tokens.attention_mask.to(roi_feats.device)
        text_feats = self.text_encoder(input_ids=input_ids, attention_mask=attention_mask).pooler_output

        if text_feats.size(0) != roi_feats.size(0):
            min_len = min(text_feats.size(0), roi_feats.size(0))
            roi_feats = roi_feats[:min_len]
            text_feats = text_feats[:min_len]

        combined = torch.cat([roi_feats, text_feats], dim=1)
        return self.fc(combined)

class EfficientNetBackbone(nn.Module):
    def __init__(self):
        super().__init__()
        base_model = efficientnet_b0(weights="DEFAULT")
        self.features = base_model.features
        self.out_channels = 1280  # final feature map dim from efficientnet_b0

    def forward(self, x):
        return {"0": self.features(x)}

class MultimodalFasterRCNN_EfficientB0(nn.Module):
    """
    Modelo multimodal que combina Faster R-CNN con EfficientNet y BERT.
    """
    def __init__(self, num_classes):
        """
        Inicializa el modelo con un detector Faster R-CNN, un codificador visual y un codificador de texto.
        """
        super().__init__()

        self.backbone = EfficientNetBackbone()
        self.detector = torchvision.models.detection.FasterRCNN(
            backbone=self.backbone,
            num_classes=num_classes,
            rpn_anchor_generator=AnchorGenerator(
                sizes=((32, 64, 128, 256, 512),),
                aspect_ratios=((0.5, 1.0, 2.0),)
            ),
            box_roi_pool=MultiScaleRoIAlign(
                featmap_names=["0"], output_size=7, sampling_ratio=2
            )
        )

        self.mm_head = MultimodalHead(visual_dim=1024, text_dim=768, num_classes=num_classes)

    def forward(self, images, targets=None, ocr_texts_per_image=None):
        """
        Realiza el paso hacia adelante para entrenamiento o inferencia.
        """
        if self.training and targets is not None:
            loss_dict = self.detector(images, targets)

        images_list, _ = self.detector.transform(images)
        features = self.detector.backbone(images_list.tensors)

        logits_all = []
        for i, img in enumerate(images):
            boxes = targets[i]["boxes"]
            image_shape = img.shape[-2:]
            pooled = self.detector.roi_heads.box_roi_pool(features, [boxes], [image_shape])
            roi_feats = self.detector.roi_heads.box_head(pooled)
            texts = ocr_texts_per_image[i]
            logits = self.mm_head(roi_feats, texts)
            logits_all.append(logits)

        mm_logits = torch.cat(logits_all, dim=0)

        if self.training and targets is not None:
            return loss_dict, mm_logits
        else:
            proposals, _ = self.detector.rpn(images_list, features, targets)
            return proposals, mm_logits

class MultimodalFasterRCNN_EfficientB0(nn.Module):
    """
    Modelo multimodal que combina Faster R-CNN con EfficientNet y BERT.
    """
    def __init__(self, num_classes):
        """
        Inicializa el modelo con un detector Faster R-CNN, un codificador visual y un codificador de texto.
        """
        super().__init__()
        # RPN de Faster R-CNN
        self.detector = torchvision.models.detection.fasterrcnn_resnet50_fpn(
            weights=torchvision.models.detection.FasterRCNN_ResNet50_FPN_Weights.DEFAULT
        )
        self.detector.eval()

        # CNN para extraer características visuales por región
        self.vision_encoder = efficientnet_b0(weights=EfficientNet_B0_Weights.DEFAULT).features
        self.pool = torchvision.ops.RoIPool(output_size=(7, 7), spatial_scale=1 / 16)

        # BERT para codificar texto OCR
        self.text_encoder = DistilBertModel.from_pretrained("distilbert-base-uncased")
        self.tokenizer = DistilBertTokenizer.from_pretrained("distilbert-base-uncased")

        # Cabeza multimodal: combina visión + texto
        self.mm_head = nn.Sequential(
            nn.Linear(1280 + 768, 512),
            nn.ReLU(),
            nn.Linear(512, num_classes)
        )

    def forward(self, images, targets=None):
        """
        Realiza el paso hacia adelante para entrenamiento o inferencia.
        """
        if self.training:
            # ENTRENAMIENTO
            _ = self.detector(images, targets)

            images_tensor = torch.stack(images)
            features = self.vision_encoder(images_tensor)
            batch_outputs = []

            for i in range(len(targets)):
                boxes = targets[i]["boxes"]
                if boxes.dim() == 3:
                    boxes = boxes.squeeze(0)
                boxes = boxes.to(device)

                texts = [str(t) for t in targets[i]["texts"]]
                labels = targets[i]["labels"].to(device)

                pooled_feats = self.pool(features[i].unsqueeze(0), [boxes])
                pooled_feats = torch.nn.functional.adaptive_avg_pool2d(pooled_feats, (1, 1)).squeeze(-1).squeeze(-1)

                encoding = self.tokenizer(texts, return_tensors="pt", padding=True, truncation=True)
                encoding = {k: v.to(device) for k, v in encoding.items()}
                text_feats = self.text_encoder(**encoding).last_hidden_state[:, 0, :]

                concat_feats = torch.cat([pooled_feats.to(device), text_feats], dim=1)
                logits = self.mm_head(concat_feats)
                batch_outputs.append((logits, labels))

            return batch_outputs

        else:
            # INFERENCIA (solo detección sin texto)
            detections = self.detector(images)
            return detections

    def mm_infer(self, crops, texts):
        """
        Inferencia multimodal sobre regiones individuales.
        """
        self.eval()
        crops_tensor = torch.stack(crops).to(device)
        feats = self.vision_encoder(crops_tensor)
        pooled = torch.nn.functional.adaptive_avg_pool2d(feats, (1, 1)).squeeze(-1).squeeze(-1)

        encoding = self.tokenizer(texts, return_tensors="pt", padding=True, truncation=True)
        encoding = {k: v.to(device) for k, v in encoding.items()}
        text_feats = self.text_encoder(**encoding).last_hidden_state[:, 0, :]

        concat = torch.cat([pooled, text_feats], dim=1)
        logits = self.mm_head(concat)
        return logits

class MultimodalDarkPatternDetector(nn.Module):
    def __init__(self, num_classes=14):
        super().__init__()

        # === Vision backbone ===
        backbone = efficientnet_b0(weights=EfficientNet_B0_Weights.IMAGENET1K_V1)
        self.cnn = backbone.features
        self.avgpool = nn.AdaptiveAvgPool2d((1, 1))

        # === Text encoder (DistilBERT) ===
        self.text_encoder = DistilBertModel.from_pretrained("distilbert-base-multilingual-cased")
        self.text_proj = nn.Linear(768, 512)

        # === Visual projection ===
        self.visual_proj = nn.Linear(1280, 512)

        # === Fusion and classifier ===
        self.classifier = nn.Sequential(
            nn.Linear(1024, 512),
            nn.ReLU(),
            nn.Linear(512, num_classes)
        )

    def forward(self, images, input_ids, attention_mask):
        # images: [B, 3, H, W]
        # input_ids, attention_mask: [B, T]

        # Visual encoding
        visual_feats = self.cnn(images)  # [B, 1280, H', W']
        pooled = self.avgpool(visual_feats).squeeze(-1).squeeze(-1)  # [B, 1280]
        visual_embeds = self.visual_proj(pooled)  # [B, 512]

        # Textual encoding
        text_out = self.text_encoder(input_ids=input_ids, attention_mask=attention_mask)
        text_embeds = self.text_proj(text_out.last_hidden_state[:, 0, :])  # CLS token [B, 512]

        # Fusion
        fused = torch.cat([visual_embeds, text_embeds], dim=1)  # [B, 1024]
        logits = self.classifier(fused)  # [B, num_classes]

        return logits

import torch
import torch.nn as nn
import torch.nn.functional as F

class MultimodalROIHead(nn.Module):
    def __init__(self, visual_dim, text_model, num_classes):
        super().__init__()
        self.text_model = text_model
        self.text_dim = text_model.config.hidden_size

        self.visual_fc = nn.Sequential(
            nn.AdaptiveAvgPool2d((1, 1)),
            nn.Flatten(),
            nn.Linear(visual_dim, 512),
            nn.ReLU()
        )

        self.text_fc = nn.Sequential(
            nn.Linear(self.text_dim, 512),
            nn.ReLU()
        )

        self.fusion_fc = nn.Sequential(
            nn.Linear(512 + 512, 256),
            nn.ReLU(),
            nn.Dropout(0.2)
        )

        self.classifier = nn.Linear(256, num_classes)

    def forward(self, x):
        # x = Tuple[features, proposals, image_shapes, text tokens]
        features, proposals, image_shapes, box_features = x

        # features: Tensor de visión extraído por RoIAlign
        # box_features: diccionario con input_ids y attention_mask por ROI

        visual_out = self.visual_fc(features)

        input_ids = box_features["input_ids"]
        attention_mask = box_features["attention_mask"]
        text_outputs = self.text_model(input_ids=input_ids, attention_mask=attention_mask)
        cls_embeddings = text_outputs.last_hidden_state[:, 0, :]  # [CLS]

        text_out = self.text_fc(cls_embeddings)

        fused = torch.cat([visual_out, text_out], dim=1)
        fused = self.fusion_fc(fused)
        return fused
