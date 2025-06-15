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
import torch.nn.functional as F


device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    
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