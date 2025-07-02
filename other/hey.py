import torch
from core.model import MultimodalFasterRCNN_EfficientB0

class ExportableMultimodalDetector(torch.nn.Module):
    def __init__(self, model_path, num_classes=16):
        super().__init__()
        self.model = MultimodalFasterRCNN_EfficientB0(num_classes)
        state = torch.load(model_path, map_location="cpu")
        self.model.load_state_dict(state["model_state_dict"])
        self.model.eval()

    def forward(self, image_tensor):
        # image_tensor: Tensor [1, 3, H, W]
        # convertir a lista como espera Faster R-CNN
        outputs = self.model([image_tensor[0]])  # batch size = 1
        det = outputs[0]

        max_det = 100  # detections máximas
        def pad(t, size): return torch.cat([t, t.new_zeros((size - t.size(0), *t.shape[1:]))]) if t.size(0) < size else t[:size]

        boxes = pad(det["boxes"], max_det)
        labels = pad(det["labels"].unsqueeze(1), max_det).squeeze(1)
        scores = pad(det["scores"].unsqueeze(1), max_det).squeeze(1)

        return boxes, labels, scores

# Crear modelo
model = ExportableMultimodalDetector("best_multimodal_model.pth", num_classes=15)
model.eval()

# Dummy input: tensor directo
dummy_input = torch.randn(1, 3, 512, 512)

# Exportar
torch.onnx.export(
    model,
    dummy_input,
    "extension/multimodal_detector_full.onnx",
    input_names=["images"],
    output_names=["boxes", "labels", "scores"],
    opset_version=17,
    dynamic_axes={
        "images": {0: "batch"},
        "boxes": {0: "detections"},
        "labels": {0: "detections"},
        "scores": {0: "detections"}
    }
)
