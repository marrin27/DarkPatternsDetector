import sys
import torch
import numpy as np
import cv2
import mss
from PyQt5 import QtWidgets, QtGui, QtCore
from torchvision.transforms.functional import to_tensor
from torchvision.models.detection import fasterrcnn_resnet50_fpn
from transformers import DistilBertTokenizer
from PIL import Image
from train_multimodal_detector_alt import MultimodalFasterRCNN_EfficientB0  # Asegúrate de que el archivo esté correctamente definido

# === CONFIG ===
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
LABELS = {
    0: "Pop-up", 1: "Confusing", 2: "Color Trick", 3: "Prechecked",
    4: "Fake Urgency", 5: "Sneaky", 6: "Hard Exit", 7: "Fake Popularity",
    8: "Confirmshaming", 9: "Forced Action", 10: "Attention", 11: "Hidden Info",
    12: "Other"
}
CONFIDENCE_THRESHOLD = 0.5


# === CLASE PRINCIPAL DE INFERENCIA Y PINTADO ===
class ScreenOverlay(QtWidgets.QWidget):
    def __init__(self):
        super().__init__()
        self.setMouseTracking(True)
        self.detections = []
        self.mouse_pos = QtCore.QPoint(-1, -1)
        self.hovered_box_index = -1
        self.setup_ui()
        self.load_model()
        self.start_timer()

    def setup_ui(self):
        self.setWindowFlags(QtCore.Qt.FramelessWindowHint | QtCore.Qt.WindowStaysOnTopHint)
        self.setAttribute(QtCore.Qt.WA_TranslucentBackground)
        self.setAttribute(QtCore.Qt.WA_NoSystemBackground)
        self.setAttribute(QtCore.Qt.WA_TransparentForMouseEvents, True)
        self.showFullScreen()

        self.control_panel = QtWidgets.QWidget(self)
        self.control_panel.setGeometry(20, 20, 300, 80)
        self.control_panel.setStyleSheet("background-color: transparent;")

        layout = QtWidgets.QHBoxLayout()
        layout.setContentsMargins(10, 10, 10, 10)
        layout.setSpacing(15)

        self.close_button = QtWidgets.QPushButton("❌ Cerrar")
        self.close_button.setFixedSize(120, 40)
        self.close_button.setStyleSheet("font-size: 16px; background-color: rgba(255,255,255,160); border: none;")
        self.close_button.clicked.connect(self.close)
        layout.addWidget(self.close_button)

        self.refresh_button = QtWidgets.QPushButton("🔄 Detectar")
        self.refresh_button.setFixedSize(140, 40)
        self.refresh_button.setStyleSheet("font-size: 16px; background-color: rgba(255,255,255,160); border: none;")
        self.refresh_button.clicked.connect(self.run_detection)
        layout.addWidget(self.refresh_button)

        self.control_panel.setLayout(layout)
        self.control_panel.show()

    def load_model(self):
        self.model = MultimodalFasterRCNN_EfficientB0(num_classes=13).to(DEVICE)
        checkpoint = torch.load("multimodal_frcnn_efficientb0_full.pth", map_location=DEVICE)
        self.model.load_state_dict(checkpoint)
        self.model.eval()
        self.tokenizer = DistilBertTokenizer.from_pretrained("distilbert-base-uncased")

    def start_timer(self):
        self.timer = QtCore.QTimer()
        self.timer.timeout.connect(self.run_detection)
        self.timer.setInterval(3000)
        self.timer.start()

    def run_detection(self):
        with mss.mss() as sct:
            monitor = sct.monitors[1]
            screenshot = sct.grab(monitor)
            frame = np.array(screenshot)[:, :, :3]

        image = Image.fromarray(frame).convert("RGB")
        image_tensor = to_tensor(image).to(DEVICE)

        # Llamada al modelo con imagen como lista
        with torch.no_grad():
            detections_batch = self.model([image_tensor], None)

        if not detections_batch or not detections_batch[0]:
            self.detections = []
            self.update()
            return

        boxes, labels, confidences = [], [], []
        for logits, targets in detections_batch:
            pred_probs = torch.softmax(logits, dim=1)
            pred_scores, pred_labels = torch.max(pred_probs, dim=1)

            for box, label, conf in zip(targets["boxes"], pred_labels, pred_scores):
                if conf.item() >= CONFIDENCE_THRESHOLD and label.item() < 13:
                    x1, y1, x2, y2 = map(int, box.tolist())
                    boxes.append((x1, y1, x2, y2))
                    labels.append(LABELS[label.item()])
                    confidences.append(conf.item())

        self.detections = list(zip(boxes, labels, confidences))
        self.update()

    def eventFilter(self, source, event):
        if event.type() == QtCore.QEvent.MouseMove:
            self.mouse_pos = event.pos()
            self.update_hovered_box()
        return super().eventFilter(source, event)

    def update_hovered_box(self):
        self.hovered_box_index = -1
        for i, (x1, y1, x2, y2) in enumerate([box for box, _, _ in self.detections]):
            if QtCore.QRect(x1, y1, x2 - x1, y2 - y1).contains(self.mouse_pos):
                self.hovered_box_index = i
                break
        self.update()

    def paintEvent(self, event):
        painter = QtGui.QPainter(self)
        painter.setRenderHint(QtGui.QPainter.Antialiasing)
        painter.setPen(QtGui.QPen(QtGui.QColor(255, 0, 0), 4))
        painter.drawRect(self.rect())
        self.draw_overlay(painter)

    def draw_overlay(self, painter):
        painter.setFont(QtGui.QFont("Arial", 10))
        for i, (box, label, conf) in enumerate(self.detections):
            x1, y1, x2, y2 = box
            if i == self.hovered_box_index:
                painter.setBrush(QtCore.Qt.NoBrush)
                painter.setPen(QtGui.QPen(QtGui.QColor(255, 224, 178, 100), 2))
                painter.drawRect(x1, y1, x2 - x1, y2 - y1)
                painter.setPen(QtGui.QPen(QtGui.QColor(0, 0, 0)))
                painter.drawText(x1 + 5, y1 - 8, f"{label} ({conf:.2f})")
            else:
                color = QtGui.QColor(255, 224, 178, 100)
                painter.setBrush(QtGui.QBrush(color))
                painter.setPen(QtCore.Qt.NoPen)
                painter.drawRect(x1, y1, x2 - x1, y2 - y1)


# === EJECUCIÓN ===
if __name__ == "__main__":
    app = QtWidgets.QApplication(sys.argv)
    overlay = ScreenOverlay()
    sys.exit(app.exec_())
