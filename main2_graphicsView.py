import sys
import torch
import numpy as np
import cv2
import mss
import pytesseract
from PyQt6.QtWidgets import (
    QApplication, QGraphicsView, QGraphicsScene, QGraphicsRectItem,
    QGraphicsSimpleTextItem, QPushButton, QFrame, QLabel, QWidget, QGraphicsProxyWidget
)
from PyQt6.QtGui import QBrush, QPen, QColor, QPainter, QPolygon
from PyQt6.QtCore import Qt, QRectF, QTimer, QThread, QObject, pyqtSignal, pyqtSlot, QPoint
from torchvision.transforms import Compose, Resize, ToTensor
from torchvision.transforms.functional import to_tensor
from PIL import Image
from multimodal_heads import MultimodalFasterRCNN_EfficientB0

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
LABELS = {
    0: "Pop-up", 1: "Confusing", 2: "Color Trick", 3: "Prechecked",
    4: "Fake Urgency", 5: "Sneaky", 6: "Hard Exit", 7: "Fake Popularity",
    8: "Confirmshaming", 9: "Forced Action", 10: "Attention", 11: "Hidden Info",
    12: "Other"
}
CONFIDENCE_THRESHOLD = 0.5

class InferenceWorker(QObject):
    result_ready = pyqtSignal(list)

    def __init__(self, model):
        super().__init__()
        self.model = model
        self.running = True
        self.crop_transform = Compose([Resize((224, 224)), ToTensor()])

    @pyqtSlot()
    def run(self):
        if not self.running:
            return

        with mss.mss() as sct:
            monitor = sct.monitors[1]
            screenshot = sct.grab(monitor)
            frame = np.array(screenshot)[:, :, :3]
            pil_img = Image.fromarray(frame).convert("RGB")
            image_tensor = to_tensor(pil_img).to(DEVICE)

        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        custom_oem_psm = r'--oem 3 --psm 6'
        ocr_data = pytesseract.image_to_data(gray, output_type=pytesseract.Output.DICT, config=custom_oem_psm)

        ocr_regions = [((l, t, l+w, t+h), txt.strip())
                       for l, t, w, h, txt in zip(ocr_data["left"], ocr_data["top"],
                                                 ocr_data["width"], ocr_data["height"],
                                                 ocr_data["text"])
                       if txt.strip()]

        with torch.no_grad():
            detections = self.model.detector([image_tensor])[0]

        boxes = detections["boxes"].cpu()
        crops, texts, valid_boxes = [], [], []

        for box in boxes:
            x1, y1, x2, y2 = map(int, box.tolist())
            crop_img = frame[y1:y2, x1:x2]
            if crop_img.shape[0] < 5 or crop_img.shape[1] < 5:
                continue
            crop_pil = Image.fromarray(cv2.cvtColor(crop_img, cv2.COLOR_BGR2RGB))
            crops.append(self.crop_transform(crop_pil))
            region_texts = [t for (ox1, oy1, ox2, oy2), t in ocr_regions
                            if ox1 >= x1 and oy1 >= y1 and ox2 <= x2 and oy2 <= y2]
            texts.append(" ".join(region_texts))
            valid_boxes.append((x1, y1, x2, y2))

        if not crops:
            self.result_ready.emit([])
            return

        outputs = self.model.mm_infer(crops, texts)
        pred_probs = torch.softmax(outputs, dim=1)
        scores, pred_labels = torch.max(pred_probs, dim=1)

        detections = []
        for (box, label, score, text) in zip(valid_boxes, pred_labels, scores, texts):
            if score.item() < CONFIDENCE_THRESHOLD or label.item() >= 13:
                continue
            label_name = LABELS[label.item()]
            detections.append((box, label_name, score.item()))
        self.result_ready.emit(detections)

class DetectionBox(QGraphicsRectItem):
    all_boxes = []

    def __init__(self, rect, label, confidence):
        super().__init__(QRectF(*rect))
        self.setAcceptHoverEvents(True)
        self.setAcceptedMouseButtons(Qt.MouseButton.NoButton)
        self.default_pen = QPen(QColor(255, 224, 178), 1)
        self.hover_pen = QPen(QColor(255, 224, 178), 2)
        self.setBrush(QBrush(QColor(255, 224, 178, 50)))
        self.setPen(self.default_pen)
        self.label = label
        self.confidence = confidence
        self.rect_data = rect
        self.text = QGraphicsSimpleTextItem(f"{label} ({confidence:.2f})", self)
        self.text.setBrush(QBrush(Qt.GlobalColor.black))
        self.text.setZValue(2)
        self.text.setPos(rect[0] + 5, rect[1] - 20)
        self.text.setVisible(False)
        self.text.setAcceptHoverEvents(False)
        self.text.setAcceptedMouseButtons(Qt.MouseButton.NoButton)
        DetectionBox.all_boxes.append(self)

    def hoverEnterEvent(self, event):
        cursor_pos = event.scenePos()
        smallest = min(
            (box for box in DetectionBox.all_boxes if box.contains(cursor_pos)),
            key=lambda b: b.rect().width() * b.rect().height(),
            default=None
        )
        if smallest != self:
            return
        for box in DetectionBox.all_boxes:
            box.setBrush(QBrush(Qt.GlobalColor.transparent))
            box.setPen(QPen(QColor(255, 224, 178), 1))
        self.setPen(self.hover_pen)
        self.text.setVisible(True)
        super().hoverEnterEvent(event)

    def hoverLeaveEvent(self, event):
        for box in DetectionBox.all_boxes:
            box.setBrush(QBrush(QColor(255, 224, 178, 50)))
            box.setPen(box.default_pen)
        self.text.setVisible(False)
        super().hoverLeaveEvent(event)

class TrapezoidMenu(QWidget):
    def __init__(self, parent):
        super().__init__(parent)
        self.setFixedSize(500, 50)
        self.setAttribute(Qt.WidgetAttribute.WA_TranslucentBackground)

        self.prompt = QLabel("127.0.0.1", self)
        self.prompt.setStyleSheet("color: white; font-size: 14pt; font-weight: bold;")
        self.prompt.setAlignment(Qt.AlignmentFlag.AlignCenter)
        self.prompt.setGeometry(150, 10, 200, 30)

        self.close_button = QPushButton("❌", self)
        self.close_button.setGeometry(460, 10, 30, 30)
        self.close_button.setStyleSheet("background-color: transparent; color: white;")
        self.close_button.setToolTip("Cerrar")
        self.close_button.clicked.connect(QApplication.quit)

        self.pause_button = QPushButton("▶️", self)
        self.pause_button.setGeometry(10, 10, 30, 30)
        self.pause_button.setStyleSheet("background-color: transparent; color: white;")
        self.pause_button.setToolTip("Pausar/Reanudar")

        self.toggle_button = QPushButton("🔽", self)
        self.toggle_button.setGeometry(420, 10, 30, 30)
        self.toggle_button.setStyleSheet("background-color: transparent; color: white;")
        self.toggle_button.setToolTip("Ocultar menú")
        self.toggle_button.clicked.connect(self.toggle_visibility)

    def paintEvent(self, event):
        painter = QPainter(self)
        polygon = QPolygon([
            QPoint(10, 0), QPoint(self.width() - 10, 0),
            QPoint(self.width(), self.height()), QPoint(0, self.height())
        ])
        painter.setRenderHint(QPainter.RenderHint.Antialiasing)
        painter.setBrush(QColor(42, 110, 187))
        painter.setPen(QColor(0, 0, 0))
        painter.drawPolygon(polygon)

    def toggle_visibility(self):
        self.setVisible(not self.isVisible())

class OverlayGraphicsView(QGraphicsView):
    def __init__(self):
        super().__init__()
        self.setWindowFlags(Qt.WindowType.FramelessWindowHint | Qt.WindowType.WindowStaysOnTopHint)
        self.setAttribute(Qt.WidgetAttribute.WA_TranslucentBackground)
        self.viewport().setAttribute(Qt.WidgetAttribute.WA_TranslucentBackground)
        self.setStyleSheet("QGraphicsView { background: transparent; }")
        self.setFrameShape(QFrame.Shape.NoFrame)
        self.setAlignment(Qt.AlignmentFlag.AlignLeft | Qt.AlignmentFlag.AlignTop)
        self.setMouseTracking(True)
        self.setRenderHint(QPainter.RenderHint.Antialiasing)
        self.setViewportUpdateMode(QGraphicsView.ViewportUpdateMode.FullViewportUpdate)

        self.scene = QGraphicsScene(self)
        self.setScene(self.scene)
        self.setSceneRect(QRectF(QApplication.primaryScreen().geometry()))
        self.showFullScreen()

        border_pen = QPen(QColor(255, 0, 0), 3)
        border_rect = QGraphicsRectItem(self.sceneRect())
        border_rect.setPen(border_pen)
        border_rect.setBrush(Qt.GlobalColor.transparent)
        border_rect.setZValue(200)
        self.scene.addItem(border_rect)

        self.init_menu()
        self.boxes = []
        self.running = True
        self.load_model()
        self.start_timer()

    def init_menu(self):
        self.menu_widget = TrapezoidMenu(self)
        self.menu_proxy = QGraphicsProxyWidget()
        self.menu_proxy.setWidget(self.menu_widget)
        self.menu_proxy.setPos((self.width() - 500) // 2, 0)
        self.menu_proxy.setZValue(1000)
        self.scene.addItem(self.menu_proxy)

    def load_model(self):
        self.model = MultimodalFasterRCNN_EfficientB0(num_classes=13).to(DEVICE)
        self.model.load_state_dict(torch.load("multimodal_frcnn_efficientb0_full.pth", map_location=DEVICE))
        self.model.eval()
        self.thread = QThread()
        self.worker = InferenceWorker(self.model)
        self.worker.moveToThread(self.thread)
        self.thread.started.connect(self.worker.run)
        self.worker.result_ready.connect(self.on_detections_ready)

    def start_timer(self):
        self.timer = QTimer()
        self.timer.timeout.connect(self.safe_start_thread)
        self.timer.setInterval(2000)
        self.timer.start()

    def safe_start_thread(self):
        if self.running and not self.thread.isRunning():
            self.thread.start()

    def on_detections_ready(self, detections):
        for box in self.boxes:
            self.scene.removeItem(box)
        self.boxes.clear()
        DetectionBox.all_boxes.clear()

        for priority, ((x1, y1, x2, y2), label, conf) in enumerate(detections[::-1]):
            box = DetectionBox((x1, y1, x2 - x1, y2 - y1), label, conf)
            box.setZValue(priority)
            self.scene.addItem(box)
            self.boxes.append(box)

        self.thread.quit()

if __name__ == "__main__":
    app = QApplication(sys.argv)
    overlay = OverlayGraphicsView()
    sys.exit(app.exec())
