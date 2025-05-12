import sys
import torch
import numpy as np
import cv2
import mss
import pytesseract
from PyQt5 import QtWidgets, QtGui, QtCore
from torchvision.transforms import Compose, Resize, ToTensor
from torchvision.transforms.functional import to_tensor
from PIL import Image
from train_multimodal_detector_alt import MultimodalFasterRCNN_EfficientB0
from PyQt5.QtCore import QRectF

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
LABELS = {
    0: "Pop-up", 1: "Confusing", 2: "Color Trick", 3: "Prechecked",
    4: "Fake Urgency", 5: "Sneaky", 6: "Hard Exit", 7: "Fake Popularity",
    8: "Confirmshaming", 9: "Forced Action", 10: "Attention", 11: "Hidden Info",
    12: "Other"
}
CONFIDENCE_THRESHOLD = 0.5

class InferenceWorker(QtCore.QObject):
    result_ready = QtCore.pyqtSignal(list)

    def __init__(self, model):
        super().__init__()
        self.model = model
        self.running = True
        self.crop_transform = Compose([Resize((224, 224)), ToTensor()])

    @QtCore.pyqtSlot()
    def run(self):
        if not self.running:
            return

        print("\n🔁 Nueva ronda de detección:")

        with mss.mss() as sct:
            monitor = sct.monitors[1]
            screenshot = sct.grab(monitor)
            frame = np.array(screenshot)[:, :, :3]
            pil_img = Image.fromarray(frame).convert("RGB")
            image_tensor = to_tensor(pil_img).to(DEVICE)

        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        ocr_data = pytesseract.image_to_data(gray, output_type=pytesseract.Output.DICT)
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
            print("❌ No hay regiones válidas.")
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
            print(f"📆 Caja: {box} | Clase: {label_name} | Confianza: {score:.2f} | Texto: '{text}'")
            detections.append((box, label_name, score.item()))
        self.result_ready.emit(detections)

class DetectionBox(QtWidgets.QGraphicsRectItem):
    def __init__(self, rect, label, confidence):
        super().__init__(QtCore.QRectF(*rect))
        self.setAcceptHoverEvents(True)
        self.setAcceptedMouseButtons(QtCore.Qt.NoButton)
        self.setFlag(QtWidgets.QGraphicsItem.ItemIsSelectable, False)
        self.setFlag(QtWidgets.QGraphicsItem.ItemIsFocusable, False)
        self.setFlag(QtWidgets.QGraphicsItem.ItemIgnoresInput, True)  # <- PASA clics a lo que hay debajo
        self.setZValue(1)
        self.default_brush = QtGui.QBrush(QtGui.QColor(255, 224, 178, 100))
        self.setBrush(self.default_brush)
        self.setPen(QtGui.QPen(QtCore.Qt.NoPen))
        self.label = label
        self.confidence = confidence
        self.text = QtWidgets.QGraphicsSimpleTextItem(f"{label} ({confidence:.2f})", self)
        self.text.setBrush(QtGui.QBrush(QtCore.Qt.black))
        self.text.setZValue(2)
        self.text.setPos(rect[0] + 5, rect[1] - 20)
        self.text.setVisible(False)
        self.text.setAcceptHoverEvents(False)
        self.text.setAcceptedMouseButtons(QtCore.Qt.NoButton)
        self.text.setFlag(QtWidgets.QGraphicsItem.ItemIsSelectable, False)
        self.text.setFlag(QtWidgets.QGraphicsItem.ItemIsFocusable, False)
        self.text.setFlag(QtWidgets.QGraphicsItem.ItemIgnoresInput, True)

    def hoverEnterEvent(self, event):
        self.setPen(QtGui.QPen(QtGui.QColor(255, 0, 0), 2))
        self.text.setVisible(True)
        super().hoverEnterEvent(event)

    def hoverLeaveEvent(self, event):
        self.setPen(QtGui.QPen(QtCore.Qt.NoPen))
        self.text.setVisible(False)
        super().hoverLeaveEvent(event)

class OverlayGraphicsView(QtWidgets.QGraphicsView):
    def __init__(self):
        super().__init__()
        self.setWindowFlags(QtCore.Qt.FramelessWindowHint | QtCore.Qt.WindowStaysOnTopHint)
        self.setAttribute(QtCore.Qt.WA_TranslucentBackground)
        self.setStyleSheet("background: transparent;")
        self.setFrameShape(QtWidgets.QFrame.NoFrame)
        self.setAlignment(QtCore.Qt.AlignLeft | QtCore.Qt.AlignTop)
        self.setHorizontalScrollBarPolicy(QtCore.Qt.ScrollBarAlwaysOff)
        self.setVerticalScrollBarPolicy(QtCore.Qt.ScrollBarAlwaysOff)
        self.setMouseTracking(True)
        self.setRenderHint(QtGui.QPainter.Antialiasing)
        self.setAttribute(QtCore.Qt.WA_TransparentForMouseEvents, True)
        self.setViewportUpdateMode(QtWidgets.QGraphicsView.FullViewportUpdate)
        self.setScene(QtWidgets.QGraphicsScene(self))
        self.setSceneRect(QRectF(QtWidgets.QApplication.primaryScreen().geometry()))
        self.showFullScreen()

        self.boxes = []
        self.running = True
        self.load_model()
        self.create_buttons()
        self.start_timer()

    def create_buttons(self):
        self.pause_button = QtWidgets.QPushButton("⏸️ Pausar")
        self.pause_button.setStyleSheet("font-size: 16px; background-color: white; border: none;")
        self.pause_button.setFixedSize(140, 40)
        self.pause_button.clicked.connect(self.toggle_detection)
        proxy_pause = self.scene().addWidget(self.pause_button)
        proxy_pause.setZValue(10)
        proxy_pause.setPos(30, 30)

        self.close_button = QtWidgets.QPushButton("❌ Cerrar")
        self.close_button.setStyleSheet("font-size: 16px; background-color: white; border: none;")
        self.close_button.setFixedSize(140, 40)
        self.close_button.clicked.connect(QtWidgets.QApplication.quit)
        proxy_close = self.scene().addWidget(self.close_button)
        proxy_close.setZValue(10)
        proxy_close.setPos(180, 30)

    def toggle_detection(self):
        self.running = not self.running
        self.worker.running = self.running
        self.pause_button.setText("▶️ Reanudar" if not self.running else "⏸️ Pausar")

    def load_model(self):
        self.model = MultimodalFasterRCNN_EfficientB0(num_classes=13).to(DEVICE)
        self.model.load_state_dict(torch.load("multimodal_frcnn_efficientb0_full.pth", map_location=DEVICE))
        self.model.eval()

        self.thread = QtCore.QThread()
        self.worker = InferenceWorker(self.model)
        self.worker.moveToThread(self.thread)
        self.thread.started.connect(self.worker.run)
        self.worker.result_ready.connect(self.on_detections_ready)

    def start_timer(self):
        self.timer = QtCore.QTimer()
        self.timer.timeout.connect(self.safe_start_thread)
        self.timer.setInterval(2000)
        self.timer.start()

    def safe_start_thread(self):
        if self.running and not self.thread.isRunning():
            self.thread.start()

    def on_detections_ready(self, detections):
        for box in self.boxes:
            self.scene().removeItem(box)
        self.boxes.clear()

        for priority, ((x1, y1, x2, y2), label, conf) in enumerate(detections[::-1]):
            box = DetectionBox((x1, y1, x2 - x1, y2 - y1), label, conf)
            box.setZValue(priority)
            self.scene().addItem(box)
            self.boxes.append(box)

        self.thread.quit()

if __name__ == "__main__":
    app = QtWidgets.QApplication(sys.argv)
    overlay = OverlayGraphicsView()
    sys.exit(app.exec_())
