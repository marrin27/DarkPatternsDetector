import sys
import torch
import numpy as np
import cv2
import mss
from PyQt5 import QtWidgets, QtGui, QtCore
from torchvision.transforms.functional import to_tensor
from PIL import Image
from train_multimodal_detector_alt import MultimodalFasterRCNN_EfficientB0

# === CONFIG ===
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
LABELS = {
    0: "Pop-up", 1: "Confusing", 2: "Color Trick", 3: "Prechecked",
    4: "Fake Urgency", 5: "Sneaky", 6: "Hard Exit", 7: "Fake Popularity",
    8: "Confirmshaming", 9: "Forced Action", 10: "Attention", 11: "Hidden Info",
    12: "Other"
}
CONFIDENCE_THRESHOLD = 0.5


# === WORKER EN HILO SECUNDARIO ===
class InferenceWorker(QtCore.QObject):
    result_ready = QtCore.pyqtSignal(list)

    def __init__(self, model):
        super().__init__()
        self.model = model
        self.running = True

    @QtCore.pyqtSlot()
    def run(self):
        if not self.running:
            return

        with mss.mss() as sct:
            monitor = sct.monitors[1]
            screenshot = sct.grab(monitor)
            frame = np.array(screenshot)[:, :, :3]

        image = Image.fromarray(frame).convert("RGB")
        image_tensor = to_tensor(image).to(DEVICE)

        with torch.no_grad():
            outputs = self.model([image_tensor], None)

        detections = []
        if outputs:
            logits, targets = outputs[0]
            pred_probs = torch.softmax(logits, dim=1)
            pred_scores, pred_labels = torch.max(pred_probs, dim=1)

            for box, label, conf in zip(targets["boxes"], pred_labels, pred_scores):
                if conf.item() >= CONFIDENCE_THRESHOLD and label.item() < 13:
                    x1, y1, x2, y2 = map(int, box.tolist())
                    label_text = LABELS[label.item()]
                    detections.append(((x1, y1, x2, y2), label_text, conf.item()))

        # Mostrar en consola
        print("\n🧠 Detecciones actuales:")
        if not detections:
            print("❌ No se detectaron dark patterns.")
        for box, label, conf in detections:
            print(f"📦 Caja: {box} | Clase: {label} | Confianza: {conf:.2f}")

        self.result_ready.emit(detections)


# === INTERFAZ Y VISUALIZACION ===
class ScreenOverlay(QtWidgets.QWidget):
    def __init__(self):
        super().__init__()
        self.setMouseTracking(True)
        self.detections = []
        self.mouse_pos = QtCore.QPoint(-1, -1)
        self.hovered_box_index = -1
        self.running = True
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

        self.toggle_button = QtWidgets.QPushButton("⏸️ Pausar")
        self.toggle_button.setFixedSize(140, 40)
        self.toggle_button.setStyleSheet("font-size: 16px; background-color: rgba(255,255,255,160); border: none;")
        self.toggle_button.clicked.connect(self.toggle_detection)
        layout.addWidget(self.toggle_button)

        self.control_panel.setLayout(layout)
        self.control_panel.show()

    def toggle_detection(self):
        self.running = not self.running
        self.worker.running = self.running
        self.toggle_button.setText("▶️ Reanudar" if not self.running else "⏸️ Pausar")

    def load_model(self):
        self.model = MultimodalFasterRCNN_EfficientB0(num_classes=13).to(DEVICE)
        checkpoint = torch.load("multimodal_frcnn_efficientb0_full.pth", map_location=DEVICE)
        self.model.load_state_dict(checkpoint)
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
        self.detections = detections  # se sobrescriben, no se acumulan
        self.thread.quit()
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
                # Hover: borde visible sin fondo
                painter.setBrush(QtCore.Qt.NoBrush)
                painter.setPen(QtGui.QPen(QtGui.QColor(255, 0, 0, 220), 2))
                painter.drawRect(x1, y1, x2 - x1, y2 - y1)
                painter.setPen(QtGui.QPen(QtGui.QColor(0, 0, 0)))
                painter.drawText(x1 + 5, y1 - 8, f"{label} ({conf:.2f})")
            else:
                # Fondo suave y sin borde
                color = QtGui.QColor(255, 224, 178, 100)
                painter.setBrush(QtGui.QBrush(color))
                painter.setPen(QtCore.Qt.NoPen)
                painter.drawRect(x1, y1, x2 - x1, y2 - y1)


# === ENTRADA PRINCIPAL ===
if __name__ == "__main__":
    app = QtWidgets.QApplication(sys.argv)
    overlay = ScreenOverlay()
    sys.exit(app.exec_())
