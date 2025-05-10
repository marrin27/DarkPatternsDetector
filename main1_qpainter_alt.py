import sys
import cv2
import numpy as np
import torch
import mss
from PyQt5 import QtWidgets, QtGui, QtCore
from torchvision import transforms
from train_multimodal_detector_alt import MultimodalFasterRCNN_EfficientB0  # Importa el modelo entrenado

# === CONFIGURACIÓN ===
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
CONFIDENCE_THRESHOLD = 0.5  # Ajustado para reducir falsos positivos
LABELS = {
    0: "Pop-up", 1: "Confusing", 2: "Color Trick", 3: "Prechecked",
    4: "Fake Urgency", 5: "Sneaky", 6: "Hard Exit", 7: "Fake Popularity",
    8: "Confirmshaming", 9: "Forced Action", 10: "Attention", 11: "Hidden Info",
    12: "Other"
}
transform = transforms.Compose([
    transforms.ToTensor(),
    transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])
])

# === WORKER DE INFERENCIA CON MODELO MULTIMODAL ===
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

        print("🖼️ Capturando pantalla...")
        with mss.mss() as sct:
            monitor = sct.monitors[1]
            screenshot = sct.grab(monitor)
            frame = np.array(screenshot)[:, :, :3]

        pil_image = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        image_tensor = transform(pil_image).unsqueeze(0).to(DEVICE)

        with torch.no_grad():
            detections = self.model([image_tensor.squeeze(0)], [{}])  # Forward del modelo

        results = []
        for logits, labels in detections:
            for i, logit in enumerate(logits):
                score = torch.softmax(logit, dim=0).max().item()
                if score < CONFIDENCE_THRESHOLD:
                    continue
                label_id = labels[i].item()
                label = LABELS[label_id]
                print(f"📦 Clase: {label}, Confianza: {score:.2f}")
                results.append((label, score))

        self.result_ready.emit(results)

# === VISUALIZACIÓN ===
class ScreenOverlay(QtWidgets.QWidget):
    def __init__(self):
        super().__init__()
        self.setMouseTracking(True)
        QtWidgets.QApplication.instance().installEventFilter(self)
        self.detections = []
        self.running = True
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
        """Carga el modelo entrenado multimodal"""
        print("[INFO] Cargando modelo multimodal...")
        model = MultimodalFasterRCNN_EfficientB0(num_classes=len(LABELS)).to(DEVICE)
        checkpoint = torch.load("multimodal_frcnn_efficientb0_full.pth", map_location=DEVICE)
        model.load_state_dict(checkpoint)
        model.eval()

        # Prepara el hilo de inferencia
        self.thread = QtCore.QThread()
        self.worker = InferenceWorker(model)
        self.worker.moveToThread(self.thread)
        self.thread.started.connect(self.worker.run)
        self.worker.result_ready.connect(self.on_detections_ready)

        # Guarda referencia para uso posterior
        self.model = model

    def start_timer(self):
        self.timer = QtCore.QTimer()
        self.timer.timeout.connect(self.safe_start_thread)
        self.timer.setInterval(1500)
        self.timer.start()

    def safe_start_thread(self):
        if self.running and not self.thread.isRunning():
            self.thread.start()

    def on_detections_ready(self, detections):
        self.detections = detections
        self.thread.quit()
        self.update()

    def paintEvent(self, event):
        """Lógica principal de renderizado gráfico del overlay"""
        painter = QtGui.QPainter(self)
        painter.setRenderHint(QtGui.QPainter.Antialiasing)

        # Borde rojo general de la app
        painter.setPen(QtGui.QPen(QtGui.QColor(255, 0, 0), 4))
        painter.drawRect(self.rect())

        self.draw_overlay(painter)

    def draw_overlay(self, painter, show_all=True):
        """Dibuja los recuadros para cada dark pattern detectado"""
        painter.setFont(QtGui.QFont("Arial", 10))

        for i, (box, label, conf) in enumerate(self.detections):
            x1, y1, x2, y2 = box

            if i == self.hovered_box_index:
                # Si está en hover, solo borde y texto
                painter.setBrush(QtCore.Qt.NoBrush)
                painter.setPen(QtGui.QPen(QtGui.QColor(255, 224, 178, 100), 2))
                painter.drawRect(x1, y1, x2 - x1, y2 - y1)
                painter.setPen(QtGui.QPen(QtGui.QColor(0, 0, 0)))
                painter.drawText(x1 + 5, y1 - 8, f"{label} ({conf:.2f})")
            else:
                # Si no está en hover, mostrar fondo suave
                color = QtGui.QColor(255, 224, 178, 100)
                painter.setBrush(QtGui.QBrush(color))
                painter.setPen(QtCore.Qt.NoPen)
                painter.drawRect(x1, y1, x2 - x1, y2 - y1)

# === EJECUCIÓN ===
if __name__ == "__main__":
    app = QtWidgets.QApplication(sys.argv)
    overlay = ScreenOverlay()
    sys.exit(app.exec_())