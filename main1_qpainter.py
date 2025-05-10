import sys
import cv2
import numpy as np
import torch
import pytesseract
import re
import mss
from PyQt5 import QtWidgets, QtGui, QtCore
from torchvision import transforms
from torchvision.models import efficientnet_b0, EfficientNet_B0_Weights
from transformers import BertTokenizer
from PIL import Image
from multimodal_detector import MultimodalHead

# === CONFIGURACION ===
# Selección automática de dispositivo (GPU si está disponible)
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")

# Umbral mínimo de confianza para mostrar una predicción
CONFIDENCE_THRESHOLD = 0.005

# Diccionario de etiquetas del modelo
LABELS = {
    0: "Pop-up", 1: "Confusing", 2: "Color Trick", 3: "Prechecked",
    4: "Fake Urgency", 5: "Sneaky", 6: "Hard Exit", 7: "Fake Popularity",
    8: "Confirmshaming", 9: "Forced Action", 10: "Attention", 11: "Hidden Info",
    12: "Other", 13: "Not a DP"
}

# Transformación estándar para la red EfficientNet
crop_transform = transforms.Compose([
    transforms.Resize((224, 224)),
    transforms.ToTensor(),
    transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])
])

# Limpieza de texto: elimina URLs y normaliza espacios
def clean_text(text):
    text = text.strip()
    text = re.sub(r"(https?://\S+|www\.\S+|\b\S+\.(com|org|net|es|info|io|co)(/\S*)?)", "", text, flags=re.IGNORECASE)
    return text

# Cálculo de IoU (Intersection over Union) entre dos cajas
# Usado para evitar solapamientos significativos
def iou(boxA, boxB):
    xA = max(boxA[0], boxB[0])
    yA = max(boxA[1], boxB[1])
    xB = min(boxA[2], boxB[2])
    yB = min(boxA[3], boxB[3])
    interArea = max(0, xB - xA) * max(0, yB - yA)
    boxAArea = (boxA[2] - boxA[0]) * (boxA[3] - boxA[1])
    boxBArea = (boxB[2] - boxB[0]) * (boxB[3] - boxB[1])
    return interArea / float(boxAArea + boxBArea - interArea + 1e-6)

# Clase encargada de capturar pantalla, ejecutar OCR, y hacer inferencia con el modelo
class InferenceWorker(QtCore.QObject):
    result_ready = QtCore.pyqtSignal(list)

    def __init__(self, cnn, mm_head, tokenizer):
        super().__init__()
        self.cnn = cnn
        self.mm_head = mm_head
        self.tokenizer = tokenizer
        self.reduction_fc = torch.nn.Linear(1280, 1024).to(DEVICE)  # Reducción de dimensión de 1280 a 1024
        self.running = True

    @QtCore.pyqtSlot()
    def run(self):
        if not self.running:
            return

        # Captura de pantalla con mss
        print("🖼️ Capturando pantalla...")
        with mss.mss() as sct:
            monitor = sct.monitors[1]
            screenshot = sct.grab(monitor)
            frame = np.array(screenshot)[:, :, :3]

        # Conversión a escala de grises y OCR
        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        print("🔍 Ejecutando OCR...")
        ocr_data = pytesseract.image_to_data(gray, output_type=pytesseract.Output.DICT, config="--psm 3")

        ocr_boxes, ocr_texts = [], []
        paragraph_text = ""
        paragraph_coords = [float("inf"), float("inf"), 0, 0]
        last_y = -100
        last_h = 10
        threshold_factor = 1.5

        # Agrupación de líneas en párrafos dinámicamente
        for i in range(len(ocr_data["text"])):
            raw_text = ocr_data["text"][i].strip()
            text = clean_text(raw_text)
            if len(text) < 2 or text.isnumeric():
                continue

            x, y, w, h = ocr_data["left"][i], ocr_data["top"][i], ocr_data["width"][i], ocr_data["height"][i]
            x1, y1, x2, y2 = x, y, x + w, y + h

            if abs(y1 - last_y) > threshold_factor * last_h and paragraph_text:
                ocr_boxes.append(tuple(paragraph_coords))
                ocr_texts.append(paragraph_text.strip())
                paragraph_text = ""
                paragraph_coords = [float("inf"), float("inf"), 0, 0]

            paragraph_text += " " + text
            paragraph_coords[0] = min(paragraph_coords[0], x1)
            paragraph_coords[1] = min(paragraph_coords[1], y1)
            paragraph_coords[2] = max(paragraph_coords[2], x2)
            paragraph_coords[3] = max(paragraph_coords[3], y2)
            last_y = y1
            last_h = h

        if paragraph_text:
            ocr_boxes.append(tuple(paragraph_coords))
            ocr_texts.append(paragraph_text.strip())

        if not ocr_boxes:
            self.result_ready.emit([])
            return

        # Transformación de crops para pasarlos al modelo
        crops = []
        for (x1, y1, x2, y2) in ocr_boxes:
            crop = frame[y1:y2, x1:x2]
            try:
                pil_crop = Image.fromarray(cv2.cvtColor(crop, cv2.COLOR_BGR2RGB))
                crop_tensor = crop_transform(pil_crop)
                crops.append(crop_tensor)
            except:
                continue

        if not crops:
            self.result_ready.emit([])
            return

        # Inferencia del modelo multimodal
        with torch.no_grad():
            image_batch = torch.stack(crops).to(DEVICE)
            visual_feats = self.cnn(image_batch)
            pooled_feats = torch.nn.functional.adaptive_avg_pool2d(visual_feats, (1, 1)).squeeze(-1).squeeze(-1)
            reduced_feats = self.reduction_fc(pooled_feats)
            logits = self.mm_head(reduced_feats, ocr_texts)
            probs = torch.softmax(logits, dim=1)
            confidences, preds = torch.max(probs, dim=1)

        detections = []
        print("\n🔎 Resultados del modelo:")
        for i, (box, cls_id, conf) in enumerate(zip(ocr_boxes, preds.cpu(), confidences.cpu())):
            label_id = cls_id.item()
            confidence = conf.item()
            label = LABELS.get(label_id, "Unknown")
            text = ocr_texts[i] if i < len(ocr_texts) else ""

            if label_id == 13 or confidence < CONFIDENCE_THRESHOLD:
                continue
            print(f"📦 Región: {box}, Clase: {label}, Confianza: {confidence:.2f}, Texto: '{text}'")
            detections.append((box, label, confidence))

        self.last_combined_boxes = ocr_boxes
        self.last_combined_texts = ocr_texts
        self.result_ready.emit(detections)


# === CLASE DE VISUALIZACIÓN ===
class ScreenOverlay(QtWidgets.QWidget):
    """
    Clase principal de superposición visual en pantalla completa.
    Muestra regiones detectadas y responde a eventos de hover.
    """
    def __init__(self):
        super().__init__()
        self.setMouseTracking(True)
        QtWidgets.QApplication.instance().installEventFilter(self)
        self.detections = []  # Detecciones activas del modelo
        self.running = True  # Estado de la inferencia
        self.mouse_pos = QtCore.QPoint(-1, -1)  # Posición actual del cursor
        self.hovered_box_index = -1  # Índice de la caja que se está haciendo hover
        self.setup_ui()
        self.load_model()
        self.start_timer()

    def eventFilter(self, source, event):
        """Captura los movimientos del ratón"""
        if event.type() == QtCore.QEvent.MouseMove:
            self.mouse_pos = event.pos()
            self.update_hovered_box()
        return super().eventFilter(source, event)

    def update_hovered_box(self):
        """Actualiza la caja sobre la que se está haciendo hover"""
        self.hovered_box_index = -1
        for i, (x1, y1, x2, y2) in enumerate([box for box, _, _ in self.detections]):
            if QtCore.QRect(x1, y1, x2 - x1, y2 - y1).contains(self.mouse_pos):
                self.hovered_box_index = i
                break
        self.update()

    def setup_ui(self):
        """Configuración inicial de ventana transparente y botones"""
        self.setWindowFlags(QtCore.Qt.FramelessWindowHint | QtCore.Qt.WindowStaysOnTopHint)
        self.setAttribute(QtCore.Qt.WA_TranslucentBackground)
        self.setAttribute(QtCore.Qt.WA_NoSystemBackground)
        self.setAttribute(QtCore.Qt.WA_TransparentForMouseEvents, True)
        self.showFullScreen()

        # Panel flotante de botones
        self.control_panel = QtWidgets.QWidget(self)
        self.control_panel.setGeometry(20, 20, 300, 80)
        self.control_panel.setStyleSheet("background-color: transparent;")

        layout = QtWidgets.QHBoxLayout()
        layout.setContentsMargins(10, 10, 10, 10)
        layout.setSpacing(15)

        # Botón cerrar
        self.close_button = QtWidgets.QPushButton("❌ Cerrar")
        self.close_button.setFixedSize(120, 40)
        self.close_button.setStyleSheet("font-size: 16px; background-color: rgba(255,255,255,160); border: none;")
        self.close_button.clicked.connect(self.close)
        layout.addWidget(self.close_button)

        # Botón pausa/reanudar
        self.toggle_button = QtWidgets.QPushButton("⏸️ Pausar")
        self.toggle_button.setFixedSize(140, 40)
        self.toggle_button.setStyleSheet("font-size: 16px; background-color: rgba(255,255,255,160); border: none;")
        self.toggle_button.clicked.connect(self.toggle_detection)
        layout.addWidget(self.toggle_button)

        self.control_panel.setLayout(layout)
        self.control_panel.show()

    def toggle_detection(self):
        """Alterna entre pausa y ejecución del análisis"""
        self.running = not self.running
        self.worker.running = self.running
        self.toggle_button.setText("▶️ Reanudar" if not self.running else "⏸️ Pausar")

    def load_model(self):
        """Carga los pesos del modelo y crea el hilo de inferencia"""
        base_model = efficientnet_b0(weights=EfficientNet_B0_Weights.IMAGENET1K_V1)
        cnn = base_model.features.to(DEVICE)
        mm_head = MultimodalHead(visual_dim=1024, text_dim=768, num_classes=14).to(DEVICE)
        checkpoint = torch.load("multimodal_frcnn_efficientb0.pth", map_location=DEVICE)
        cnn.load_state_dict(checkpoint["cnn_state_dict"])
        mm_head.load_state_dict(checkpoint["mm_head_state_dict"])
        tokenizer = BertTokenizer.from_pretrained("bert-base-multilingual-cased")

        self.thread = QtCore.QThread()
        self.worker = InferenceWorker(cnn, mm_head, tokenizer)
        self.worker.moveToThread(self.thread)
        self.thread.started.connect(self.worker.run)
        self.worker.result_ready.connect(self.on_detections_ready)

    def start_timer(self):
        """Lanza el temporizador que ejecuta detecciones periódicas"""
        self.timer = QtCore.QTimer()
        self.timer.timeout.connect(self.safe_start_thread)
        self.timer.setInterval(1500)  # ms entre capturas
        self.timer.start()

    def safe_start_thread(self):
        """Evita lanzar múltiples hilos simultáneamente"""
        if self.running and not self.thread.isRunning():
            self.thread.start()

    def on_detections_ready(self, detections):
        """Recibe las detecciones y refresca pantalla"""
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

# === PUNTO DE ENTRADA ===
if __name__ == "__main__":
    app = QtWidgets.QApplication(sys.argv)
    overlay = ScreenOverlay()
    sys.exit(app.exec_())