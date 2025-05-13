import sys
import torch
import numpy as np
import cv2
import mss
import pytesseract
from PyQt6.QtWidgets import QApplication, QGraphicsView, QGraphicsScene, QGraphicsRectItem, QGraphicsSimpleTextItem, QPushButton, QFrame
from PyQt6.QtGui import QBrush, QPen, QColor, QPainter
from PyQt6.QtCore import Qt, QRectF, QTimer, QThread, QObject, pyqtSignal, pyqtSlot
from torchvision.transforms import Compose, Resize, ToTensor
from torchvision.transforms.functional import to_tensor
from PIL import Image
from train_multimodal_detector_alt import MultimodalFasterRCNN_EfficientB0

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
LABELS = {
    0: "Pop-up", 1: "Confusing", 2: "Color Trick", 3: "Prechecked",
    4: "Fake Urgency", 5: "Sneaky", 6: "Hard Exit", 7: "Fake Popularity",
    8: "Confirmshaming", 9: "Forced Action", 10: "Attention", 11: "Hidden Info",
    12: "Other"
}
CONFIDENCE_THRESHOLD = 0.5

class InferenceWorker(QObject):
    """
    Clase que realiza la inferencia del modelo en un hilo separado.
    """
    result_ready = pyqtSignal(list)

    def __init__(self, model):
        """
        Inicializa el trabajador de inferencia con el modelo y las transformaciones necesarias.
        """
        super().__init__()
        self.model = model
        self.running = True
        self.crop_transform = Compose([Resize((224, 224)), ToTensor()])

    @pyqtSlot()
    def run(self):
        """
        Método principal que realiza la detección en tiempo real.
        Captura la pantalla, procesa la imagen, ejecuta OCR y realiza inferencia con el modelo.
        """
        if not self.running:
            return

        print("\n🔁 Nueva ronda de detección:")

        # Captura de pantalla
        with mss.mss() as sct:
            monitor = sct.monitors[1]
            screenshot = sct.grab(monitor)
            frame = np.array(screenshot)[:, :, :3]
            pil_img = Image.fromarray(frame).convert("RGB")
            image_tensor = to_tensor(pil_img).to(DEVICE)

        # Convertir a escala de grises para OCR
        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)

        # Ejecutar OCR sobre la imagen
        custom_oem_psm = r'--oem 3 --psm 6'
        ocr_data = pytesseract.image_to_data(gray, output_type=pytesseract.Output.DICT, config=custom_oem_psm)

        # Extraer regiones de texto detectadas por OCR
        ocr_regions = [((l, t, l+w, t+h), txt.strip())
                       for l, t, w, h, txt in zip(ocr_data["left"], ocr_data["top"],
                                                 ocr_data["width"], ocr_data["height"],
                                                 ocr_data["text"])
                       if txt.strip()]

        # Inferencia del modelo
        with torch.no_grad():
            detections = self.model.detector([image_tensor])[0]

        # Procesar las detecciones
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

        # Inferencia multimodal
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

class DetectionBox(QGraphicsRectItem):
    """
    Clase que representa una caja de detección en la superposición gráfica.
    """
    all_boxes = []

    def __init__(self, rect, label, confidence):
        """
        Inicializa una caja de detección con su posición, etiqueta y confianza.
        """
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
        """
        Evento que se activa al pasar el cursor sobre una caja.
        Resalta la caja más pequeña que contiene el cursor.
        """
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
        """
        Evento que se activa al salir el cursor de una caja.
        Restaura el estilo de las cajas.
        """
        for box in DetectionBox.all_boxes:
            box.setBrush(QBrush(QColor(255, 224, 178, 50)))
            box.setPen(box.default_pen)
        self.text.setVisible(False)
        super().hoverLeaveEvent(event)

class OverlayGraphicsView(QGraphicsView):
    """
    Clase principal que gestiona la superposición gráfica y la interacción del usuario.
    """
    def __init__(self):
        """
        Inicializa la vista gráfica, los botones y el modelo.
        """
        super().__init__()
        self.setWindowFlags(Qt.WindowType.FramelessWindowHint | Qt.WindowType.WindowStaysOnTopHint)
        self.setAttribute(Qt.WidgetAttribute.WA_TranslucentBackground)
        self.viewport().setAttribute(Qt.WidgetAttribute.WA_TranslucentBackground)
        self.viewport().setStyleSheet("background: transparent;")
        self.setStyleSheet("QGraphicsView { background: transparent; } QPushButton { background-color: transparent; font-size: 16px; border: none; }")

        self.setFrameShape(QFrame.Shape.NoFrame)
        self.setAlignment(Qt.AlignmentFlag.AlignLeft | Qt.AlignmentFlag.AlignTop)
        self.setHorizontalScrollBarPolicy(Qt.ScrollBarPolicy.ScrollBarAlwaysOff)
        self.setVerticalScrollBarPolicy(Qt.ScrollBarPolicy.ScrollBarAlwaysOff)
        self.setMouseTracking(True)
        self.setRenderHint(QPainter.RenderHint.Antialiasing)
        self.setViewportUpdateMode(QGraphicsView.ViewportUpdateMode.FullViewportUpdate)

        scene = QGraphicsScene(self)
        self.setScene(scene)
        self.setSceneRect(QRectF(QApplication.primaryScreen().geometry()))
        self.showFullScreen()

        border_pen = QPen(QColor(255, 0, 0), 3)
        border_rect = QGraphicsRectItem(self.sceneRect())
        border_rect.setPen(border_pen)
        border_rect.setBrush(Qt.GlobalColor.transparent)
        border_rect.setZValue(200)
        scene.addItem(border_rect)

        self.pause_button = QPushButton("⏸️ Pausar")
        self.pause_button.setFixedSize(140, 40)
        self.pause_button.clicked.connect(self.toggle_detection)
        scene.addWidget(self.pause_button).setZValue(100)
        self.pause_button.move(30, 30)

        self.close_button = QPushButton("❌ Cerrar")
        self.close_button.setFixedSize(140, 40)
        self.close_button.clicked.connect(QApplication.quit)
        scene.addWidget(self.close_button).setZValue(100)
        self.close_button.move(180, 30)

        self.boxes = []
        self.running = True
        self.load_model()
        self.start_timer()

    def toggle_detection(self):
        """
        Pausa o reanuda la detección en tiempo real.
        """
        self.running = not self.running
        self.worker.running = self.running
        self.pause_button.setText("▶️ Reanudar" if not self.running else "⏸️ Pausar")

        if not self.running:
            self.clear_overlay()

    def clear_overlay(self):
        """
        Limpia todas las cajas de detección de la superposición.
        """
        for box in self.boxes:
            self.scene().removeItem(box)
        self.boxes.clear()
        DetectionBox.all_boxes.clear()


    def load_model(self):
        """
        Carga el modelo de detección y configura el hilo de inferencia.
        """
        self.model = MultimodalFasterRCNN_EfficientB0(num_classes=13).to(DEVICE)
        self.model.load_state_dict(torch.load("multimodal_frcnn_efficientb0_full.pth", map_location=DEVICE))
        self.model.eval()

        self.thread = QThread()
        self.worker = InferenceWorker(self.model)
        self.worker.moveToThread(self.thread)
        self.thread.started.connect(self.worker.run)
        self.worker.result_ready.connect(self.on_detections_ready)

    def start_timer(self):
        """
        Inicia un temporizador para ejecutar la detección periódicamente.
        """
        self.timer = QTimer()
        self.timer.timeout.connect(self.safe_start_thread)
        self.timer.setInterval(2000)
        self.timer.start()

    def safe_start_thread(self):
        """
        Inicia el hilo de inferencia de manera segura si no está en ejecución.
        """
        if self.running and not self.thread.isRunning():
            self.thread.start()

    def on_detections_ready(self, detections):
        """
        Maneja las detecciones recibidas del hilo de inferencia.
        Actualiza la superposición gráfica con las nuevas cajas.
        """
        for box in self.boxes:
            self.scene().removeItem(box)
        self.boxes.clear()
        DetectionBox.all_boxes.clear()

        for priority, ((x1, y1, x2, y2), label, conf) in enumerate(detections[::-1]):
            box = DetectionBox((x1, y1, x2 - x1, y2 - y1), label, conf)
            box.setZValue(priority)
            self.scene().addItem(box)
            self.boxes.append(box)

        self.thread.quit()

if __name__ == "__main__":
    """
    Punto de entrada principal de la aplicación.
    """
    app = QApplication(sys.argv)
    overlay = OverlayGraphicsView()
    sys.exit(app.exec())
