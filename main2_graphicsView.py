import sys
import torch
import numpy as np
import cv2
import mss
import pytesseract
from PyQt6.QtWidgets import (
    QApplication, QGraphicsView, QGraphicsScene, QGraphicsRectItem,
    QGraphicsSimpleTextItem, QPushButton, QFrame, QLabel, QWidget,
    QGraphicsProxyWidget,QGraphicsPolygonItem,QToolTip,QFileDialog
)
from PyQt6.QtGui import QBrush, QPen, QColor, QPainter, QPolygonF
from PyQt6.QtCore import Qt, QRectF, QTimer, QThread, QObject, pyqtSignal, pyqtSlot, QPointF, QPoint
from torchvision.transforms import Compose, Resize, ToTensor
from torchvision.transforms.functional import to_tensor
from PIL import Image
from multimodal_heads import MultimodalFasterRCNN_EfficientB0
from generar_informe_pdf import generar_pdf_informe  # Asume que está en el mismo directorio
from PIL import Image
import datetime


DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
LABELS = {
    0: "Intrusive pop-ups",
    1: "Trick wording",
    2: "Visual interference",
    3: "Preselection",
    4: "Fake Urgency",
    5: "Deceptive offer",
    6: "Obstruction",
    7: "Fake social proof",
    8: "Confirmshaming",
    9: "Forced Action",
    10: "Forced Continuity",
    11: "Hidden Information",
    12: "Hidden costs",
    13: "Disguised ads",
    14: "Comparison prevention"
}


CONFIDENCE_THRESHOLD = 0.5

class InferenceWorker(QObject):
    result_ready = pyqtSignal(list)

    def __init__(self, model):
        super().__init__()
        self.model = model
        self.running = True
        self.informe_data = []  # lista de (PIL image, detecciones)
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
        ocr_data = pytesseract.image_to_data(gray, output_type=pytesseract.Output.DICT, config='--oem 3 --psm 6')

        ocr_regions = [((l, t, l + w, t + h), txt.strip())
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
            self.result_ready.emit(["no_regions"])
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
        self.text = QGraphicsSimpleTextItem(f"{label} ({confidence:.2f})", self)
        self.text.setBrush(QBrush(Qt.GlobalColor.black))
        self.text.setZValue(2)
        self.text.setPos(rect[0] + 5, rect[1] - 20)
        self.text.setVisible(False)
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

class DraggableMenu(QWidget):
    def __init__(self, width, height, parent_view):
        super().__init__()
        self.setFixedSize(width, height)
        self.parent_view = parent_view
        self.dragging = False
        self.offset = QPoint()

    def mousePressEvent(self, event):
        if event.button() == Qt.MouseButton.LeftButton:
            self.dragging = True
            self.offset = event.globalPosition().toPoint() - self.parent_view.menu_proxy.pos().toPoint()

    def mouseMoveEvent(self, event):
        if self.dragging:
            new_x = (event.globalPosition().toPoint() - self.offset).x()
            new_x = max(0, min(new_x, QApplication.primaryScreen().geometry().width() - self.width()))
            self.parent_view.menu_proxy.setPos(new_x, 0)
            self.parent_view.menu_polygon.setPos(new_x, 0)
            self.parent_view.show_button.setGeometry(new_x + 270, 0, 40, 30)

    def mouseReleaseEvent(self, event):
        self.dragging = False

# InferenceWorker y DetectionBox ya definidos arriba...

class OverlayGraphicsView(QGraphicsView):
    def __init__(self):
        super().__init__()
        self.setInteractive(True)
        self.setWindowFlags(Qt.WindowType.FramelessWindowHint | Qt.WindowType.WindowStaysOnTopHint)
        self.setAttribute(Qt.WidgetAttribute.WA_TranslucentBackground)
        self.viewport().setAttribute(Qt.WidgetAttribute.WA_TranslucentBackground)
        self.setStyleSheet("QGraphicsView { background: transparent; }")
        self.setFrameShape(QFrame.Shape.NoFrame)
        self.setAlignment(Qt.AlignmentFlag.AlignLeft | Qt.AlignmentFlag.AlignTop)
        self.setRenderHint(QPainter.RenderHint.Antialiasing)
        self.setViewportUpdateMode(QGraphicsView.ViewportUpdateMode.FullViewportUpdate)

        self.scene = QGraphicsScene(self)
        self.setScene(self.scene)
        self.setSceneRect(QRectF(QApplication.primaryScreen().geometry()))
        self.showFullScreen()

        self.init_border()
        self.init_menu()

        self.boxes = []
        self.running = True
        self.load_model()
        self.start_timer()

    def init_border(self):
        border_pen = QPen(QColor(255, 0, 0), 3)
        border_rect = QGraphicsRectItem(self.sceneRect())
        border_rect.setPen(border_pen)
        border_rect.setBrush(Qt.GlobalColor.transparent)
        border_rect.setZValue(200)
        self.scene.addItem(border_rect)

    # Dentro de init_menu (reemplaza la definición completa)
    def init_menu(self):
        width = 420
        height = 40
        screen_width = QApplication.primaryScreen().geometry().width()
        x_center = (screen_width - width) // 2

        # === Polígono visual del menú (trapezoidal) ===
        self.menu_polygon = QGraphicsPolygonItem()
        polygon = QPolygonF([
            QPointF(0, 0), QPointF(width, 0),
            QPointF(width - 20, height), QPointF(20, height)
        ])
        self.menu_polygon.setPolygon(polygon)
        self.menu_polygon.setBrush(QBrush(QColor(34, 113, 179, 180)))
        self.menu_polygon.setZValue(999)
        self.menu_polygon.setAcceptHoverEvents(True)
        self.menu_polygon.mousePressEvent = lambda event: self.show_menu()
        self.scene.addItem(self.menu_polygon)
        self.menu_polygon.setPos(x_center, 0)

        # === Menú como QWidget transparente ===
        self.menu_widget = DraggableMenu(width, height, self)
        self.menu_widget.setStyleSheet("background-color: transparent;")

        button_style = """
            QPushButton {
                background-color: transparent;
                color: white;
                border: none;
                font-size: 16pt;
                font-weight: bold;
            }
            QToolTip {
                color: white;
                border: none;
                font-size: 12pt;
                }
        """

        # === Botón Ocultar (⬆) ===
        self.toggle_button = QPushButton("⬆", self.menu_widget)
        self.toggle_button.setToolTip("Ocultar menú")
        self.toggle_button.setGeometry(270, 5, 40, 30)
        self.toggle_button.setStyleSheet(button_style)
        self.toggle_button.clicked.connect(self.hide_menu)

        # === Botón Pausar (⏯) ===
        self.pause_button = QPushButton("⏯", self.menu_widget)
        self.pause_button.setToolTip("Pausar/Reanudar la detección")
        self.pause_button.setGeometry(320, 5, 40, 30)
        self.pause_button.setStyleSheet(button_style)
        self.pause_button.clicked.connect(self.toggle_detection)

        # === Botón Informe (📄) ===
        self.report_button = QPushButton("📄", self.menu_widget)
        self.report_button.setToolTip("Generar informe PDF")
        self.report_button.setGeometry(220, 5, 40, 30)
        self.report_button.setStyleSheet(button_style)
        self.report_button.clicked.connect(self.exportar_informe)
        self.report_button.setEnabled(False)  # Desactivado por defecto
        self.report_button.clicked.connect(self.generar_informe)
        
        # === Botón Cerrar (✖) ===
        self.close_button = QPushButton("✖", self.menu_widget)
        self.close_button.setToolTip("Cerrar")
        self.close_button.setGeometry(370, 5, 40, 30)
        self.close_button.setStyleSheet(button_style)
        self.close_button.clicked.connect(QApplication.quit)

        # === Estado del modelo ===
        self.status_label = QLabel("🧠 Pensando...", self.menu_widget)
        self.status_label.setStyleSheet("color: white; font-size: 13pt; font-weight: bold; background-color: transparent; border: none;")
        self.status_label.setAlignment(Qt.AlignmentFlag.AlignCenter)
        self.status_label.setGeometry(10, 5, 250, 30)

        # === Proxy del menú ===
        self.menu_proxy = QGraphicsProxyWidget()
        self.menu_proxy.setWidget(self.menu_widget)
        self.menu_proxy.setZValue(1000)
        self.menu_proxy.setPos(x_center, 0)
        self.scene.addItem(self.menu_proxy)


    # Reemplaza el método hide_menu
    def hide_menu(self):
        self.menu_proxy.widget().hide()
        self.menu_polygon.setPos(self.menu_polygon.pos().x(), -23)  # sobresale ligeramente
        self.menu_polygon.setOpacity(0.4)
        self.menu_polygon.setToolTip("Haz clic para volver a mostrar el menú")


    # Reemplaza el método show_menu
    def show_menu(self):
        self.menu_proxy.widget().show()
        self.menu_polygon.setPos(self.menu_proxy.pos())
        self.menu_polygon.setOpacity(1.0)
        self.menu_polygon.setToolTip("")

    def update_status(self, text):
        self.status_label.setText(text)

    def toggle_detection(self):
        self.running = not self.running
        self.worker.running = self.running
        self.update_status("🛑 Pausado" if not self.running else "🧠 Pensando...")
        if not self.running:
            self.clear_overlay()

    def clear_overlay(self):
        for box in self.boxes:
            self.scene.removeItem(box)
        self.boxes.clear()
        DetectionBox.all_boxes.clear()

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
            self.update_status("🧠 Pensando...")
            self.thread.start()

    def on_detections_ready(self, detections):
        if detections == ["no_regions"]:
            self.update_status("🚫 No se encontraron regiones")
            return
        
        if len(self.lista_detecciones) > 0:
            self.report_button.setEnabled(True)

        for box in self.boxes:
            self.scene.removeItem(box)
        self.boxes.clear()
        DetectionBox.all_boxes.clear()

        # Captura actual de pantalla
        with mss.mss() as sct:
            monitor = sct.monitors[1]
            frame = sct.grab(monitor)
            np_img = np.array(frame)[:, :, :3]
            pil_img = Image.fromarray(np_img)

        # Guardar detecciones para el informe
        self.informe_data.append((pil_img, detections.copy()))

        for priority, ((x1, y1, x2, y2), label, conf) in enumerate(detections[::-1]):
            box = DetectionBox((x1, y1, x2 - x1, y2 - y1), label, conf)
            box.setZValue(priority)
            self.scene.addItem(box)
            self.boxes.append(box)

        self.update_status("✅ Detección realizada")
        self.thread.quit()
        
    def exportar_informe(self):
        if not self.informe_data:
            self.update_status("⚠️ No hay detecciones para exportar")
            return

        options = QFileDialog.Option()
        filepath, _ = QFileDialog.getSaveFileName(
            self,
            "Guardar informe PDF",
            f"informe_darkpatterns_{datetime.datetime.now().strftime('%Y%m%d_%H%M%S')}.pdf",
            "PDF Files (*.pdf)",
            options=options
        )

        if not filepath:
            self.update_status("❌ Generación cancelada")
            return

        self.update_status("📄 Generando informe...")
        generar_pdf_informe(self.informe_data, output_path=filepath)
        self.update_status("✅ Informe guardado")



if __name__ == "__main__":
    app = QApplication(sys.argv)
    overlay = OverlayGraphicsView()
    sys.exit(app.exec())
