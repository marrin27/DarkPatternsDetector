import sys
import torch
import numpy as np
import cv2
import mss
import pytesseract
from PyQt6.QtWidgets import (
    QApplication, QGraphicsView, QGraphicsScene, QGraphicsRectItem,
    QGraphicsSimpleTextItem, QPushButton, QFrame, QLabel, QWidget,
    QGraphicsProxyWidget,QGraphicsPolygonItem,QToolTip,QFileDialog, QGraphicsOpacityEffect
)
from PyQt6.QtGui import QIcon,QBrush, QPen, QColor, QPainter, QPolygonF
from PyQt6.QtCore import Qt, QRectF, QTimer, QThread, QObject, pyqtSignal, pyqtSlot, QPointF, QPoint,QEvent
from torchvision.transforms import Compose, Resize, ToTensor
from torchvision.transforms.functional import to_tensor
from PIL import Image
from train.model import MultimodalFasterRCNN_EfficientB0
from utils.pdf_report import generar_pdf_informe  # Asume que está en el mismo directorio
from PIL import Image
import datetime
from enum import Enum

import os
os.environ["TRANSFORMERS_NO_TF"] = "1"    # evita que intente cargar TensorFlow
os.environ["TRANSFORMERS_NO_FLAX"] = "1"  # evita que intente cargar JAX/Flax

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
            return  # simplemente se salta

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
            detections.append((box, label_name, score.item(),text))
            
        if not detections:
            self.result_ready.emit(["no_regions"])
            return
        self.result_ready.emit((pil_img, detections))  #1

class DetectionStatus(Enum):
    THINKING = "🧠 Pensando..."
    PAUSED = "🛑 Pausado"
    NO_REGIONS = "🚫 No se encontraron regiones"
    DETECTED = "✅ Detección realizada"
    REPORT_GENERATING = "📄 Generando informe..."
    REPORT_READY = "✅ Informe generado"
    REPORT_CANCELLED = "❌ Generación cancelada"

class DetectionBox(QGraphicsRectItem):
    all_boxes = []

    def __init__(self, rect, label, confidence):
        super().__init__(QRectF(*rect))
        self.setAcceptHoverEvents(True)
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
    def __init__(self, width, height, view_reference):
        super().__init__()
        self.setFixedSize(width, height)
        self.dragging = False
        self.offset = QPoint()
        self.view = view_reference  # referencia directa al OverlayGraphicsView

    def mousePressEvent(self, event):
        if event.button() == Qt.MouseButton.LeftButton:
            self.dragging = True
            self.offset = event.globalPosition().toPoint() - self.view.menu_proxy.pos().toPoint()

    def mouseMoveEvent(self, event):
        if self.dragging:
            new_x = (event.globalPosition().toPoint() - self.offset).x()
            new_x = max(0, min(new_x, QApplication.primaryScreen().geometry().width() - self.width()))
            self.view.menu_proxy.setPos(new_x, 0)
            self.view.menu_polygon.setPos(new_x, 0)

    def mouseReleaseEvent(self, event):
        self.dragging = False
        
    def enterEvent(self, event):
        self.view.menu_polygon.setBrush(QBrush(QColor(34, 113, 179, 200)))  # más opaco
        super().enterEvent(event)

    def leaveEvent(self, event):
        self.view.menu_polygon.setBrush(QBrush(QColor(34, 113, 179, 150)))  # menos opaco
        super().leaveEvent(event)


class OverlayGraphicsView(QGraphicsView):

    def __init__(self):
        super().__init__()
        self._init_view_properties()
        self._init_scene()

        import qtawesome as qta
        self.qta = qta

        self.informe_data = []
        self.boxes = []
        self.running = True
        self.current_status = None

        self.init_border()
        self.init_menu()
        self.load_model()

    def _init_view_properties(self):
        self.setInteractive(True)
        self.setWindowFlags(Qt.WindowType.FramelessWindowHint | Qt.WindowType.WindowStaysOnTopHint)
        self.setAttribute(Qt.WidgetAttribute.WA_TranslucentBackground)
        self.viewport().setAttribute(Qt.WidgetAttribute.WA_TranslucentBackground)
        self.setStyleSheet("QGraphicsView { background: transparent; }")
        self.setFrameShape(QFrame.Shape.NoFrame)
        self.setAlignment(Qt.AlignmentFlag.AlignLeft | Qt.AlignmentFlag.AlignTop)
        self.setRenderHint(QPainter.RenderHint.Antialiasing)
        self.setViewportUpdateMode(QGraphicsView.ViewportUpdateMode.FullViewportUpdate)
        self.setMouseTracking(True)  # <--- NECESARIO para que hover funcione en polígonos

    def _init_scene(self):
        self.scene = QGraphicsScene(self)
        self.setScene(self.scene)
        self.setSceneRect(QRectF(QApplication.primaryScreen().geometry()))
        self.showFullScreen()

    def init_border(self):
        rect = QGraphicsRectItem(self.sceneRect())
        rect.setPen(QPen(QColor(255, 0, 0), 3))
        rect.setBrush(Qt.GlobalColor.transparent)
        rect.setZValue(200)
        self.scene.addItem(rect)

    def init_menu(self):
        width, height = 485, 32
        x_center = (QApplication.primaryScreen().geometry().width() - width) // 2
        self._create_menu_polygon(width, height, x_center)
        self._create_menu_widget(width, height, x_center)

    def menu_polygon_hover_enter(self, event):
        self.menu_polygon.setBrush(QBrush(QColor(34, 113, 179, 200)))  # Más opaco

    def menu_polygon_hover_leave(self, event):
        self.menu_polygon.setBrush(QBrush(QColor(34, 113, 179, 150)))
    
    def _create_menu_polygon(self, width, height, x_center):
        polygon = QPolygonF([
            QPointF(0, 0), QPointF(width, 0),
            QPointF(width - 20, height), QPointF(20, height)
        ])
        self.menu_polygon = QGraphicsPolygonItem(polygon)
        self.menu_polygon.setBrush(QBrush(QColor(34, 113, 179, 150)))
        self.menu_polygon.setZValue(0)
        self.menu_polygon.setPos(x_center, 0)
        self.menu_polygon.setAcceptHoverEvents(True)
        self.menu_polygon.setAcceptedMouseButtons(Qt.MouseButton.LeftButton)
        self.menu_polygon.hoverEnterEvent = self.menu_polygon_hover_enter
        self.menu_polygon.hoverLeaveEvent = self.menu_polygon_hover_leave
        self.menu_polygon.mousePressEvent = lambda e: self.show_menu()
        self.scene.addItem(self.menu_polygon)

    def _create_menu_widget(self, width, height, x_center):
        self.menu_widget = DraggableMenu(width, height, self)  # ← le pasas `self` como referencia
        self.menu_widget.setStyleSheet("background-color: transparent;")

        self.icon_play = self.qta.icon('fa5s.play', color='white')
        self.icon_pause = self.qta.icon('fa5s.pause', color='white')
        self.icon_pdf_enabled = self.qta.icon('fa5s.file-pdf', color='white')
        self.icon_pdf_disabled = self.qta.icon('fa5s.file-pdf', color='gray')

        button_style = """
                QToolTip {
            background-color: rgba(0, 0, 0, 220);
            color: white;
            border: 1px solid white;
            padding: 4px;
            font-size: 9pt;
        }

            QPushButton {
                background-color: transparent;
                color: white;
                border: none;
                font-size: 12pt;
                font-weight: bold;
            }
            QPushButton:enabled:hover {
                background-color: rgba(255, 255, 255, 40);
            }
            QPushButton:disabled {
                color: rgba(180, 180, 180, 160);
                background-color: rgba(100, 100, 100, 30);
            }
        """
        self.report_button = self._create_button(self.menu_widget,self.icon_pdf_disabled,"Generar informe PDF",330,button_style,self.exportar_informe)
        self.report_button.setEnabled(False)
        self.toggle_button = self._create_button(self.menu_widget, self.qta.icon('fa5s.angle-up', color='white'), "Ocultar menú", 365, button_style, self.hide_menu)
        self.pause_button = self._create_button(self.menu_widget, self.icon_pause, "Pausar/Reanudar la detección", 400, button_style, self.toggle_detection)
        self.close_button = self._create_button(self.menu_widget, self.qta.icon('fa5s.times', color='white'), "Cerrar aplicación", 435, button_style, QApplication.quit)

        self.status_label = QLabel(DetectionStatus.THINKING.value, self.menu_widget)
        self.status_label.setGeometry(10, 4, 310, 24)
        self.status_label.setAlignment(Qt.AlignmentFlag.AlignCenter)
        self.status_label.setStyleSheet("color: white; font-size: 13pt; font-weight: bold; background-color: transparent; border: none;")

        self.menu_proxy = QGraphicsProxyWidget()
        self.menu_proxy.setWidget(self.menu_widget)
        self.menu_proxy.setZValue(1000)
        self.menu_proxy.setPos(x_center, 0)
        self.scene.addItem(self.menu_proxy)

    def _create_button(self, parent, icon, tooltip, x_pos, style, callback):
        btn = QPushButton(parent)
        btn.setIcon(QIcon(icon.pixmap(24, 24)))
        btn.setToolTip(tooltip)
        btn.setGeometry(x_pos, 4, 30, 24)
        btn.setStyleSheet(style)
        btn.clicked.connect(callback)
        return btn

    def hide_menu(self):
        self.menu_proxy.widget().hide()
        self.menu_polygon.setPos(self.menu_polygon.pos().x(), -20)
        self.menu_polygon.setToolTip("Haz clic para volver a mostrar el menú")
        
    def show_menu(self):
        self.menu_proxy.widget().show()
        self.menu_polygon.setZValue(0)
        self.menu_polygon.setPos(self.menu_proxy.pos())
        self.menu_polygon.setToolTip("")

    def update_status(self, text):
        if text == DetectionStatus.THINKING.value and not self.running:
            return
        if text != self.current_status:
            self.status_label.setText(text)
            self.current_status = text

    def toggle_detection(self):
        self.running = not self.running
        self.worker.running = self.running
        icon = self.icon_pause if self.running else self.icon_play
        self.pause_button.setIcon(QIcon(icon.pixmap(24, 24)))
        self.update_status(DetectionStatus.THINKING.value if self.running else DetectionStatus.PAUSED.value)
        if not self.running:
            self.clear_overlay()

    def clear_overlay(self):
        for box in self.boxes:
            self.scene.removeItem(box)
        self.boxes.clear()
        DetectionBox.all_boxes.clear()

    def load_model(self):
        self.model = MultimodalFasterRCNN_EfficientB0(num_classes=15).to(DEVICE)
        checkpoint = torch.load("multimodal_frcnn_efficientb0_full.pth", map_location=DEVICE)
        self.model.load_state_dict(checkpoint)
        self.model.eval()

        self.thread = QThread()
        self.worker = InferenceWorker(self.model)
        self.worker.moveToThread(self.thread)
        self.thread.started.connect(self.worker_loop)
        self.worker.result_ready.connect(self.on_detections_ready)
        self.thread.start()

    def worker_loop(self):
        self.worker_timer = QTimer()
        self.worker_timer.setInterval(2000)
        self.worker_timer.timeout.connect(self.worker.run)
        self.worker_timer.start()

    def on_detections_ready(self, result):
        if "no_regions" in result:
            self.enable_report_button()
            self.update_status_wait(DetectionStatus.NO_REGIONS.value)
            return
        
        if not self.running or self.current_status == DetectionStatus.PAUSED.value:
            return

        pil_img, detecciones = result
        self.clear_overlay()
        self.informe_data.append((pil_img.copy(), detecciones.copy()))

        for priority, ((x1, y1, x2, y2), label, conf, text) in enumerate(detecciones[::-1]):
            box = DetectionBox((x1, y1, x2 - x1, y2 - y1), label, conf)
            box.setZValue(priority)
            self.scene.addItem(box)
            self.boxes.append(box)

        self.enable_report_button()
        self.update_status_wait(DetectionStatus.DETECTED.value)


    def exportar_informe(self):
        was_running = self.running
        if was_running:
            self.toggle_detection()

        filepath, _ = QFileDialog.getSaveFileName(
            self,
            "Guardar informe PDF",
            f"informe_darkpatterns_{datetime.datetime.now().strftime('%Y%m%d_%H%M%S')}.pdf",
            "PDF Files (*.pdf)"
        )
        if not filepath:
            self.update_status_wait(DetectionStatus. REPORT_CANCELLED.value)
            return

        self.update_status(DetectionStatus.REPORT_GENERATING.value)
        generar_pdf_informe(self.informe_data, output_path=filepath)
        self.update_status_wait(DetectionStatus.REPORT_READY.value)

    def update_status_wait(self, status, wait_time=1800):
        self.update_status(status)
        QTimer.singleShot(wait_time, lambda: self.update_status(DetectionStatus.THINKING.value) if self.running else None)
        
    def enable_report_button(self):
        self.report_button.setEnabled(True)
        self.report_button.setIcon(QIcon(self.icon_pdf_enabled.pixmap(24, 24)))
if __name__ == "__main__":
    app = QApplication(sys.argv)
    overlay = OverlayGraphicsView()
    sys.exit(app.exec())