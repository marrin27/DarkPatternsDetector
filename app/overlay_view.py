"""
overlay_view.py
Overlay transparente a pantalla completa que recibe las detecciones del InferenceWorker.
Copiado casi **tal-cual** del archivo monolítico original; sólo se añaden/ajustan
imports para que funcione dentro de la nueva estructura de paquetes.
"""

from __future__ import annotations

# --- librerías estándar / terceros -------------------------------------------------
import datetime
from pathlib import Path
import torch                                 # mismo comportamiento que antes

from PyQt6.QtCore import (Qt, QTimer, QThread, QPointF, QRectF)
from PyQt6.QtGui  import (QBrush, QColor, QIcon, QPainter, QPen, QPolygonF)
from PyQt6.QtWidgets import (
    QApplication, QGraphicsView, QGraphicsScene, QGraphicsRectItem,
    QGraphicsPolygonItem, QGraphicsProxyWidget, QFrame, QLabel, QPushButton,
    QFileDialog
)

# --- módulos propios (NO tocar estos imports; los pediste tal como siguen) ---------
from .constants      import DEVICE, DetectionStatus
from .worker         import InferenceWorker
from .gui_components import DetectionBox, DraggableMenu
from utils.pdf_report import generar_pdf_informe
from train.model      import MultimodalFasterRCNN_EfficientB0


class OverlayGraphicsView(QGraphicsView):

    def __init__(self):
        super().__init__()
        self._init_view_properties()
        self._init_scene()

        import qtawesome as qta
        self.qta = qta                       # iconos FontAwesome listos

        self.informe_data = []
        self.boxes = []
        self.running = True
        self.current_status = None

        self.init_border()
        self.init_menu()
        self.load_model()

    # ---------- Configuración inicial de la ventana ----------
    def _init_view_properties(self):
        self.setInteractive(True)
        self.setWindowFlags(Qt.WindowType.FramelessWindowHint |
                            Qt.WindowType.WindowStaysOnTopHint)
        self.setAttribute(Qt.WidgetAttribute.WA_TranslucentBackground)
        self.viewport().setAttribute(Qt.WidgetAttribute.WA_TranslucentBackground)
        self.setStyleSheet("QGraphicsView { background: transparent; }")
        self.setFrameShape(QFrame.Shape.NoFrame)
        self.setAlignment(Qt.AlignmentFlag.AlignLeft | Qt.AlignmentFlag.AlignTop)
        self.setRenderHint(QPainter.RenderHint.Antialiasing)
        self.setViewportUpdateMode(QGraphicsView.ViewportUpdateMode.FullViewportUpdate)
        self.setMouseTracking(True)  # necesario para hover en polígonos

    def _init_scene(self):
        self.scene = QGraphicsScene(self)
        self.setScene(self.scene)
        self.setSceneRect(QRectF(QApplication.primaryScreen().geometry()))
        self.showFullScreen()

    # ---------- Borde exterior ----------
    def init_border(self):
        rect = QGraphicsRectItem(self.sceneRect())
        rect.setPen(QPen(QColor(255, 0, 0), 3))
        rect.setBrush(Qt.GlobalColor.transparent)
        rect.setZValue(200)
        self.scene.addItem(rect)

    # ---------- Menú superior ----------
    def init_menu(self):
        width, height = 485, 32
        x_center = (QApplication.primaryScreen().geometry().width() - width) // 2
        self._create_menu_polygon(width, height, x_center)
        self._create_menu_widget(width, height, x_center)

    # Eventos de hover del polígono-pestaña
    def menu_polygon_hover_enter(self, event):
        self.menu_polygon.setBrush(QBrush(QColor(34, 113, 179, 200)))

    def menu_polygon_hover_leave(self, event):
        self.menu_polygon.setBrush(QBrush(QColor(34, 113, 179, 150)))

    # Polígono “pestaña” del menú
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

    # Widget real del menú
    def _create_menu_widget(self, width, height, x_center):
        self.menu_widget = DraggableMenu(width, height, self)
        self.menu_widget.setStyleSheet("background-color: transparent;")

        self.icon_play        = self.qta.icon('fa5s.play',        color='white')
        self.icon_pause       = self.qta.icon('fa5s.pause',       color='white')
        self.icon_pdf_enabled = self.qta.icon('fa5s.file-pdf',    color='white')
        self.icon_pdf_disabled= self.qta.icon('fa5s.file-pdf',    color='gray')

        button_style = """
        QToolTip{background:rgba(0,0,0,220);color:white;border:1px solid white;padding:4px;font-size:9pt;}
        QPushButton{background:transparent;color:white;border:none;font-size:12pt;font-weight:bold;}
        QPushButton:enabled:hover{background:rgba(255,255,255,40);}
        QPushButton:disabled{color:rgba(180,180,180,160);background:rgba(100,100,100,30);}
        """

        self.report_button = self._create_button(
            self.menu_widget, self.icon_pdf_disabled, "Generar informe PDF",
            330, button_style, self.exportar_informe
        )
        self.report_button.setEnabled(False)

        self.toggle_button = self._create_button(
            self.menu_widget, self.qta.icon('fa5s.angle-up', color='white'),
            "Ocultar menú", 365, button_style, self.hide_menu
        )
        self.pause_button = self._create_button(
            self.menu_widget, self.icon_pause,
            "Pausar/Reanudar la detección", 400, button_style, self.toggle_detection
        )
        self.close_button = self._create_button(
            self.menu_widget, self.qta.icon('fa5s.times', color='white'),
            "Cerrar aplicación", 435, button_style, QApplication.quit
        )

        self.status_label = QLabel(DetectionStatus.THINKING.value, self.menu_widget)
        self.status_label.setGeometry(10, 4, 310, 24)
        self.status_label.setAlignment(Qt.AlignmentFlag.AlignCenter)
        self.status_label.setStyleSheet(
            "color:white;font-size:13pt;font-weight:bold;background:transparent;border:none;"
        )

        self.menu_proxy = QGraphicsProxyWidget()
        self.menu_proxy.setWidget(self.menu_widget)
        self.menu_proxy.setZValue(1000)
        self.menu_proxy.setPos(x_center, 0)
        self.scene.addItem(self.menu_proxy)

    # Helper para crear botones
    def _create_button(self, parent, icon, tooltip, x_pos, style, callback):
        btn = QPushButton(parent)
        btn.setIcon(QIcon(icon.pixmap(24, 24)))
        btn.setToolTip(tooltip)
        btn.setGeometry(x_pos, 4, 30, 24)
        btn.setStyleSheet(style)
        btn.clicked.connect(callback)
        return btn

    # ---------- Mostrar / ocultar menú ----------
    def hide_menu(self):
        self.menu_proxy.widget().hide()
        self.menu_polygon.setPos(self.menu_polygon.pos().x(), -20)
        self.menu_polygon.setToolTip("Haz clic para volver a mostrar el menú")

    def show_menu(self):
        self.menu_proxy.widget().show()
        self.menu_polygon.setZValue(0)
        self.menu_polygon.setPos(self.menu_proxy.pos())
        self.menu_polygon.setToolTip("")

    # ---------- Estado ----------
    def update_status(self, text):
        if text == DetectionStatus.THINKING.value and not self.running:
            return
        if text != self.current_status:
            self.status_label.setText(text)
            self.current_status = text

    # ---------- Detección on/off ----------
    def toggle_detection(self):
        self.running = not self.running
        self.worker.running = self.running
        icon = self.icon_pause if self.running else self.icon_play
        self.pause_button.setIcon(QIcon(icon.pixmap(24, 24)))
        self.update_status(
            DetectionStatus.THINKING.value if self.running else DetectionStatus.PAUSED.value
        )
        if not self.running:
            self.clear_overlay()

    # ---------- Limpia overlay ----------
    def clear_overlay(self):
        for box in self.boxes:
            self.scene.removeItem(box)
        self.boxes.clear()
        DetectionBox.all_boxes.clear()

    # ---------- Carga de modelo y worker (sin cambios lógicos) ----------
    def load_model(self):
        self.model = MultimodalFasterRCNN_EfficientB0(num_classes=15).to(DEVICE)
        ckpt = Path("model.pth")
        self.model.load_state_dict(torch.load(ckpt, map_location=DEVICE))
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

    # ---------- Callback de resultados ----------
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

    # ---------- Exportar PDF ----------
    def exportar_informe(self):
        was_running = self.running
        if was_running:
            self.toggle_detection()

        filepath, _ = QFileDialog.getSaveFileName(
            self, "Guardar informe PDF",
            f"informe_darkpatterns_{datetime.datetime.now():%Y%m%d_%H%M%S}.pdf",
            "PDF Files (*.pdf)"
        )
        if not filepath:
            self.update_status_wait(DetectionStatus.REPORT_CANCELLED.value)
            return

        self.update_status(DetectionStatus.REPORT_GENERATING.value)
        generar_pdf_informe(self.informe_data, output_path=filepath)
        self.update_status_wait(DetectionStatus.REPORT_READY.value)

    # ---------- Helpers de estado ----------
    def update_status_wait(self, status, wait_time=1800):
        self.update_status(status)
        QTimer.singleShot(
            wait_time,
            lambda: self.update_status(DetectionStatus.THINKING.value) if self.running else None
        )

    def enable_report_button(self):
        self.report_button.setEnabled(True)
        self.report_button.setIcon(QIcon(self.icon_pdf_enabled.pixmap(24, 24)))
