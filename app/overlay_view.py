from __future__ import annotations
import datetime
import torch
from PyQt6.QtCore import Qt, QTimer, QThread, QPointF, QRectF, QRect
from PyQt6.QtGui  import QBrush, QColor, QIcon, QPainter, QPen, QPolygonF
from PyQt6.QtWidgets import (
    QMessageBox, QApplication, QGraphicsView, QGraphicsScene, QGraphicsRectItem,
    QGraphicsPolygonItem, QGraphicsProxyWidget, QFrame, QLabel, QPushButton,
    QFileDialog
)

from .constants      import DEVICE, DetectionStatus, LABELS, LABEL_DESCRIPTIONS
from .worker         import InferenceWorker
from .gui_components import DetectionBox, DraggableMenu, CustomTooltip
from utils.pdf_report import generar_pdf_informe
from train.model      import MultimodalFasterRCNN_EfficientB0

# ====== CONSTANTES DE ESTILO Y COLOR PARA CONSISTENCIA VISUAL ======
MENU_COLOR       = QColor(34, 113, 179, 150)
MENU_COLOR_HOVER = QColor(34, 113, 179, 200)
BORDER_COLOR     = QColor(255, 0, 0)
BORDER_WIDTH     = 3
BUTTON_ICON_SIZE = 24
MENU_WIDTH       = 485
MENU_HEIGHT      = 32

class OverlayGraphicsView(QGraphicsView):
    """
    Vista gráfica principal para overlay y controles del sistema dark patterns.
    Diseño consistente, código robusto y preparado para expansión.
    """
    def __init__(self):
        super().__init__()
        self._init_view_properties()
        self._init_scene()

        import qtawesome as qta
        self.qta = qta

        self.informe_data = []
        self.boxes = []
        self.running = False
        self.current_status = None
        self.last_detections = None
        self.tooltip = CustomTooltip(parent=None)

        self.init_menu()
        self.load_model()

    # ---------- Inicialización de propiedades del QGraphicsView ----------
    def _init_view_properties(self):
        self.setInteractive(True)
        self.setWindowFlags(Qt.WindowType.FramelessWindowHint | Qt.WindowType.WindowStaysOnTopHint)
        self.setAttribute(Qt.WidgetAttribute.WA_TranslucentBackground)
        self.viewport().setAttribute(Qt.WidgetAttribute.WA_TranslucentBackground)
        self.setStyleSheet("QGraphicsView { background: transparent; }")
        self.setFrameShape(QFrame.Shape.NoFrame)
        self.setAlignment(Qt.AlignmentFlag.AlignLeft | Qt.AlignmentFlag.AlignTop)
        self.setRenderHint(QPainter.RenderHint.Antialiasing)
        self.setViewportUpdateMode(QGraphicsView.ViewportUpdateMode.SmartViewportUpdate)
        self.setMouseTracking(True)

    # ---------- Inicialización de la escena y fondo ----------
    def _init_scene(self):
        self.scene = QGraphicsScene(self)
        self.setScene(self.scene)
        self.setBackgroundBrush(QBrush(Qt.GlobalColor.transparent))
        self.scene.setBackgroundBrush(QBrush(Qt.GlobalColor.transparent))
        QTimer.singleShot(15, self._show_and_fix_scene)

    def _show_and_fix_scene(self):
        self.showFullScreen()
        screen_geo = QApplication.primaryScreen().geometry()
        self.setSceneRect(QRectF(screen_geo))
        self.scene.setSceneRect(QRectF(screen_geo))
        self.init_border()

    # ---------- Borde rojo de depuración ----------
    def init_border(self):
        rect = QGraphicsRectItem(self.sceneRect())
        rect.setPen(QPen(BORDER_COLOR, BORDER_WIDTH))
        rect.setBrush(Qt.GlobalColor.transparent)
        rect.setZValue(200)
        self.scene.addItem(rect)

    # ---------- Menú superior trapezoidal y controles ----------
    def init_menu(self):
        width, height = MENU_WIDTH, MENU_HEIGHT
        x_center = (QApplication.primaryScreen().geometry().width() - width) // 2
        self._create_menu_polygon(width, height, x_center)
        self._create_menu_widget(width, height, x_center)

    def menu_polygon_hover_enter(self, event):
        self.menu_polygon.setBrush(QBrush(MENU_COLOR_HOVER))

    def menu_polygon_hover_leave(self, event):
        self.menu_polygon.setBrush(QBrush(MENU_COLOR))

    def _create_menu_polygon(self, width, height, x_center):
        polygon = QPolygonF([
            QPointF(0, 0), QPointF(width, 0),
            QPointF(width - 20, height), QPointF(20, height)
        ])
        self.menu_polygon = QGraphicsPolygonItem(polygon)
        self.menu_polygon.setBrush(QBrush(MENU_COLOR))
        self.menu_polygon.setZValue(0)
        self.menu_polygon.setPos(x_center, 0)
        self.menu_polygon.setAcceptHoverEvents(True)
        self.menu_polygon.setAcceptedMouseButtons(Qt.MouseButton.LeftButton)
        self.menu_polygon.hoverEnterEvent = self.menu_polygon_hover_enter
        self.menu_polygon.hoverLeaveEvent = self.menu_polygon_hover_leave
        self.menu_polygon.mousePressEvent = lambda e: self.show_menu()
        self.scene.addItem(self.menu_polygon)

    def _create_menu_widget(self, width, height, x_center):
        self.menu_widget = DraggableMenu(width, height, self)
        self.menu_widget.setStyleSheet("background-color: transparent;")

        # --- Iconos qtawesome ---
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

        # --- Botones ---
        self.report_button = self._create_button(self.menu_widget, self.icon_pdf_disabled, "Generar informe PDF",
                                                 330, button_style, self.exportar_informe)
        self.report_button.setEnabled(False)
        self.report_button.setToolTip("Genera un informe PDF con las detecciones realizadas.")

        self.toggle_button = self._create_button(self.menu_widget, self.qta.icon('fa5s.angle-up', color='white'),
                                                 "Ocultar menú", 365, button_style, self.hide_menu)
        self.toggle_button.setToolTip("Oculta el menú superior. Haz clic en la barra azul para mostrarlo de nuevo.")

        self.pause_button = self._create_button(self.menu_widget, self.icon_play,
                                                "Pausar/Reanudar la detección", 400, button_style, self.toggle_detection)
        self.pause_button.setToolTip("Pausa o reanuda la detección automática de patrones oscuros.")

        self.close_button = self._create_button(self.menu_widget, self.qta.icon('fa5s.times', color='white'),
                                                "Cerrar aplicación", 435, button_style, QApplication.quit)
        self.close_button.setToolTip("Cierra la aplicación.")

        # --- Estado ---
        self.status_label = QLabel(DetectionStatus.PAUSED.value, self.menu_widget)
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

    def _create_button(self, parent, icon, tooltip, x_pos, style, callback):
        btn = QPushButton(parent)
        btn.setIcon(QIcon(icon.pixmap(BUTTON_ICON_SIZE, BUTTON_ICON_SIZE)))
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

    # ----------------- Estado e interacción general -----------------
    def update_status(self, text):
        mensajes_permitidos = [
            DetectionStatus.REPORT_GENERATING.value,
            DetectionStatus.REPORT_READY.value,
            DetectionStatus.REPORT_CANCELLED.value,
        ]
        if not self.running:
            if (text != DetectionStatus.PAUSED.value and text not in mensajes_permitidos):
                return
        if text != self.current_status:
            self.status_label.setText(text)
            self.current_status = text

    def show_detection_tooltip(self, box, _cursor_pos=None):
        # Muestra el tooltip informativo sobre la caja detectada (hover)
        label_id = next((k for k, v in LABELS.items() if v == box.label), None)
        desc = LABEL_DESCRIPTIONS.get(label_id, "Sin descripción disponible.")
        html = f"""
        <b>{box.label}</b><br>
        <span>Confianza: {100 * box.confidence:.0f}%</span>
        <p>{desc}</p>
        """
        box_rect = box.sceneBoundingRect()
        view_pos = self.viewport().mapToGlobal(self.mapFromScene(box_rect.topLeft()))
        prefer_rect = QRect(
            int(view_pos.x()),
            int(view_pos.y()),
            int(box_rect.width()),
            int(box_rect.height())
        )
        self.tooltip.show_tooltip(html, prefer_rect)

    def hide_detection_tooltip(self):
        self.tooltip.hide_tooltip()

    def mouseMoveEvent(self, event):
        pos = self.mapToScene(event.position().toPoint())
        boxes_under = [box for box in self.boxes if box.rect().contains(box.mapFromScene(pos))]
        if boxes_under:
            smallest = min(boxes_under, key=lambda b: b.area())
            for box in self.boxes:
                box.set_hover(box is smallest)
        else:
            for box in self.boxes:
                box.set_hover(False)
        super().mouseMoveEvent(event)

    def toggle_detection(self):
        if self.running:
            self.running = False
            self.worker.running = False
            self.clear_overlay()
            self.update_status(DetectionStatus.PAUSED.value)
        else:
            self.running = True
            self.worker.running = True
            self.update_status(DetectionStatus.THINKING.value)
        icon = self.icon_pause if self.running else self.icon_play
        self.pause_button.setIcon(QIcon(icon.pixmap(BUTTON_ICON_SIZE, BUTTON_ICON_SIZE)))

    def clear_overlay(self):
        for box in self.boxes:
            box.set_hover(False)
            self.scene.removeItem(box)
        self.boxes.clear()
        DetectionBox.all_boxes.clear()
        self.last_detections = None
        self.hide_detection_tooltip()

    # ----------------- Carga del modelo y worker thread -----------------
    def load_model(self):
        self.model = MultimodalFasterRCNN_EfficientB0(num_classes=15).to(DEVICE)
        checkpoint = torch.load("model.pth", map_location=DEVICE)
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
        self.worker_timer.setInterval(350)
        self.worker_timer.timeout.connect(self.worker.run)
        self.worker_timer.start()

    # ----------------- Manejo de resultados -----------------
    def on_detections_ready(self, data):
        min_interval = 100
        max_interval = 2000
        elapsed = data.get('elapsed', 350)
        intervalo_nuevo = int(max(min_interval, min(max_interval, elapsed + 20)))
        try:
            self.worker_timer.setInterval(intervalo_nuevo)
        except Exception as e:
            print(f"Error ajustando intervalo de worker: {e}")

        result = data['result']

        if not self.running or self.current_status == DetectionStatus.PAUSED.value:
            return
        if "no_regions" in result:
            self.enable_report_button()
            self.update_status_wait(DetectionStatus.NO_REGIONS.value)
            self.last_detections = None
            self.clear_overlay()
            return

        pil_img, detecciones = result
        if self.last_detections == detecciones:
            return

        self.last_detections = detecciones
        self.clear_overlay()
        self.informe_data.append((pil_img.copy(), detecciones.copy()))

        # -------- Escalado correcto para overlay de cajas --------
        scale_x = pil_img.size[0] / self.scene.width()
        scale_y = pil_img.size[1] / self.scene.height()

        for priority, ((x1, y1, x2, y2), label, conf, text) in enumerate(detecciones[::-1]):
            x1_corr = x1 / scale_x
            y1_corr = y1 / scale_y
            x2_corr = x2 / scale_x
            y2_corr = y2 / scale_y
            box = DetectionBox((x1_corr, y1_corr, x2_corr - x1_corr, y2_corr - y1_corr), label, conf, view=self)
            box.setZValue(priority)
            self.scene.addItem(box)
            self.boxes.append(box)

        self.enable_report_button()
        self.update_status_wait(DetectionStatus.DETECTED.value)

    # ----------------- Exportación de informe PDF -----------------
    def exportar_informe(self):
        filepath, _ = QFileDialog.getSaveFileName(
            self, "Guardar informe PDF",
            f"informe_darkpatterns_{datetime.datetime.now():%Y%m%d_%H%M%S}.pdf",
            "PDF Files (*.pdf)"
        )
        if not filepath:
            self.update_status_special(DetectionStatus.REPORT_CANCELLED.value)
            return

        self.update_status(DetectionStatus.REPORT_GENERATING.value)
        try:
            generar_pdf_informe(self.informe_data, output_path=filepath)
            self.update_status_special(DetectionStatus.REPORT_READY.value)
        except PermissionError:
            self.update_status_special(DetectionStatus.REPORT_CANCELLED.value)
            QMessageBox.critical(
                self, "Error de permisos",
                "No se pudo guardar el PDF.\n\n"
                "¿El archivo está abierto en otra aplicación?\n"
                "Cierra cualquier visor de PDF y vuelve a intentarlo.\n"
                "Si el problema persiste, guarda en otra carpeta."
            )
        except Exception as e:
            self.update_status_special(DetectionStatus.REPORT_CANCELLED.value)
            QMessageBox.critical(
                self, "Error inesperado",
                f"Ha ocurrido un error al guardar el PDF:\n\n{e}"
            )

    # ----------------- Estados temporizados -----------------
    def update_status_wait(self, status, wait_time=None):
        if status == DetectionStatus.DETECTED.value:
            wait_time = 2000
        elif status == DetectionStatus.NO_REGIONS.value:
            wait_time = 2000
        else:
            if wait_time is None:
                wait_time = 1000
        self.update_status(status)
        QTimer.singleShot(
            wait_time,
            lambda: self.update_status(DetectionStatus.THINKING.value) if self.running else self.update_status(DetectionStatus.PAUSED.value)
        )

    def update_status_special(self, text, delay=None):
        if text == DetectionStatus.REPORT_READY.value:
            delay = 1000
        elif text == DetectionStatus.REPORT_CANCELLED.value:
            delay = 1000
        else:
            if delay is None:
                delay = 2000
        self.update_status(text)
        QTimer.singleShot(
            delay,
            lambda: self.update_status(DetectionStatus.PAUSED.value if not self.running else DetectionStatus.THINKING.value)
        )

    def enable_report_button(self):
        self.report_button.setEnabled(True)
        self.report_button.setIcon(QIcon(self.icon_pdf_enabled.pixmap(BUTTON_ICON_SIZE, BUTTON_ICON_SIZE)))

    def leaveEvent(self, event):
        for box in self.boxes:
            box.set_hover(False)
        self.hide_detection_tooltip()
        super().leaveEvent(event)
