from __future__ import annotations

import datetime
import numpy as np
import torch

from PyQt6.QtCore import (
    Qt, QTimer, QThread, QPointF, QRectF, QRect, QVariantAnimation
)
from PyQt6.QtGui  import (
    QBrush, QColor, QIcon, QPainter, QPen, QPolygonF
)
from PyQt6.QtWidgets import (
    QMessageBox, QApplication, QGraphicsView, QGraphicsScene, QGraphicsRectItem,
    QGraphicsPolygonItem, QGraphicsProxyWidget, QFrame, QLabel, QPushButton,
    QFileDialog
)

from .constants      import *
from .worker         import InferenceWorker
from .gui_components import (
    DetectionBox, DraggableMenu, CustomTooltip, ModeToggle,
)
from utils.pdf_report import generar_pdf_informe
from train.model      import MultimodalFasterRCNN_EfficientB0


class OverlayGraphicsView(QGraphicsView):
    """
    Vista gráfica principal para overlay y controles del sistema dark patterns.
    Dos modos: LIVE (detección continua) y AUDIT (capturas bajo demanda).
    Un único botón de informe que actúa según el modo.
    Toggle real (checkable) colocado fuera del menú poligonal.
    """
    def __init__(self):
        super().__init__()
        self._init_view_properties()
        self._init_scene()

        import qtawesome as qta
        self.qta = qta

        # Estado general
        self.detection_mode = DetectionMode.LIVE
        self.audit_captures = []             # lista de PIL.Image RGB
        self.informe_data   = []             # lista de (PIL.Image, detecciones)
        self.boxes          = []
        self.running        = False
        self.current_status = None
        self.last_detections = None
        self.tooltip        = CustomTooltip(parent=None)

        self.menu_width = MENU_WIDTH

        self.init_menu()
        self.init_mode_toggle()
        self.load_model()

        # Estado inicial
        self._apply_mode_ui()  # Responsivo a modo actual
        self.update_status(DetectionStatus.PAUSED.value)  # Report button disabled por defecto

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

    # ---------- Borde ámbar de feedback visual ----------
    def init_border(self):
        rect = QGraphicsRectItem(self.sceneRect())
        rect.setPen(QPen(BORDER_COLOR, BORDER_WIDTH))
        rect.setBrush(Qt.GlobalColor.transparent)
        rect.setZValue(200)
        self.scene.addItem(rect)
        self.border_rect = rect

    def flash_border(self, duration: int = 400):
        flash_color = QColor(SECONDARY_COLOR).lighter(130)
        anim = QVariantAnimation(
            startValue=BORDER_COLOR, endValue=flash_color,
            duration=duration, loopCount=2
        )
        anim.valueChanged.connect(
            lambda c: self.border_rect.setPen(QPen(c, BORDER_WIDTH))
        )
        anim.finished.connect(
            lambda: self.border_rect.setPen(QPen(BORDER_COLOR, BORDER_WIDTH))
        )
        anim.start()
        self._border_anim = anim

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
        self.menu_widget = DraggableMenu(width, height, self, show_bg=False)

        # --- Iconos qtawesome ---
        self.icon_play        = self.qta.icon('fa5s.play',        color='white')
        self.icon_pause       = self.qta.icon('fa5s.pause',       color='white')
        self.icon_pdf_enabled = self.qta.icon('fa5s.file-pdf',    color='white')
        self.icon_pdf_disabled= self.qta.icon('fa5s.file-pdf',    color='gray')
        self.icon_camera      = self.qta.icon('fa5s.camera',      color='white')

        button_style = """
        QToolTip{background:rgba(0,0,0,220);color:white;border:1px solid white;padding:4px;font-size:9pt;}
        QPushButton{background:transparent;color:white;border:none;font-size:12pt;font-weight:bold;}
        QPushButton:enabled:hover{background:rgba(255,255,255,40);}
        QPushButton:disabled{color:rgba(180,180,180,160);background:rgba(100,100,100,30);}
        """

        # --- Botón Informe (único para ambos modos) ---
        self.report_button = self._create_button(
            self.menu_widget,
            self.icon_pdf_disabled,
            "Generar informe (Live/Auditoría)",
            330,
            button_style,
            self.handle_report
        )
        self.report_button.setEnabled(False)  # Deshabilitado inicialmente

        # --- Botón Captura (solo visible en Auditoría) ---
        self.capture_button = self._create_button(
            self.menu_widget,
            self.icon_camera,
            "Capturar pantalla (Modo Auditoría)",
            300,
            button_style,
            self.capture_audit_screen
        )

        # --- Botón Ocultar Menú ---
        self.toggle_button = self._create_button(
            self.menu_widget,
            self.qta.icon('fa5s.angle-up', color='white'),
            "Ocultar menú",
            365,
            button_style,
            self.hide_menu
        )

        # --- Botón Pausa/Reanuda (solo en Live) ---
        self.pause_button = self._create_button(
            self.menu_widget,
            self.icon_play,
            "Pausar/Reanudar la detección (Live)",
            400,
            button_style,
            self.toggle_detection
        )

        # --- Botón Cerrar con estado "Cerrando..." ---
        self.close_button = self._create_button(
            self.menu_widget,
            self.qta.icon('fa5s.times', color='white'),
            "Cerrar aplicación",
            435,
            button_style,
            self.handle_close
        )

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

    def init_mode_toggle(self):
        """Crea el toggle de modo fuera del menú poligonal."""
        self.mode_widget = ModeToggle()
        self.mode_widget.toggled.connect(self.on_mode_toggled)

        self.mode_proxy = QGraphicsProxyWidget()
        self.mode_proxy.setWidget(self.mode_widget)
        self.mode_proxy.setZValue(1001)

        # Posiciona a la derecha del polígono
        x = self.menu_proxy.pos().x() + self.menu_width + TOGGLE_MARGIN_X
        self.mode_proxy.setPos(x, 2)
        self.scene.addItem(self.mode_proxy)

    def sync_mode_toggle_x(self, new_menu_right_x: float):
        """Sincroniza el toggle para mantenerlo 'a un lado del menú'."""
        x = new_menu_right_x + TOGGLE_MARGIN_X
        self.mode_proxy.setX(x)
        # mantener Y estable (2 px por encima del borde del polígono)
        self.mode_proxy.setY(2)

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
        self.status_label.setText(text)
        self.current_status = text

    def show_detection_tooltip(self, box, _cursor_pos=None):
        label_id = None
        if isinstance(box.label, str):
            label_id = next((k for k, v in LABELS.items() if v == box.label), None)
            label_name = box.label
        else:
            label_id = int(box.label)
            label_name = LABELS.get(label_id, str(box.label))

        desc = LABEL_DESCRIPTIONS.get(label_id, "Sin descripción disponible.")
        html = f"""
        <b>{label_name}</b><br>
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

    # ----- Control de ejecución LIVE -----
    def pause_detection(self):
        self.running = False
        if hasattr(self, "worker"):
            self.worker.running = False
        self.clear_overlay()
        self.update_status(DetectionStatus.PAUSED.value)
        self.pause_button.setIcon(QIcon(self.icon_play.pixmap(BUTTON_ICON_SIZE, BUTTON_ICON_SIZE)))

    def resume_detection(self):
        self.running = True
        if hasattr(self, "worker"):
            self.worker.running = True
        self.update_status(DetectionStatus.THINKING.value)
        self.pause_button.setIcon(QIcon(self.icon_pause.pixmap(BUTTON_ICON_SIZE, BUTTON_ICON_SIZE)))

    def toggle_detection(self):
        if self.detection_mode != DetectionMode.LIVE:
            return
        if self.running:
            self.pause_detection()
        else:
            self.resume_detection()

    def clear_overlay(self):
        for box in self.boxes:
            box.set_hover(False)
            self.scene.removeItem(box)
        self.boxes.clear()
        DetectionBox.all_boxes.clear()
        self.last_detections = None
        self.hide_detection_tooltip()

    # ----- Cambio de modo (por toggle externo) -----
    def on_mode_toggled(self, checked: bool):
        # checked=True => AUDIT, False => LIVE
        new_mode = DetectionMode.AUDIT if checked else DetectionMode.LIVE
        if new_mode == self.detection_mode:
            return
        self.detection_mode = new_mode
        self._apply_mode_ui()

    def _apply_mode_ui(self):
        """Oculta/enseña botones según modo e indica el estado adecuado."""
        audit = (self.detection_mode == DetectionMode.AUDIT)

        # Actualiza el propio widget del toggle
        self.mode_widget.set_mode(audit)

        # Visibilidad de botones
        self.capture_button.setVisible(audit)     # solo auditoría
        self.pause_button.setVisible(not audit)   # solo live

        # Estado textual
        if audit:
            # Entra en auditoría: pausa cualquier loop y limpia overlay
            self.pause_detection()
            self.update_status(DetectionStatus.AUDIT_WAITING.value)
        else:
            # Entra en live: comienza en "pausado"
            self.update_status(DetectionStatus.PAUSED.value)

        # El botón de informe se mantiene deshabilitado hasta tener material
        self.report_button.setEnabled(bool(self.informe_data))
        self.report_button.setIcon(
            QIcon(self.icon_pdf_enabled.pixmap(BUTTON_ICON_SIZE, BUTTON_ICON_SIZE))
            if self.report_button.isEnabled() else
            QIcon(self.icon_pdf_disabled.pixmap(BUTTON_ICON_SIZE, BUTTON_ICON_SIZE))
        )

    # ----- Auditoría: captura bajo demanda y análisis posterior -----
    def capture_audit_screen(self):
        if self.detection_mode != DetectionMode.AUDIT:
            return
        import mss
        from PIL import Image

        self.update_status(DetectionStatus.AUDIT_CAPTURING.value)
        try:
            with mss.mss() as sct:
                monitor = sct.monitors[1]
                raw = sct.grab(monitor)
            frame = np.array(raw)[:, :, :3]
            pil_img = Image.fromarray(frame).convert("RGB")
            self.audit_captures.append(pil_img)
            self.update_status_wait(DetectionStatus.AUDIT_CAPTURED.value)
            # Habilita el informe al menos con una captura
            self.report_button.setEnabled(True)
            self.report_button.setIcon(QIcon(self.icon_pdf_enabled.pixmap(BUTTON_ICON_SIZE, BUTTON_ICON_SIZE)))
            self.flash_border()
        except Exception as e:
            QMessageBox.critical(self, "Error de captura", f"No se pudo capturar la pantalla.\n\n{e}")
            self.update_status(DetectionStatus.AUDIT_WAITING.value)

    def _analyze_audit_captures(self):
        if not self.audit_captures:
            return 0
        processed = 0
        for img in self.audit_captures:
            detections = self.worker._run_detector(img)
            ocr_regions = self.worker._extract_ocr_regions(np.array(img))
            boxes, crops, texts = self.worker._prepare_region_crops(np.array(img), detections, ocr_regions)
            pred_labels, scores = self.worker._classify_regions(crops, texts)
            results = self.worker._build_results(boxes, pred_labels, scores, texts)
            self.informe_data.append((img.copy(), results or []))
            processed += 1
        self.audit_captures.clear()
        return processed

    # ----- Informe (un único botón que actúa según modo) -----
    def handle_report(self):
        if self.detection_mode == DetectionMode.LIVE:
            if not self.informe_data:
                QMessageBox.information(self, "Informe (Live)", "Aún no hay detecciones en runtime para exportar.")
                return
            self._export_report_with_dialog()
        else:
            if not self.audit_captures and not self.informe_data:
                QMessageBox.information(self, "Modo Auditoría", "No hay capturas para analizar.")
                return
            self.update_status(DetectionStatus.REPORT_GENERATING.value)
            processed = self._analyze_audit_captures()
            if processed > 0 or self.informe_data:
                self._export_report_with_dialog()
            else:
                self.update_status(DetectionStatus.AUDIT_WAITING.value)

    def _export_report_with_dialog(self):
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

    # ----------------- Manejo de resultados (LIVE) -----------------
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

        # Activar informe cuando haya material
        self.report_button.setEnabled(True)
        self.report_button.setIcon(QIcon(self.icon_pdf_enabled.pixmap(BUTTON_ICON_SIZE, BUTTON_ICON_SIZE)))

        self.update_status_wait(DetectionStatus.DETECTED.value)

    # ----------------- Estados temporizados -----------------
    def update_status_wait(self, status, wait_time=None):
        if status in (
            DetectionStatus.DETECTED.value,
            DetectionStatus.NO_REGIONS.value,
            DetectionStatus.AUDIT_CAPTURED.value
        ):
            wait_time = 2000
            self.flash_border()
        else:
            if wait_time is None:
                wait_time = 1000
        self.update_status(status)
        QTimer.singleShot(
            wait_time,
            lambda: self.update_status(
                DetectionStatus.THINKING.value if (self.running and self.detection_mode == DetectionMode.LIVE)
                else (DetectionStatus.AUDIT_WAITING.value if self.detection_mode == DetectionMode.AUDIT
                      else DetectionStatus.PAUSED.value)
            )
        )

    def update_status_special(self, text, delay=None):
        if text in (DetectionStatus.REPORT_READY.value, DetectionStatus.REPORT_CANCELLED.value):
            delay = 1000 if delay is None else delay
        else:
            delay = 2000 if delay is None else delay
        self.update_status(text)
        QTimer.singleShot(
            delay,
            lambda: self.update_status(
                DetectionStatus.THINKING.value if (self.running and self.detection_mode == DetectionMode.LIVE)
                else (DetectionStatus.AUDIT_WAITING.value if self.detection_mode == DetectionMode.AUDIT
                      else DetectionStatus.PAUSED.value)
            )
        )

    def handle_close(self):
        self.update_status(DetectionStatus.CLOSING.value)
        QTimer.singleShot(350, QApplication.quit)

    def leaveEvent(self, event):
        for box in self.boxes:
            box.set_hover(False)
        self.hide_detection_tooltip()
        super().leaveEvent(event)
