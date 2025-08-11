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

from .constants      import *  # DetectionStatus, DetectionMode, colors, MENU_* consts, DEVICE, etc.
from .worker         import InferenceWorker
from .gui_components import DetectionBox, DraggableMenu, CustomTooltip
from .report_worker  import ReportWorker     # worker externo: genera el PDF en segundo plano
from .analysis_worker import AnalysisWorker  # worker externo: analiza capturas (AUDIT) en segundo plano
from train.model      import MultimodalFasterRCNN_EfficientB0


class OverlayGraphicsView(QGraphicsView):
    """
    Vista principal del overlay y su menú.

    - LIVE: detección continua (runtime). Botón 'Pausar/Reanudar' en slot X=400.
    - AUDIT: capturas bajo demanda. Botón 'Capturar' en el MISMO slot X=400.
    - Informe: análisis (si hay capturas) y generación de PDF en hilos separados.
    - Botón de modo (ámbar) dentro del menú, a la izquierda; cambia icono/tooltip.

    Regla: si se inició LIVE al menos una vez o se hizo una captura en AUDIT,
           el cambio de modo queda bloqueado hasta cerrar la ejecución.
    """

    def __init__(self):
        super().__init__()
        self._init_view_properties()
        self._init_scene()

        import qtawesome as qta
        self.qta = qta

        # Estado general
        self.detection_mode  = DetectionMode.LIVE
        self.audit_captures  = []   # lista de PIL.Image RGB
        self.informe_data    = []   # lista de (PIL.Image, detecciones)
        self.boxes           = []
        self.running         = False
        self.current_status  = None
        self.last_detections = None
        self.tooltip         = CustomTooltip(parent=None)

        # Flags de bloqueo de modo
        self.live_started  = False  # True tras el primer resume LIVE
        self.audit_started = False  # True tras la primera captura AUDIT

        # LIVE: hilos/objetos (creación perezosa al primer resume)
        self.thread: QThread | None = None
        self.worker: InferenceWorker | None = None
        self.worker_timer: QTimer | None = None

        # Hilos secundarios
        self._analysis_thread: QThread | None = None
        self._analysis_worker = None
        self._report_thread: QThread | None   = None
        self._report_worker   = None

        self.menu_width = MENU_WIDTH

        self.init_menu()
        self.load_model()  # Solo carga modelo (sin arrancar LIVE)

        # Estado inicial
        self._apply_mode_ui()
        self.update_status(DetectionStatus.PAUSED.value)

        # Cierre limpio para evitar "QThread: Destroyed while thread is still running"
        app = QApplication.instance()
        if app is not None:
            app.aboutToQuit.connect(self._ensure_threads_stopped)

    # --------------------- Vista y escena ---------------------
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

    # --------------------- Borde feedback ---------------------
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
        anim.valueChanged.connect(lambda c: self.border_rect.setPen(QPen(c, BORDER_WIDTH)))
        anim.finished.connect(lambda: self.border_rect.setPen(QPen(BORDER_COLOR, BORDER_WIDTH)))
        anim.start()
        self._border_anim = anim  # mantener referencia

    # --------------------- Menú trapezoidal ---------------------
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

        # Iconos (qtawesome)
        self.icon_play        = self.qta.icon('fa5s.play',        color='white')
        self.icon_pause       = self.qta.icon('fa5s.pause',       color='white')
        self.icon_pdf_enabled = self.qta.icon('fa5s.file-pdf',    color='white')
        self.icon_pdf_disabled= self.qta.icon('fa5s.file-pdf',    color='gray')
        self.icon_camera      = self.qta.icon('fa5s.camera',      color='white')
        self.icon_mode_live   = self.qta.icon('fa5s.eye',         color='white')
        self.icon_mode_audit  = self.qta.icon('fa5s.search',      color='white')

        base_style = """
        QToolTip{background:rgba(0,0,0,220);color:white;border:1px solid white;padding:4px;font-size:9pt;}
        QPushButton{background:transparent;color:white;border:none;font-size:12pt;font-weight:bold;}
        QPushButton:enabled:hover{background:rgba(255,255,255,40);}
        QPushButton:disabled{color:rgba(180,180,180,160);background:rgba(100,100,100,30);}
        """

        # Botón de MODO (ámbar) a la izquierda
        self.mode_button = QPushButton(self.menu_widget)
        self.mode_button.setGeometry(20, 4, 24, 24)
        self.mode_button.setIcon(QIcon(self.icon_mode_live.pixmap(BUTTON_ICON_SIZE, BUTTON_ICON_SIZE)))
        self.mode_button.setToolTip("Modo: Vigilancia en Vivo · Clic para cambiar a Auditoría")
        self.mode_button.clicked.connect(self.toggle_mode)
        self.mode_button.setStyleSheet("""
            QPushButton{
                background-color: rgba(255,193,7,255);
                color: white; border: none; border-radius: 6px;
            }
            QPushButton:hover{  background-color: rgba(255,193,7,230); }
            QPushButton:pressed{background-color: rgba(255,193,7,210); }
        """)

        # Estado centrado (dejando hueco al botón de modo)
        self.status_label = QLabel(DetectionStatus.PAUSED.value, self.menu_widget)
        self.status_label.setGeometry(40, 4, 280, 24)
        self.status_label.setAlignment(Qt.AlignmentFlag.AlignCenter)
        self.status_label.setStyleSheet("color:white;font-size:13pt;font-weight:bold;background:transparent;border:none;")

        # Captura (AUDIT) — MISMO SLOT que Pausa/Reanuda (LIVE)
        self.capture_button = self._create_button(
            self.menu_widget, self.icon_camera,
            "Capturar pantalla (Modo Auditoría)",
            400, base_style, self.capture_audit_screen
        )

        # Informe (común)
        self.report_button = self._create_button(
            self.menu_widget, self.icon_pdf_disabled,
            "Generar informe (Live/Auditoría)",
            330, base_style, self.handle_report
        )
        self.report_button.setEnabled(False)

        # Ocultar menú
        self.toggle_button = self._create_button(
            self.menu_widget, self.qta.icon('fa5s.angle-up', color='white'),
            "Ocultar menú", 365, base_style, self.hide_menu
        )

        # Pausa/Reanuda (LIVE) — MISMO SLOT
        self.pause_button = self._create_button(
            self.menu_widget, self.icon_play,
            "Pausar/Reanudar la detección (Live)",
            400, base_style, self.toggle_detection
        )

        # Cerrar
        self.close_button = self._create_button(
            self.menu_widget, self.qta.icon('fa5s.times', color='white'),
            "Cerrar aplicación", 435, base_style, self.handle_close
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

    # --------------------- UI estado / modo ---------------------
    def _update_mode_button_ui(self):
        locked = self._mode_locked()
        self.mode_button.setEnabled(not locked)

        if self.detection_mode == DetectionMode.LIVE:
            self.mode_button.setIcon(QIcon(self.icon_mode_live.pixmap(BUTTON_ICON_SIZE, BUTTON_ICON_SIZE)))
            tip = "Modo: Vigilancia en Vivo · Clic para cambiar a Auditoría"
        else:
            self.mode_button.setIcon(QIcon(self.icon_mode_audit.pixmap(BUTTON_ICON_SIZE, BUTTON_ICON_SIZE)))
            tip = "Modo: Auditoría · Clic para cambiar a Vigilancia en Vivo"

        if locked:
            tip = "Cambio de modo bloqueado: ejecución iniciada o capturas realizadas. Cierra la ejecución para cambiar."
        self.mode_button.setToolTip(tip)

    def hide_menu(self):
        self.menu_proxy.widget().hide()
        self.menu_polygon.setPos(self.menu_polygon.pos().x(), -20)
        self.menu_polygon.setToolTip("Haz clic para volver a mostrar el menú")

    def show_menu(self):
        self.menu_proxy.widget().show()
        self.menu_polygon.setZValue(0)
        self.menu_polygon.setPos(self.menu_proxy.pos())
        self.menu_polygon.setToolTip("")

    # --------------------- Estado general ---------------------
    def update_status(self, text):
        self.status_label.setText(text)
        self.current_status = text

    # --------------------- Tooltips detección ---------------------
    def show_detection_tooltip(self, box, _cursor_pos=None):
        if isinstance(box.label, str):
            label_id = next((k for k, v in LABELS.items() if v == box.label), None)
            label_name = box.label
        else:
            label_id = int(box.label)
            label_name = LABELS.get(label_id, str(box.label))
        desc = LABEL_DESCRIPTIONS.get(label_id, "Sin descripción disponible.")
        html = f"<b>{label_name}</b><br><span>Confianza: {100 * box.confidence:.0f}%</span><p>{desc}</p>"
        box_rect = box.sceneBoundingRect()
        view_pos = self.viewport().mapToGlobal(self.mapFromScene(box_rect.topLeft()))
        prefer_rect = QRect(int(view_pos.x()), int(view_pos.y()), int(box_rect.width()), int(box_rect.height()))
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

    # --------------------- LIVE (control) ---------------------
    def pause_detection(self):
        self.running = False
        if self.worker:
            self.worker.running = False
        if self.worker_timer:
            self.worker_timer.stop()
        self.clear_overlay()
        self.update_status(DetectionStatus.PAUSED.value)
        self.pause_button.setIcon(QIcon(self.icon_play.pixmap(BUTTON_ICON_SIZE, BUTTON_ICON_SIZE)))

    def resume_detection(self):
        # Primera vez -> crear hilo/worker y timer
        if not self.thread:
            self._create_live_thread()
        self.running = True
        self.live_started = True  # bloqueo de modo a partir de ahora
        if self.worker:
            self.worker.running = True
        if self.worker_timer and not self.worker_timer.isActive():
            self.worker_timer.start()
        self.update_status(DetectionStatus.THINKING.value)
        self.pause_button.setIcon(QIcon(self.icon_pause.pixmap(BUTTON_ICON_SIZE, BUTTON_ICON_SIZE)))
        self._update_mode_button_ui()

    def _create_live_thread(self):
        # QThread sin parent -> gestionamos ciclo de vida manualmente
        self.thread = QThread()
        self.worker = InferenceWorker(self.model)
        self.worker.moveToThread(self.thread)
        # El timer se crea en GUI y emite hacia el worker (queued connection)
        self.thread.started.connect(self.worker_loop)
        self.worker.result_ready.connect(self.on_detections_ready)
        # Limpieza al terminar
        self.thread.finished.connect(self.worker.deleteLater)
        self.thread.finished.connect(self.thread.deleteLater)
        self.thread.start()

    def toggle_detection(self):
        if self.detection_mode != DetectionMode.LIVE:
            return
        if self.running:
            self.pause_detection()
        else:
            self.resume_detection()

    # --------------------- Overlay/limpieza ---------------------
    def clear_overlay(self):
        for box in self.boxes:
            box.set_hover(False)
            self.scene.removeItem(box)
        self.boxes.clear()
        DetectionBox.all_boxes.clear()
        self.last_detections = None
        self.hide_detection_tooltip()

    # --------------------- Cambio de modo ---------------------
    def _mode_locked(self) -> bool:
        return bool(self.live_started or self.audit_started)

    def toggle_mode(self):
        if self._mode_locked():
            QMessageBox.information(
                self, "Cambio de modo bloqueado",
                "No puedes cambiar de modo: ya se inició la detección (LIVE) o se han hecho capturas (AUDIT).\n"
                "Cierra la ejecución para poder cambiar."
            )
            return
        self.detection_mode = DetectionMode.AUDIT if self.detection_mode == DetectionMode.LIVE else DetectionMode.LIVE
        self._apply_mode_ui()

    def _apply_mode_ui(self):
        audit = (self.detection_mode == DetectionMode.AUDIT)
        # MISMO SLOT (x=400): se sustituyen por visibilidad
        self.capture_button.setVisible(audit)
        self.pause_button.setVisible(not audit)
        if audit:
            self.pause_detection()
            self.update_status(DetectionStatus.AUDIT_WAITING.value)
        else:
            self.update_status(DetectionStatus.PAUSED.value)
        # Informe habilitado solo si hay material
        self.report_button.setEnabled(bool(self.informe_data))
        self.report_button.setIcon(
            QIcon(self.icon_pdf_enabled.pixmap(BUTTON_ICON_SIZE, BUTTON_ICON_SIZE))
            if self.report_button.isEnabled()
            else QIcon(self.icon_pdf_disabled.pixmap(BUTTON_ICON_SIZE, BUTTON_ICON_SIZE))
        )
        self._update_mode_button_ui()

    # --------------------- AUDIT: captura ---------------------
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
            self.audit_started = True  # bloqueo de modo
            self.update_status_wait(DetectionStatus.AUDIT_CAPTURED.value)
            # Habilita informe al menos con una captura
            self.report_button.setEnabled(True)
            self.report_button.setIcon(QIcon(self.icon_pdf_enabled.pixmap(BUTTON_ICON_SIZE, BUTTON_ICON_SIZE)))
            self.flash_border()
            self._update_mode_button_ui()
        except Exception as e:
            QMessageBox.critical(self, "Error de captura", f"No se pudo capturar la pantalla.\n\n{e}")
            self.update_status(DetectionStatus.AUDIT_WAITING.value)

    # --------------------- Informe (AUDIT / LIVE) ---------------------
    def handle_report(self):
        if self.detection_mode == DetectionMode.LIVE:
            if not self.informe_data:
                QMessageBox.information(self, "Informe (Live)", "Aún no hay detecciones en runtime para exportar.")
                return
            self._choose_and_start_report()
            return

        # AUDIT
        if self.audit_captures:
            self.update_status(DetectionStatus.REPORT_GENERATING.value)  # "📄 Generando informe…"
            self._set_controls_enabled(False)
            QApplication.setOverrideCursor(Qt.CursorShape.BusyCursor)
            self._start_analysis_then_report()
        else:
            if not self.informe_data:
                QMessageBox.information(self, "Modo Auditoría", "No hay capturas para analizar.")
                return
            self._choose_and_start_report()

    def _choose_and_start_report(self):
        filepath, _ = QFileDialog.getSaveFileName(
            self, "Guardar informe PDF",
            f"informe_darkpatterns_{datetime.datetime.now():%Y%m%d_%H%M%S}.pdf",
            "PDF Files (*.pdf)"
        )
        if not filepath:
            self.update_status_special(DetectionStatus.REPORT_CANCELLED.value)
            return
        self._start_report_generation(filepath)

    # ===== 1) Análisis en background (AUDIT) + encadenar PDF =====
    def _start_analysis_then_report(self):
        if self._analysis_thread and self._analysis_thread.isRunning():
            return
        self._analysis_thread = QThread()  # sin parent
        self._analysis_worker = AnalysisWorker(
            images=self.audit_captures.copy(),
            device=DEVICE,
            checkpoint_path="model.pth",
            num_classes=15
        )
        self._analysis_worker.moveToThread(self._analysis_thread)

        self._analysis_thread.started.connect(self._analysis_worker.run)
        self._analysis_worker.finished.connect(self._on_analysis_finished)
        self._analysis_worker.error.connect(self._on_analysis_error)

        # Limpieza ordenada
        self._analysis_worker.finished.connect(self._analysis_thread.quit)
        self._analysis_worker.error.connect(self._analysis_thread.quit)
        self._analysis_worker.finished.connect(self._analysis_worker.deleteLater)
        self._analysis_worker.error.connect(self._analysis_worker.deleteLater)
        self._analysis_thread.finished.connect(self._on_analysis_thread_finished)
        self._analysis_thread.finished.connect(self._analysis_thread.deleteLater)

        self._analysis_thread.start()

    def _on_analysis_finished(self, results):
        # results: [(PIL.Image, detecciones)]
        self.informe_data.extend(results)
        self.audit_captures.clear()
        self._set_controls_enabled(True)
        QApplication.restoreOverrideCursor()
        self._choose_and_start_report()

    def _on_analysis_error(self, message: str):
        self._set_controls_enabled(True)
        QApplication.restoreOverrideCursor()
        self.update_status_special(DetectionStatus.REPORT_CANCELLED.value)
        QMessageBox.critical(self, "Error al analizar capturas", message)

    def _on_analysis_thread_finished(self):
        self._analysis_thread = None
        self._analysis_worker = None

    # ===== 2) Generación del PDF en background =====
    def _start_report_generation(self, filepath: str):
        if self._report_thread and self._report_thread.isRunning():
            return

        self.update_status(DetectionStatus.REPORT_GENERATING.value)
        self._set_controls_enabled(False)
        QApplication.setOverrideCursor(Qt.CursorShape.BusyCursor)

        self._report_thread = QThread()  # sin parent
        self._report_worker = ReportWorker(self.informe_data.copy(), filepath)
        self._report_worker.moveToThread(self._report_thread)

        self._report_thread.started.connect(self._report_worker.run)
        self._report_worker.finished.connect(self._on_report_finished)
        self._report_worker.error.connect(self._on_report_error)

        # Limpieza ordenada
        self._report_worker.finished.connect(self._report_thread.quit)
        self._report_worker.error.connect(self._report_thread.quit)
        self._report_worker.finished.connect(self._report_worker.deleteLater)
        self._report_worker.error.connect(self._report_worker.deleteLater)
        self._report_thread.finished.connect(self._on_report_thread_finished)
        self._report_thread.finished.connect(self._report_thread.deleteLater)

        self._report_thread.start()

    def _on_report_finished(self, path: str):
        QApplication.restoreOverrideCursor()
        self._set_controls_enabled(True)
        self.update_status_special(DetectionStatus.REPORT_READY.value)

    def _on_report_error(self, message: str):
        QApplication.restoreOverrideCursor()
        self._set_controls_enabled(True)
        self.update_status_special(DetectionStatus.REPORT_CANCELLED.value)
        QMessageBox.critical(self, "Error al generar el PDF", message)

    def _on_report_thread_finished(self):
        self._report_thread = None
        self._report_worker = None

    def _set_controls_enabled(self, enabled: bool):
        for w in (self.mode_button, self.report_button, self.pause_button,
                  self.capture_button, self.toggle_button, self.close_button):
            if w is not None:
                w.setEnabled(enabled)

    # --------------------- Modelo (sin arrancar LIVE) ---------------------
    def load_model(self):
        self.model = MultimodalFasterRCNN_EfficientB0(num_classes=15).to(DEVICE)
        checkpoint = torch.load("model.pth", map_location=DEVICE)
        self.model.load_state_dict(checkpoint)
        self.model.eval()

    def worker_loop(self):
        # Timer en GUI que dispara run() del worker (queued connection hacia su hilo)
        self.worker_timer = QTimer()
        self.worker_timer.setInterval(350)
        self.worker_timer.timeout.connect(self.worker.run)
        self.worker_timer.start()

    # --------------------- LIVE (resultados) ---------------------
    def on_detections_ready(self, data):
        min_interval = 100
        max_interval = 2000
        elapsed = data.get('elapsed', 350)
        intervalo_nuevo = int(max(min_interval, min(max_interval, elapsed + 20)))
        try:
            if self.worker_timer:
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

    # --------------------- Estados temporizados ---------------------
    def update_status_wait(self, status, wait_time=None):
        if status in (DetectionStatus.DETECTED.value,
                      DetectionStatus.NO_REGIONS.value,
                      DetectionStatus.AUDIT_CAPTURED.value):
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

    # --------------------- Parada limpia hilos ---------------------
    def _stop_thread(self, t: QThread | None):
        if t and t.isRunning():
            try:
                t.requestInterruption()
            except Exception:
                pass
            t.quit()
            if not t.wait(15000):
                t.terminate()
                t.wait(1000)

    def _ensure_threads_stopped(self):
        # LIVE
        if self.worker_timer:
            try: self.worker_timer.stop()
            except Exception: pass
        if self.worker:
            try: self.worker.running = False
            except Exception: pass
        self._stop_thread(self.thread)
        self.thread = None
        self.worker = None
        self.worker_timer = None

        # Análisis / Reporte
        self._stop_thread(self._analysis_thread)
        self._stop_thread(self._report_thread)
        self._analysis_thread = None
        self._report_thread   = None

    # --------------------- Cierre ---------------------
    def handle_close(self):
        self.update_status(DetectionStatus.CLOSING.value)
        self._ensure_threads_stopped()
        QTimer.singleShot(150, QApplication.quit)

    def closeEvent(self, event):
        self._ensure_threads_stopped()
        super().closeEvent(event)

    def leaveEvent(self, event):
        for box in self.boxes:
            box.set_hover(False)
        self.hide_detection_tooltip()
        super().leaveEvent(event)
