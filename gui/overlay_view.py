# gui/overlay_view.py — versión con tooltips robustos + carga de checkpoint robusta (autodetección BERT)
from __future__ import annotations

import datetime
import os
import warnings
import numpy as np

from PyQt6.QtCore import (
    Qt, QTimer, QThread, QPointF, QRectF, QRect, QVariantAnimation,
    QMetaObject, QObject
)
from PyQt6.QtGui  import (
    QBrush, QColor, QIcon, QPainter, QPen, QPolygonF
)
from PyQt6.QtWidgets import (
    QMessageBox, QApplication, QGraphicsView, QGraphicsScene, QGraphicsRectItem,
    QGraphicsPolygonItem, QGraphicsProxyWidget, QFrame, QLabel, QPushButton,
    QFileDialog
)

# ──────────────────────────────────────────────────────────────
# Silenciar avisos ruidosos ANTES de cargar el modelo/transformers
# (warnings de PyTorch por renombrado beta/gamma → bias/weight; avisos de HF)
# ──────────────────────────────────────────────────────────────
os.environ.setdefault("TRANSFORMERS_NO_ADVISORY_WARNINGS", "1")
warnings.filterwarnings(
    "ignore", category=UserWarning,
    message=r".*contains `beta`.*renamed internally to `bias`.*"
)
warnings.filterwarnings(
    "ignore", category=UserWarning,
    message=r".*contains `gamma`.*renamed internally to `weight`.*"
)

from config.constants import *  # DetectionStatus, DetectionMode, colors, MENU_* consts, DEVICE, etc.
from inference.vigilance_thread import VigilanceThread      # hilo dedicado LIVE
from .components import DetectionBox, DraggableMenu, CustomTooltip
from report.report_thread import ReportThread               # subclase QThread para PDF
from inference.audit_worker import AuditWorker              # QObject movido a QThread


def _log(msg: str):
    print(f"[overlay] {msg}")


# Mapas auxiliares para inferir el modelo de texto por tamaño de vocabulario
# 30522  ≈ bert-base-uncased      | 28996  ≈ bert-base-cased
# 119547 ≈ bert-base-multilingual-cased (mBERT)
VOCAB2BERT = {
    30522:  "bert-base-uncased",
    28996:  "bert-base-cased",
    119547: "bert-base-multilingual-cased",
}


class OverlayGraphicsView(QGraphicsView):
    def __init__(self):
        super().__init__()
        self._init_view_properties()
        self._init_scene()

        # Cargar qtawesome una sola vez y exponerlo
        import qtawesome as qta
        self.qta = qta

        self.device = DEVICE
        self.checkpoint_path = "model.pth"

        self.detection_mode  = DetectionMode.LIVE
        self.audit_captures  = []
        self.informe_data    = []
        self.boxes           = []
        self.running         = False
        self.current_status  = None
        self.last_detections = None
        self.tooltip         = CustomTooltip(parent=None)

        self.live_started  = False
        self.audit_started = False

        self._limit_reached = False
        self._det_events    = 0
        self._cap_events    = 0

        self.live_thread: VigilanceThread | None = None
        self._analysis_thread: QThread | None = None
        self._analysis_worker: QObject | None = None
        self._report_thread: ReportThread | None = None

        self.menu_width = MENU_WIDTH
        self._hover_box: DetectionBox | None = None  # cache del último hover

        # Cache de QIcons/QPixmaps para evitar recomputar pixmaps a cada cambio
        self._icon_cache: dict[str, QIcon] = {}
        self._pix_cache: dict[tuple[str, int], QIcon] = {}

        self.init_menu()
        self.load_model()  # carga modelo; no arranca LIVE

        self._apply_mode_ui()
        self.update_status(DetectionStatus.PAUSED.value)

        app = QApplication.instance()
        if app is not None:
            app.aboutToQuit.connect(self._ensure_threads_stopped)

    # ---------- vista/escena ----------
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
        # Mostrar a pantalla completa y fijar el rect de escena ligeramente después
        QTimer.singleShot(15, self._show_and_fix_scene)

    def _show_and_fix_scene(self):
        self.showFullScreen()
        screen_geo = QApplication.primaryScreen().geometry()
        self._set_scene_rect_from_geometry(screen_geo)
        self.init_border()

    def _set_scene_rect_from_geometry(self, geo):
        rectf = QRectF(geo)
        self.setSceneRect(rectf)
        self.scene.setSceneRect(rectf)

    # Mantener overlay correcto si cambia la resolución/escala del sistema
    def resizeEvent(self, event):
        super().resizeEvent(event)
        self._set_scene_rect_from_geometry(self.frameGeometry())

    # ---------- borde feedback ----------
    def init_border(self):
        rect = QGraphicsRectItem(self.sceneRect())
        rect.setPen(QPen(BORDER_COLOR, BORDER_WIDTH))
        rect.setBrush(Qt.GlobalColor.transparent)
        rect.setZValue(200)
        self.scene.addItem(rect)
        self.border_rect = rect

    def flash_border(self, duration: int = 400):
        base_color  = BORDER_COLOR
        flash_color = QColor(SECONDARY_COLOR).lighter(130)
        base_w      = BORDER_WIDTH
        flash_w     = base_w + 3

        anim = QVariantAnimation(self)
        anim.setDuration(duration)
        anim.setStartValue(0.0)
        anim.setEndValue(1.0)
        anim.setLoopCount(2)

        def on_value(t: float):
            r = int(base_color.red()   + (flash_color.red()   - base_color.red())   * t)
            g = int(base_color.green() + (flash_color.green() - base_color.green()) * t)
            b = int(base_color.blue()  + (flash_color.blue()  - base_color.blue())  * t)
            a = int(base_color.alpha() + (flash_color.alpha() - base_color.alpha()) * t)
            w = int(base_w + (flash_w - base_w) * t)
            self.border_rect.setPen(QPen(QColor(r, g, b, a), w))

        anim.valueChanged.connect(on_value)
        anim.finished.connect(lambda: self.border_rect.setPen(QPen(BORDER_COLOR, BORDER_WIDTH)))
        anim.start()
        self._border_anim = anim  # evitar GC

    # ---------- util iconos ----------
    def _icon(self, key: str, fa_name: str, color: str = "white") -> QIcon:
        if key not in self._icon_cache:
            self._icon_cache[key] = self.qta.icon(fa_name, color=color)
        return self._icon_cache[key]

    def _icon_pix(self, key: str, size: int) -> QIcon:
        cache_key = (key, size)
        if cache_key not in self._pix_cache:
            icon = self._icon_cache[key]
            self._pix_cache[cache_key] = QIcon(icon.pixmap(size, size))
        return self._pix_cache[cache_key]

    # ---------- menú ----------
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

        # Registrar iconos una sola vez
        self._icon_cache = {
            "play":              self.qta.icon('fa5s.play',       color='white'),
            "pause":             self.qta.icon('fa5s.pause',      color='white'),
            "play_dis":          self.qta.icon('fa5s.play',       color='gray'),
            "pause_dis":         self.qta.icon('fa5s.pause',      color='gray'),
            "pdf_en":            self.qta.icon('fa5s.file-pdf',   color='white'),
            "pdf_dis":           self.qta.icon('fa5s.file-pdf',   color='gray'),
            "cam":               self.qta.icon('fa5s.camera',     color='white'),
            "cam_dis":           self.qta.icon('fa5s.camera',     color='gray'),
            "live":              self.qta.icon('fa5s.eye',        color='white'),
            "audit":             self.qta.icon('fa5s.search',     color='white'),
            "broom":             self.qta.icon('fa5s.broom',      color='white'),
            "angle_up":          self.qta.icon('fa5s.angle-up',   color='white'),
            "close":             self.qta.icon('fa5s.times',      color='white'),
        }

        base_style = """
        QToolTip{background:rgba(0,0,0,220);color:white;border:1px solid white;padding:4px;font-size:9pt;}
        QPushButton{background:transparent;color:white;border:none;font-size:12pt;font-weight:bold;}
        QPushButton:enabled:hover{background:rgba(255,255,255,40);}
        QPushButton:disabled{color:rgba(180,180,180,160);background:rgba(100,100,100,30);}
        """

        self.mode_button = QPushButton(self.menu_widget)
        self.mode_button.setGeometry(20, 4, 24, 24)
        self.mode_button.setIcon(self._icon_pix("live", BUTTON_ICON_SIZE))
        self.mode_button.setToolTip("Modo: Vigilancia en Vivo · Clic para cambiar a Auditoría")
        self.mode_button.clicked.connect(self.toggle_mode)
        self.mode_button.setStyleSheet("""
            QToolTip{background:rgba(0,0,0,220);color:white;border:1px solid white;padding:4px;font-size:9pt;}
            QPushButton{
                background-color: rgba(255,193,7,255);
                color: white; border: none; border-radius: 6px;
            }
            QPushButton:hover{  background-color: rgba(255,193,7,230); }
            QPushButton:pressed{background-color: rgba(255,193,7,210); }
            QPushButton:disabled{background-color: rgba(255,193,7,110); color: rgba(255,255,255,150);}
        """)

        self.status_label = QLabel(DetectionStatus.PAUSED.value, self.menu_widget)
        self.status_label.setGeometry(36, 4, 280, 24)
        self.status_label.setAlignment(Qt.AlignmentFlag.AlignCenter)
        self.status_label.setStyleSheet("color:white;font-size:13pt;font-weight:bold;background:transparent;border:none;")

        self.clear_button = self._create_button(
            self.menu_widget, "broom", "Limpiar recuadros visibles",
            304, base_style, self.on_clear_pressed
        )

        self.report_button = self._create_button(
            self.menu_widget, "pdf_dis", "Generar informe (Live/Auditoría)",
            334, base_style, self.handle_report
        )
        self.report_button.setEnabled(False)

        self.toggle_button = self._create_button(
            self.menu_widget, "angle_up", "Ocultar menú",
            369, base_style, self.hide_menu
        )

        self.capture_button = self._create_button(
            self.menu_widget, "cam", "Capturar pantalla (Modo Auditoría)",
            404, base_style, self.capture_audit_screen
        )

        self.pause_button = self._create_button(
            self.menu_widget, "play", "Pausar/Reanudar la detección (Live)",
            404, base_style, self.toggle_detection
        )

        self.close_button = self._create_button(
            self.menu_widget, "close", "Cerrar aplicación",
            439, base_style, self.handle_close
        )

        self.menu_proxy = QGraphicsProxyWidget()
        self.menu_proxy.setWidget(self.menu_widget)
        self.menu_proxy.setZValue(1000)
        self.menu_proxy.setPos(x_center, 0)
        self.scene.addItem(self.menu_proxy)

    def _create_button(self, parent, icon_key: str, tooltip: str, x_pos: int, style: str, callback):
        btn = QPushButton(parent)
        btn.setIcon(self._icon_pix(icon_key, BUTTON_ICON_SIZE))
        btn.setToolTip(tooltip)
        btn.setGeometry(x_pos, 4, 30, 24)
        btn.setStyleSheet(style)
        btn.clicked.connect(callback)
        return btn

    # ---------- UI / modo ----------
    def _update_mode_button_ui(self):
        locked = self._mode_locked()
        self.mode_button.setEnabled(not locked and not self._limit_reached)
        if self.detection_mode == DetectionMode.LIVE:
            self.mode_button.setIcon(self._icon_pix("live", BUTTON_ICON_SIZE))
            tip = "Modo: Vigilancia en Vivo · Clic para cambiar a Auditoría"
        else:
            self.mode_button.setIcon(self._icon_pix("audit", BUTTON_ICON_SIZE))
            tip = "Modo: Auditoría · Clic para cambiar a Vigilancia en Vivo"
        if locked:
            tip = "Cambio de modo bloqueado: ejecución iniciada o capturas realizadas. Cierra la ejecución para cambiar."
        if self._limit_reached:
            tip = DetectionStatus.LIMIT_REACHED.value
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

    # ---------- estado ----------
    def update_status(self, text):
        self.status_label.setText(text)
        self.current_status = text

    # ---------- tooltips detección ----------
    def show_detection_tooltip(self, box, _cursor_pos=None):
        # Construir HTML con nombre de clase, confianza y descripción
        if isinstance(box.label, str):
            label_id = next((k for k, v in LABELS.items() if v == box.label), None)
            label_name = box.label
        else:
            label_id = int(box.label)
            label_name = LABELS.get(label_id, str(box.label))
        desc = LABEL_DESCRIPTIONS.get(label_id, "Sin descripción disponible.")
        html = f"<b>{label_name}</b><br><span>Confianza: {100 * box.confidence:.0f}%</span><p>{desc}</p>"

        # Rect preferente en coordenadas globales de pantalla
        box_rect = box.sceneBoundingRect()
        view_pos = self.viewport().mapToGlobal(self.mapFromScene(box_rect.topLeft()))
        prefer_rect = QRect(int(view_pos.x()), int(view_pos.y()), int(box_rect.width()), int(box_rect.height()))

        # Mostrar tooltip (CustomTooltip decide la mejor posición en pantalla)
        self.tooltip.show_tooltip(html, prefer_rect)

    def hide_detection_tooltip(self):
        self.tooltip.hide_tooltip()

    def mouseMoveEvent(self, event):
        """Búsqueda de la caja más pequeña bajo el cursor sin listas intermedias."""
        pos_scene = self.mapToScene(event.position().toPoint())
        smallest = None
        smallest_area = float("inf")

        for box in self.boxes:
            if box.rect().contains(box.mapFromScene(pos_scene)):
                a = box.area()
                if a < smallest_area:
                    smallest_area = a
                    smallest = box

        if smallest is not self._hover_box:
            if self._hover_box is not None:
                self._hover_box.set_hover(False)
            if smallest is not None:
                smallest.set_hover(True)
            self._hover_box = smallest

        super().mouseMoveEvent(event)

    # ---------- LIVE ----------
    def pause_detection(self):
        self.running = False
        if self.live_thread:
            try:
                self.live_thread.pause()
            except Exception:
                pass
        self.update_status(DetectionStatus.PAUSED.value)
        self.pause_button.setIcon(self._icon_pix("play", BUTTON_ICON_SIZE))

    def resume_detection(self):
        if self._limit_reached:
            QMessageBox.information(self, "Aviso", DetectionStatus.LIMIT_REACHED.value)
            return
        if (self.live_thread is None) or (self.live_thread.isFinished()):
            self.live_thread = VigilanceThread(self.model, interval_ms=350, parent=None)
            self.live_thread.result_ready.connect(self.on_detections_ready)
            self.live_thread.error.connect(lambda m: print(f"[LIVE ERROR] {m}"))
            self.live_thread.started.connect(lambda: _log("LiveThread started"))
            self.live_thread.finished.connect(lambda: _log("LiveThread finished"))
            self.live_thread.start()

        self.running = True
        self.live_started = True
        try:
            self.live_thread.resume()
        except Exception:
            pass
        self.update_status(DetectionStatus.THINKING.value)
        self.pause_button.setIcon(self._icon_pix("pause", BUTTON_ICON_SIZE))
        self._update_mode_button_ui()

    def toggle_detection(self):
        if self._limit_reached:
            QMessageBox.information(self, "Aviso", DetectionStatus.LIMIT_REACHED.value)
            return
        if self.detection_mode != DetectionMode.LIVE:
            return
        if self.running:
            self.pause_detection()
        else:
            self.resume_detection()

    # ---------- overlay ----------
    def on_clear_pressed(self):
        if not self.boxes:
            return
        self.clear_overlay()

    def clear_overlay(self):
        for box in self.boxes:
            box.set_hover(False)
            self.scene.removeItem(box)
        self.boxes.clear()
        DetectionBox.all_boxes.clear()
        self._hover_box = None
        self.last_detections = None
        self.hide_detection_tooltip()

    # ---------- modo ----------
    def _mode_locked(self) -> bool:
        return bool(self.live_started or self.audit_started)

    def toggle_mode(self):
        if self._limit_reached:
            QMessageBox.information(self, "Aviso", DetectionStatus.LIMIT_REACHED.value)
            return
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
        self.capture_button.setVisible(audit)
        self.pause_button.setVisible(not audit)
        self.clear_button.setVisible(not audit)

        if audit:
            self.pause_detection()
            self.update_status(DetectionStatus.AUDIT_WAITING.value)
        else:
            self.update_status(DetectionStatus.PAUSED.value)

        self.report_button.setEnabled(bool(self.informe_data))
        self.report_button.setIcon(
            self._icon_pix("pdf_en", BUTTON_ICON_SIZE) if self.report_button.isEnabled()
            else self._icon_pix("pdf_dis", BUTTON_ICON_SIZE)
        )
        self._update_mode_button_ui()

    # ---------- AUDIT ----------
    def capture_audit_screen(self):
        if self._limit_reached:
            QMessageBox.information(self, "Aviso", DetectionStatus.LIMIT_REACHED.value)
            return
        if self.detection_mode != DetectionMode.AUDIT:
            return
        import mss
        from PIL import Image

        self.update_status(DetectionStatus.AUDIT_CAPTURING.value)
        try:
            with mss.mss() as sct:
                raw = sct.grab(sct.monitors[1])   # BGRA
            bgra  = np.array(raw)
            rgb   = bgra[..., :3][:, :, ::-1]     # BGRA→RGB sin OpenCV
            pil_img = Image.fromarray(rgb, mode="RGB")

            self.audit_captures.append(pil_img)
            self.audit_started = True
            self.update_status_wait(DetectionStatus.AUDIT_CAPTURED.value)
            self.report_button.setEnabled(True)
            self.report_button.setIcon(self._icon_pix("pdf_en", BUTTON_ICON_SIZE))
            self.flash_border()

            self._cap_events += 1
            self._check_limit_and_lock_if_needed()
            self._update_mode_button_ui()
        except Exception as e:
            QMessageBox.critical(self, "Error de captura", f"No se pudo capturar la pantalla.\n\n{e}")
            self.update_status(DetectionStatus.AUDIT_WAITING.value)

    # ---------- Informe ----------
    def handle_report(self):
        if self.detection_mode == DetectionMode.LIVE:
            if not self.informe_data:
                QMessageBox.information(self, "Informe (Live)", "Aún no hay detecciones en runtime para exportar.")
                return
            self._choose_and_start_report()
            return

        if self.audit_captures:
            self.update_status(DetectionStatus.REPORT_GENERATING.value)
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
        self._analysis_thread = QThread()
        self._analysis_thread.setObjectName("AnalysisThread")
        self._analysis_thread.started.connect(lambda: _log("AnalysisThread started"))
        self._analysis_thread.finished.connect(lambda: _log("AnalysisThread finished"))

        # Pasamos el mismo encoder de texto que el checkpoint (lo ajustaremos ahora con autodetección en load_model)
        self._analysis_worker = AuditWorker(
            images=self.audit_captures.copy(),
            device=self.device,
            checkpoint_path=self.checkpoint_path,
            num_classes=15,
            text_model_name="bert-base-multilingual-cased"
        )
        self._analysis_worker.moveToThread(self._analysis_thread)

        self._analysis_thread.started.connect(
            lambda: QMetaObject.invokeMethod(self._analysis_worker, "run", Qt.ConnectionType.QueuedConnection)
        )
        self._analysis_worker.finished.connect(self._on_analysis_finished)
        self._analysis_worker.error.connect(self._on_analysis_error)

        self._analysis_worker.finished.connect(self._analysis_thread.quit)
        self._analysis_worker.error.connect(self._analysis_thread.quit)
        self._analysis_worker.finished.connect(self._analysis_worker.deleteLater)
        self._analysis_worker.error.connect(self._analysis_worker.deleteLater)
        self._analysis_thread.finished.connect(self._on_analysis_thread_finished)
        self._analysis_thread.finished.connect(self._analysis_thread.deleteLater)

        self._analysis_thread.start()

    def _on_analysis_finished(self, results):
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

        self._report_thread = ReportThread(self.informe_data.copy(), mode=self.detection_mode.value, filepath=filepath, parent=None)
        self._report_thread.started.connect(lambda: print("[overlay] ReportThread started"))
        self._report_thread.finished.connect(self._on_report_finished)
        self._report_thread.error.connect(self._on_report_error)

        def _on_done():
            print("[overlay] ReportThread finished")
            self._report_thread = None

        self._report_thread.finished.connect(_on_done)
        self._report_thread.error.connect(_on_done)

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

    def _set_controls_enabled(self, enabled: bool):
        for w in (self.mode_button, self.report_button, self.pause_button,
                  self.capture_button, self.toggle_button, self.close_button):
            if w is not None:
                w.setEnabled(enabled)
        try:
            if self.pause_button.isVisible():
                if enabled:
                    icon_key = "pause" if self.running else "play"
                else:
                    icon_key = "pause_dis" if self.running else "play_dis"
                self.pause_button.setIcon(self._icon_pix(icon_key, BUTTON_ICON_SIZE))
        except Exception:
            pass
        try:
            if self.capture_button.isVisible():
                icon_key = "cam" if enabled else "cam_dis"
                self.capture_button.setIcon(self._icon_pix(icon_key, BUTTON_ICON_SIZE))
        except Exception:
            pass

    # ---------- modelo (sin arrancar LIVE) — CARGA ROBUSTA ----------
    def load_model(self):
        """
        Carga el modelo multimodal y el checkpoint de forma robusta:
        1) Lee el checkpoint (si existe) y detecta el tamaño del vocabulario de BERT
           a partir de 'text_encoder.embeddings.word_embeddings.weight'.
        2) Si detecta vocab 30522/28996/119547, reconstruye el modelo con el
           text_model_name correspondiente (uncased/cased/multilingual-cased).
        3) Remapea claves habituales y FILTRA tensores con shape distinto antes
           de load_state_dict(strict=False) para evitar RuntimeError.
        """
        import torch
        from train.model import MultimodalFasterRCNN_EfficientB0

        # 1) Intentar leer el checkpoint y su state_dict bruto
        ckpt_sd = None
        if os.path.exists(self.checkpoint_path):
            try:
                ckpt_raw = torch.load(self.checkpoint_path, map_location=self.device)
                if isinstance(ckpt_raw, dict):
                    for k in ("model_state_dict", "state_dict", "model", "weights"):
                        if k in ckpt_raw and isinstance(ckpt_raw[k], dict):
                            ckpt_sd = ckpt_raw[k]
                            break
                    if ckpt_sd is None:
                        ckpt_sd = {k: v for k, v in ckpt_raw.items() if hasattr(v, "size")}
                else:
                    ckpt_sd = {}
            except Exception as e:
                QMessageBox.critical(self, "Error al cargar el checkpoint", str(e))
                ckpt_sd = None
        else:
            ckpt_sd = None

        # 2) Elegir text_model_name por defecto y ajustar si el ckpt lo sugiere
        text_model_name = "bert-base-multilingual-cased"

        def _strip(k: str) -> str:
            for p in ("module.", "model.", "net.", "network."):
                if k.startswith(p):
                    return k[len(p):]
            return k

        inferred_vocab = None
        if ckpt_sd:
            # buscar embeddings de palabras
            candidates = [k for k in ckpt_sd.keys() if k.endswith("embeddings.word_embeddings.weight")]
            if candidates:
                key = candidates[0]
                tensor = ckpt_sd[key]
                try:
                    inferred_vocab = int(tensor.size(0))
                except Exception:
                    inferred_vocab = None

        if inferred_vocab in VOCAB2BERT:
            text_model_name = VOCAB2BERT[inferred_vocab]
            _log(f"Checkpoint sugiere vocab_size={inferred_vocab} → usando '{text_model_name}'")

        # 3) Crear modelo con el BERT seleccionado
        self.model = MultimodalFasterRCNN_EfficientB0(
            num_classes=15,
            text_model_name=text_model_name,
            init_detector=True
        ).to(self.device)

        # Si no hay ckpt, salir con pesos por defecto
        if ckpt_sd is None:
            QMessageBox.warning(
                self, "Checkpoint no encontrado",
                f"No se encontró el checkpoint en:\n{os.path.abspath(self.checkpoint_path)}\n"
                "El modelo se usará con pesos por defecto."
            )
            self.model.eval()
            return

        # 4) Remap habitual de claves + filtro por shape
        sd_raw = {_strip(k): v for k, v in ckpt_sd.items()}
        remap = [
            ("visual_encoder.", "vision_encoder."), ("image_encoder.", "vision_encoder."),
            ("backbone.", "vision_encoder."), ("language_encoder.", "text_encoder."), ("bert.", "text_encoder.")
        ]
        new_sd = {}
        for k, v in sd_raw.items():
            nk = k
            for a, b in remap:
                if nk.startswith(a):
                    nk = nk.replace(a, b, 1)
            for anchor in ("vision_encoder.", "text_encoder.", "mm_head.", "detector.", "rpn.", "roi_heads."):
                if anchor in nk and not nk.startswith(anchor):
                    nk = nk[nk.index(anchor):]
                    break
            new_sd[nk] = v

        model_sd = self.model.state_dict()
        filtered_sd = {}
        mismatched = []

        for k, v in new_sd.items():
            if k in model_sd and hasattr(v, "shape") and hasattr(model_sd[k], "shape"):
                if tuple(v.shape) == tuple(model_sd[k].shape):
                    filtered_sd[k] = v
                else:
                    mismatched.append((k, tuple(v.shape), tuple(model_sd[k].shape)))
            else:
                # Claves inesperadas se ignoran con strict=False (no hace falta añadirlas)
                pass

        if mismatched:
            _log("Se ignorarán por shape mismatch (mostrando hasta 6):")
            for item in mismatched[:6]:
                _log(f" - {item[0]}: ckpt{item[1]} vs model{item[2]}")
            if len(mismatched) > 6:
                _log(f"   … y {len(mismatched)-6} más")

        missing, unexpected = self.model.load_state_dict(filtered_sd, strict=False)
        _log(f"Checkpoint cargado (missing={len(missing)}, unexpected={len(unexpected)}, mismatched={len(mismatched)})")
        self.model.eval()

    # ---------- LIVE resultados ----------
    def on_detections_ready(self, data):
        # Adaptación del intervalo del hilo LIVE en función del elapsed
        min_interval = 100
        max_interval = 2000
        elapsed = data.get('elapsed', 350)
        intervalo_nuevo = int(max(min_interval, min(max_interval, elapsed + 20)))
        try:
            if self.live_thread:
                if hasattr(self.live_thread, "update_interval"):
                    self.live_thread.update_interval(intervalo_nuevo)
                elif hasattr(self.live_thread, "set_interval"):
                    self.live_thread.set_interval(intervalo_nuevo)
        except Exception as e:
            _log(f"Error ajustando intervalo LIVE: {e}")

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

        # Escalado a coordenadas de la escena (pantalla)
        scene_w = max(1.0, self.scene.width())
        scene_h = max(1.0, self.scene.height())
        scale_x = pil_img.size[0] / scene_w
        scale_y = pil_img.size[1] / scene_h

        for priority, ((x1, y1, x2, y2), label, conf, text) in enumerate(detecciones[::-1]):
            x1_corr = x1 / scale_x
            y1_corr = y1 / scale_y
            x2_corr = x2 / scale_x
            y2_corr = y2 / scale_y
            box = DetectionBox((x1_corr, y1_corr, x2_corr - x1_corr, y2_corr - y1_corr), label, conf, view=self)
            box.setZValue(priority)
            self.scene.addItem(box)
            self.boxes.append(box)

        self.report_button.setEnabled(True)
        self.report_button.setIcon(self._icon_pix("pdf_en", BUTTON_ICON_SIZE))
        self.update_status_wait(DetectionStatus.DETECTED.value)

        if detecciones:
            self._det_events += 1
            self._check_limit_and_lock_if_needed()

    # ---------- estados temporizados ----------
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

    # ---------- parada limpia ----------
    def _ensure_threads_stopped(self):
        lt = getattr(self, "live_thread", None)
        if lt:
            try:
                lt.pause()
                lt.request_stop()
                lt.wait(60000)
            except Exception:
                pass
        self.live_thread = None

        at = getattr(self, "_analysis_thread", None)
        aw = getattr(self, "_analysis_worker", None)
        if aw is not None:
            try:
                QMetaObject.invokeMethod(aw, "request_stop", Qt.ConnectionType.QueuedConnection)
                QMetaObject.invokeMethod(aw, "deleteLater", Qt.ConnectionType.QueuedConnection)
            except Exception:
                pass
        if at and at.isRunning():
            try:
                at.requestInterruption()
            except Exception:
                pass
            at.quit()
            if not at.wait(15000):
                print("[overlay] AnalysisThread no paró a tiempo; terminate()")
                at.terminate()
                at.wait(2000)
        self._analysis_thread = None
        self._analysis_worker = None

        rt = getattr(self, "_report_thread", None)
        if rt:
            try:
                rt.request_stop()
                if not rt.wait(30000):
                    print("[overlay] ReportThread no paró a tiempo; terminate()")
                    rt.terminate()
                    rt.wait(2000)
            except Exception:
                pass
        self._report_thread = None

    # ---------- cierre ----------
    def handle_close(self):
        if self._report_thread and self._report_thread.isRunning():
            r = QMessageBox.question(
                self, "Informe en curso",
                "Se está generando el informe.\n¿Deseas esperar a que termine?\n"
                "Si eliges 'No', se forzará la detención.",
                QMessageBox.StandardButton.Yes | QMessageBox.StandardButton.No,
                QMessageBox.StandardButton.Yes
            )
        # Si el usuario decide no esperar o no hay informe, cerramos igual
        self.hide()
        self._ensure_threads_stopped()
        QApplication.quit()

    def closeEvent(self, event):
        self.hide()
        if self._report_thread and self._report_thread.isRunning():
            QMessageBox.information(
                self, "Informe en curso",
                "No se puede cerrar mientras se genera el informe. Usa el botón 'Cerrar' si quieres forzar."
            )
            event.ignore()
            return
        self._ensure_threads_stopped()
        super().closeEvent(event)

    def leaveEvent(self, event):
        if self._hover_box is not None:
            self._hover_box.set_hover(False)
            self._hover_box = None
        self.hide_detection_tooltip()
        super().leaveEvent(event)

    # ---------- límite ----------
    def _check_limit_and_lock_if_needed(self):
        if self._limit_reached:
            return
        if max(self._det_events, self._cap_events) >= MAX_DETECTIONS:
            self._limit_reached = True
            if self.running:
                self.pause_detection()

            self.update_status(DetectionStatus.LIMIT_REACHED.value)
            if self.detection_mode == DetectionMode.LIVE:
                self.pause_button.setEnabled(False)
                self.pause_button.setIcon(self._icon_pix("play_dis", BUTTON_ICON_SIZE))
            else:
                self.capture_button.setEnabled(False)
                self.capture_button.setIcon(self._icon_pix("cam_dis", BUTTON_ICON_SIZE))

            self.mode_button.setEnabled(False)
            self.flash_border()
            QMessageBox.information(self, "Aviso", DetectionStatus.LIMIT_REACHED.value)