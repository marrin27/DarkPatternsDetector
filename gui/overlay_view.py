# gui/overlay_view.py — Auditoría con cola (OPTIMIZADO + encolado seguro) — CORREGIDO
from __future__ import annotations

import datetime
import os
import warnings
import numpy as np

from PyQt6.QtCore import (
    Qt, QTimer, QThread, QPointF, QRectF, QRect, QVariantAnimation,
    QMetaObject, QObject, pyqtSignal, pyqtSlot  # CAMBIO: import pyqtSlot
)
from PyQt6.QtGui  import QBrush, QColor, QIcon, QPainter, QPen, QPolygonF, QPainterPath, QLinearGradient
from PyQt6.QtWidgets import (
    QMessageBox, QApplication, QGraphicsView, QGraphicsScene,
    QGraphicsPolygonItem, QGraphicsProxyWidget, QFrame, QLabel, QPushButton,
    QFileDialog, QGraphicsPathItem, QGraphicsDropShadowEffect
)

# Silenciar avisos ruidosos de transformers
os.environ.setdefault("TRANSFORMERS_NO_ADVISORY_WARNINGS", "1")
warnings.filterwarnings("ignore", category=UserWarning, message=r".*contains `beta`.*renamed internally to `bias`.*")
warnings.filterwarnings("ignore", category=UserWarning, message=r".*contains `gamma`.*renamed internally to `weight`.*")

from config.constants import *  # DEVICE, DetectionStatus, DetectionMode, etc.
from inference.vigilance_thread import VigilanceThread
from .components import DetectionBox, DraggableMenu, CustomTooltip
from report.report_thread import ReportThread
from inference.audit_worker import AuditQueueWorker

def _log(msg: str):
    print(f"[overlay] {msg}")

VOCAB2BERT = {30522: "bert-base-uncased", 28996: "bert-base-cased", 119547: "bert-base-multilingual-cased"}


class OverlayGraphicsView(QGraphicsView):
    enqueue_to_audit = pyqtSignal(object, int)

    def __init__(self):
        super().__init__()
        self._init_view_properties()
        self._init_scene()

        import qtawesome as qta
        self.qta = qta

        self.device = DEVICE
        self.checkpoint_path = "model_alt.pth"

        self.detection_mode  = DetectionMode.LIVE
        self.audit_captures  = []
        self.informe_data    = []              # [(PIL, detecciones)]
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

        # Auditoría en cola
        self._audit_thread: QThread | None = None
        self._audit_worker: AuditQueueWorker | None = None
        self._audit_seq = 0
        self._audit_pending = 0

        self._report_thread: ReportThread | None = None

        self.menu_width = MENU_WIDTH
        self._hover_box: DetectionBox | None = None

        self._icon_cache: dict[str, QIcon] = {}
        self._pix_cache: dict[tuple[str, int], QIcon] = {}

        # Borde decorativo
        self._border_corner_radius = 10.0
        self._border_glow_strength = 0.65
        self._border_glow_max_blur = 30
        self._border_item: QGraphicsPathItem | None = None
        self._border_shadow: QGraphicsDropShadowEffect | None = None
        self._border_anim = None

        self._report_active = False  # CAMBIO: para no pisar estados del informe desde AUDIT

        self.init_menu()
        self.load_model()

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
        self._update_border_geometry()

    def resizeEvent(self, event):
        super().resizeEvent(event)
        self._set_scene_rect_from_geometry(self.frameGeometry())

    # ---------- borde feedback ----------
    def init_border(self):
        if self._border_item:
            try:
                self.scene.removeItem(self._border_item)
            except Exception:
                pass

        path = QPainterPath()
        rect = self.sceneRect().adjusted(1, 1, -1, -1)
        path.addRoundedRect(rect, self._border_corner_radius, self._border_corner_radius)

        border_item = QGraphicsPathItem(path)
        base_pen = QPen(BORDER_COLOR, BORDER_WIDTH)
        base_pen.setCosmetic(True)
        base_pen.setJoinStyle(Qt.PenJoinStyle.MiterJoin)
        border_item.setPen(base_pen)
        border_item.setBrush(Qt.GlobalColor.transparent)
        border_item.setZValue(200)

        glow = QGraphicsDropShadowEffect()
        glow.setBlurRadius(max(10, int(self._border_glow_max_blur * 0.5)))
        c = QColor(BORDER_COLOR); c.setAlpha(int(255 * self._border_glow_strength * 0.45))
        glow.setColor(c); glow.setOffset(0, 0)
        border_item.setGraphicsEffect(glow)

        self.scene.addItem(border_item)
        self._border_item = border_item
        self._border_shadow = glow

    def _update_border_geometry(self):
        if not self._border_item:
            return
        rect = self.sceneRect().adjusted(1, 1, -1, -1)
        path = QPainterPath()
        path.addRoundedRect(rect, self._border_corner_radius, self._border_corner_radius)
        self._border_item.setPath(path)

    def flash_border(self, duration: int = 400):
        if not self._border_item:
            return
        base_color  = BORDER_COLOR
        flash_color = QColor(SECONDARY_COLOR).lighter(130)
        base_w      = BORDER_WIDTH
        flash_w     = base_w + 3

        glow = self._border_shadow
        base_blur = max(10, int(self._border_glow_max_blur * 0.5))
        flash_blur = self._border_glow_max_blur
        base_alpha = int(255 * self._border_glow_strength * 0.45)
        flash_alpha = int(255 * min(1.0, self._border_glow_strength * 1.25))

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

            pen = self._border_item.pen()
            grad = QLinearGradient(self.sceneRect().topLeft(), self.sceneRect().bottomRight())
            grad.setColorAt(0.0, QColor(r, g, b, a))
            grad.setColorAt(1.0, QColor(r, g, b, max(0, a - 40)))
            pen.setBrush(QBrush(grad))
            pen.setWidth(w)
            pen.setCosmetic(True)
            self._border_item.setPen(pen)

            if glow is not None:
                blur = int(base_blur + (flash_blur - base_blur) * t)
                alpha = int(base_alpha + (flash_alpha - base_alpha) * t)
                cc = QColor(BORDER_COLOR); cc.setAlpha(alpha)
                glow.setBlurRadius(blur); glow.setColor(cc)

        def on_finish():
            pen = QPen(BORDER_COLOR, BORDER_WIDTH); pen.setCosmetic(True)
            self._border_item.setPen(pen)
            if glow is not None:
                cc = QColor(BORDER_COLOR); cc.setAlpha(base_alpha)
                glow.setBlurRadius(base_blur); glow.setColor(cc)

        anim.valueChanged.connect(on_value)
        anim.finished.connect(on_finish)
        anim.start()
        self._border_anim = anim

    # ---------- iconos ----------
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

    def _create_menu_polygon(self, width, height, x_center):
        polygon = QPolygonF([QPointF(0, 0), QPointF(width, 0), QPointF(width - 20, height), QPointF(20, height)])
        self.menu_polygon = QGraphicsPolygonItem(polygon)
        self.menu_polygon.setBrush(QBrush(MENU_COLOR))
        self.menu_polygon.setZValue(0)
        self.menu_polygon.setPos(x_center, 0)
        self.menu_polygon.setAcceptHoverEvents(True)
        self.menu_polygon.setAcceptedMouseButtons(Qt.MouseButton.LeftButton)
        self.menu_polygon.hoverEnterEvent = lambda e: self.menu_polygon.setBrush(QBrush(MENU_COLOR_HOVER))
        self.menu_polygon.hoverLeaveEvent = lambda e: self.menu_polygon.setBrush(QBrush(MENU_COLOR))
        self.menu_polygon.mousePressEvent = lambda e: self.show_menu()
        self.scene.addItem(self.menu_polygon)

    def _create_menu_widget(self, width, height, x_center):
        self.menu_widget = DraggableMenu(width, height, self, show_bg=False)

        self._icon_cache = {
            "play": self.qta.icon('fa5s.play', color='white'),
            "pause": self.qta.icon('fa5s.pause', color='white'),
            "play_dis": self.qta.icon('fa5s.play', color='gray'),
            "pause_dis": self.qta.icon('fa5s.pause', color='gray'),
            "pdf_en": self.qta.icon('fa5s.file-pdf', color='white'),
            "pdf_dis": self.qta.icon('fa5s.file-pdf', color='gray'),
            "cam": self.qta.icon('fa5s.camera', color='white'),
            "cam_dis": self.qta.icon('fa5s.camera', color='gray'),
            "live": self.qta.icon('fa5s.eye', color='white'),
            "audit": self.qta.icon('fa5s.balance-scale', color='white'),
            "broom": self.qta.icon('fa5s.broom', color='white'),
            "angle_up": self.qta.icon('fa5s.angle-up', color='white'),
            "close": self.qta.icon('fa5s.times', color='white'),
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
            QPushButton{ background-color: rgba(255,193,7,255); color: white; border: none; border-radius: 6px; }
            QPushButton:hover{  background-color: rgba(255,193,7,230); }
            QPushButton:pressed{background-color: rgba(255,193,7,210); }
            QPushButton:disabled{background-color: rgba(255,193,7,110); color: rgba(255,255,255,150);}
        """)

        self.status_label = QLabel(DetectionStatus.PAUSED.value, self.menu_widget)
        self.status_label.setGeometry(36, 4, 310, 24)
        self.status_label.setAlignment(Qt.AlignmentFlag.AlignCenter)
        self.status_label.setStyleSheet("color:white;font-size:13pt;font-weight:bold;background:transparent;border:none;")

        self.clear_button  = self._create_button(self.menu_widget, "broom",   "Limpiar recuadros visibles",           329, base_style, self.on_clear_pressed)
        self.report_button = self._create_button(self.menu_widget, "pdf_dis", "Generar informe (Live/Auditoría)",    364, base_style, self.handle_report)
        self.report_button.setEnabled(False)
        self.toggle_button = self._create_button(self.menu_widget, "angle_up","Ocultar menú",                         399, base_style, self.hide_menu)
        self.capture_button= self._create_button(self.menu_widget, "cam",     "Capturar pantalla (Modo Auditoría)",  434, base_style, self.capture_audit_screen)
        self.pause_button  = self._create_button(self.menu_widget, "play",    "Pausar/Reanudar la detección (Live)", 434, base_style, self.toggle_detection)
        self.close_button  = self._create_button(self.menu_widget, "close",   "Cerrar aplicación",                    469, base_style, self.handle_close)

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

    def update_status(self, text):
        self.status_label.setText(text)
        self.current_status = text

    # ---------- tooltips detección ----------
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

    # ---------- LIVE ----------
    def pause_detection(self):
        self.running = False
        if self.live_thread:
            try: self.live_thread.pause()
            except Exception: pass
        self.update_status(DetectionStatus.PAUSED.value)
        self.pause_button.setIcon(self._icon_pix("play", BUTTON_ICON_SIZE))

    def resume_detection(self):
        if self._limit_reached:
            QMessageBox.information(self, "Aviso", DetectionStatus.LIMIT_REACHED.value)
            return
        if (self.live_thread is None) or (self.live_thread.isFinished()):
            self.live_thread = VigilanceThread(self.model, interval_ms=350, parent=None)
            self.live_thread.result_ready.connect(self.on_detections_ready)
            self.live_thread.error.connect(self._on_live_error)  # CAMBIO: manejar errores LIVE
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
        self.pause_button.setVisible(not audit)  # truco para mantener valor; pero evitamos complicaciones
        self.pause_button.setVisible(not audit)            # CAMBIO: línea clara (sustituye la anterior si molesta)
        self.clear_button.setVisible(not audit)

        if audit:
            self.pause_detection()
            if not self._report_active:                    # CAMBIO: no pisar estados del informe
                self.update_status(DetectionStatus.AUDIT_WAITING.value)
            self._ensure_audit_worker_started()
        else:
            if not self._report_active:                    # CAMBIO
                self.update_status(DetectionStatus.PAUSED.value)

        self._update_report_button_state()
        self._update_mode_button_ui()

    # ---------- AUDIT (cola + encolado) ----------
    def _ensure_audit_worker_started(self):
        if self._audit_worker is not None:
            return
        self._audit_thread = QThread()
        self._audit_thread.setObjectName("AuditQueueThread")
        self._audit_worker = AuditQueueWorker(
            device=self.device,
            checkpoint_path=self.checkpoint_path,
            num_classes=15,
            text_model_name="bert-base-multilingual-cased",
            use_trocr=False,
            trocr_dir=""
        )
        self._audit_worker.moveToThread(self._audit_thread)

        self._audit_thread.started.connect(self._audit_worker.start_worker)
        self._audit_worker.ready.connect(lambda: _log("[audit] worker ready"))
        self._audit_worker.error.connect(self._on_audit_error)
        self._audit_worker.queue_empty.connect(self._on_audit_queue_empty)
        self._audit_worker.processed.connect(self._on_audit_processed)

        self.enqueue_to_audit.connect(self._audit_worker.enqueue, Qt.ConnectionType.QueuedConnection)

        self._audit_thread.finished.connect(self._audit_worker.deleteLater)
        self._audit_thread.finished.connect(lambda: _log("[audit] thread finished"))
        self._audit_thread.start()

    def capture_audit_screen(self):
        if self._limit_reached:
            QMessageBox.information(self, "Aviso", DetectionStatus.LIMIT_REACHED.value)
            return
        if self.detection_mode != DetectionMode.AUDIT:
            return
        import mss
        from PIL import Image

        self.update_status(DetectionStatus.AUDIT_CAPTURED.value)
        try:
            with mss.mss() as sct:
                raw = sct.grab(sct.monitors[1])   # BGRA
            bgra  = np.array(raw)
            rgb   = bgra[..., :3][:, :, ::-1]     # BGRA→RGB
            pil_img = Image.fromarray(rgb, mode="RGB")

            self.audit_captures.append(pil_img)
            self.audit_started = True

            self._ensure_audit_worker_started()
            self._audit_seq += 1
            seq = self._audit_seq
            self.enqueue_to_audit.emit(pil_img, seq)

            self._audit_pending += 1
            self._update_report_button_state()

            self.update_status_wait(DetectionStatus.AUDIT_CAPTURED.value)
            self.flash_border()

            self._cap_events += 1
            self._check_limit_and_lock_if_needed()
            self._update_mode_button_ui()
        except Exception as e:
            QMessageBox.critical(self, "Error de captura", f"No se pudo capturar la pantalla.\n\n{e}")
            if not self._report_active:  # CAMBIO: no pisar estados de informe
                self.update_status(DetectionStatus.AUDIT_WAITING.value)

    def _on_audit_processed(self, seq_id: int, result_tuple):
        pil_img, detecciones = result_tuple
        self.informe_data.append((pil_img, detecciones))
        if self._audit_pending > 0:
            self._audit_pending -= 1
        self._update_report_button_state()
        _log(f"[audit] procesada captura #{seq_id}; pendientes={self._audit_pending}")

    def _on_audit_queue_empty(self):
        self._audit_pending = 0
        self._update_report_button_state()
        _log("[audit] cola vacía")

    def _on_audit_error(self, message: str):
        QMessageBox.critical(self, "Error en auditoría", message)
        if not self._report_active:  # CAMBIO
            self.update_status(DetectionStatus.AUDIT_ERROR.value)
        self._update_report_button_state()

    # ---------- Informe ----------
    def _guard_report_status(self):
        """CAMBIO: wrapper para evitar que AUDIT sobrescriba estados de informe."""
        if self._report_active:
            return False
        return True

    def _set_report_active(self, active: bool):
        """CAMBIO: marca/unmarca estado de informe para proteger la barra de estado."""
        self._report_active = bool(active)

    def _update_report_button_state(self):
        """
        CAMBIO (regla final):
        - LIVE  → habilitar si hay ≥1 entrada en informe_data.
        - AUDIT → habilitar desde la primera captura (pending>0) o si ya hay datos.
                  Si hay pending>0, el click avisará y NO generará todavía.
        Además:
        - Si _report_active=True no cambiamos el status_label desde aquí.
        - Si estamos en AUDIT y pending>0 → status = AUDIT_PENDING
          Else en AUDIT sin pending → AUDIT_WAITING
        """
        if self.detection_mode == DetectionMode.LIVE:
            can_report = (len(self.informe_data) > 0)
        else:
            can_report = (self._audit_pending > 0) or (len(self.informe_data) > 0)

        self.report_button.setEnabled(can_report)
        self.report_button.setIcon(self._icon_pix("pdf_en" if can_report else "pdf_dis", BUTTON_ICON_SIZE))

        # Actualiza la status bar solo si no hay informe activo
        if not self._report_active and self.detection_mode == DetectionMode.AUDIT:
            if self._audit_pending > 0:
                self.update_status(DetectionStatus.AUDIT_PENDING.value)
            else:
                self.update_status(DetectionStatus.AUDIT_WAITING.value)

    def handle_report(self):
        # LIVE
        if self.detection_mode == DetectionMode.LIVE:
            if not self.informe_data:
                QMessageBox.information(self, "Informe (Live)", "Aún no hay detecciones en runtime para exportar.")
                return
            self._choose_and_start_report()
            return

        # AUDIT: el botón puede estar activo aunque haya pendientes → avisamos
        if self._audit_pending > 0:
            QMessageBox.information(
                self, "Procesando",
                f"Todavía hay {self._audit_pending} captura(s) en proceso. "
                "El informe estará disponible cuando termine(n)."
            )
            return

        if not self.informe_data:
            QMessageBox.information(self, "Modo Auditoría", "No hay resultados procesados aún.")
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

    def _start_report_generation(self, filepath: str):
        if self._report_thread and self._report_thread.isRunning():
            return
        self._set_report_active(True)  # CAMBIO: proteger estados mientras se genera
        self.update_status(DetectionStatus.REPORT_GENERATING.value)
        self._set_controls_enabled(False)
        QApplication.setOverrideCursor(Qt.CursorShape.BusyCursor)

        # Firma real: ReportThread(informe_data, filepath, mode)  # CAMBIO
        self._report_thread = ReportThread(self.informe_data.copy(), filepath, self.detection_mode.value, parent=None)
        self._report_thread.started.connect(lambda: print("[overlay] ReportThread started"))
        self._report_thread.finished.connect(self._on_report_finished)
        self._report_thread.error.connect(self._on_report_error)
        self._report_thread.finished.connect(lambda: setattr(self, "_report_thread", None))
        self._report_thread.error.connect(lambda: setattr(self, "_report_thread", None))
        self._report_thread.start()

    def _on_report_finished(self, path: str):
        QApplication.restoreOverrideCursor()
        self._set_controls_enabled(True)
        self.update_status_special(DetectionStatus.REPORT_READY.value)
        self._set_report_active(False)  # CAMBIO: volver a permitir estados AUDIT

    def _on_report_error(self, message: str):
        QApplication.restoreOverrideCursor()
        self._set_controls_enabled(True)
        # CAMBIO: usa REPORT_ERROR si algo falla
        self.update_status_special(DetectionStatus.REPORT_ERROR.value)
        self._set_report_active(False)
        QMessageBox.critical(self, "Error al generar el PDF", message)

    def _set_controls_enabled(self, enabled: bool):
        for w in (self.mode_button, self.report_button, self.pause_button,
                  self.capture_button, self.toggle_button, self.close_button):
            if w is not None:
                w.setEnabled(enabled)
        try:
            if self.pause_button.isVisible():
                icon_key = ("pause" if self.running else "play") if enabled else ("pause_dis" if self.running else "play_dis")
                self.pause_button.setIcon(self._icon_pix(icon_key, BUTTON_ICON_SIZE))
        except Exception:
            pass
        try:
            if self.capture_button.isVisible():
                icon_key = "cam" if enabled else "cam_dis"
                self.capture_button.setIcon(self._icon_pix(icon_key, BUTTON_ICON_SIZE))
        except Exception:
            pass

    # ---------- modelo ----------
    def load_model(self):
        import torch
        from train.model import MultimodalFasterRCNN_EfficientB0

        ckpt_sd = None
        if os.path.exists(self.checkpoint_path):
            try:
                ckpt_raw = torch.load(self.checkpoint_path, map_location=self.device)
                if isinstance(ckpt_raw, dict):
                    for k in ("model_state_dict", "state_dict", "model", "weights"):
                        if k in ckpt_raw and isinstance(ckpt_raw[k], dict):
                            ckpt_sd = ckpt_raw[k]; break
                    if ckpt_sd is None:
                        ckpt_sd = {k: v for k, v in ckpt_raw.items() if hasattr(v, "size")}
                else:
                    ckpt_sd = {}
            except Exception as e:
                QMessageBox.critical(self, "Error al cargar el checkpoint", str(e)); ckpt_sd = None

        text_model_name = "bert-base-multilingual-cased"

        def _strip(k: str) -> str:
            for p in ("module.", "model.", "net.", "network."):
                if k.startswith(p):
                    return k[len(p):]
            return k

        inferred_vocab = None
        if ckpt_sd:
            candidates = [k for k in ckpt_sd.keys() if k.endswith("embeddings.word_embeddings.weight")]
            if candidates:
                t = ckpt_sd[candidates[0]]
                try: inferred_vocab = int(t.size(0))
                except Exception: inferred_vocab = None

        if inferred_vocab in VOCAB2BERT:
            text_model_name = VOCAB2BERT[inferred_vocab]
            _log(f"Checkpoint sugiere vocab_size={inferred_vocab} → usando '{text_model_name}'")

        self.model = MultimodalFasterRCNN_EfficientB0(
            num_classes=15, text_model_name=text_model_name, init_detector=True
        ).to(self.device)

        if ckpt_sd is None:
            QMessageBox.warning(self, "Checkpoint no encontrado",
                                f"No se encontró el checkpoint en:\n{os.path.abspath(self.checkpoint_path)}\n"
                                "El modelo se usará con pesos por defecto.")
            self.model.eval(); return

        sd_raw = {_strip(k): v for k, v in ckpt_sd.items()}
        remap = [
            ("visual_encoder.", "vision_encoder."), ("image_encoder.", "vision_encoder."),
            ("backbone.", "vision_encoder."), ("language_encoder.", "text_encoder."), ("bert.", "text_encoder.")
        ]
        new_sd = {}
        for k, v in sd_raw.items():
            nk = k
            for a, b in remap:
                if nk.startswith(a): nk = nk.replace(a, b, 1)
            for anchor in ("vision_encoder.", "text_encoder.", "mm_head.", "detector.", "rpn.", "roi_heads."):
                if anchor in nk and not nk.startswith(anchor):
                    nk = nk[nk.index(anchor):]; break
            new_sd[nk] = v

        model_sd = self.model.state_dict()
        filtered_sd = {k: v for k, v in new_sd.items()
                       if (k in model_sd and hasattr(v, "shape") and v.shape == model_sd[k].shape)}
        missing, unexpected = self.model.load_state_dict(filtered_sd, strict=False)
        _log(f"Checkpoint cargado (missing={len(missing)}, unexpected={len(unexpected)})")
        self.model.eval()

    # ---------- LIVE resultados ----------
    def on_detections_ready(self, data):
        # Ajuste adaptativo de intervalo
        min_interval = 100; max_interval = 2000
        elapsed = data.get('elapsed', 350)
        intervalo_nuevo = int(max(min_interval, min(max_interval, elapsed + 20)))
        try:
            if self.live_thread:
                if hasattr(self.live_thread, "update_interval"): self.live_thread.update_interval(intervalo_nuevo)
                elif hasattr(self.live_thread, "set_interval"):  self.live_thread.set_interval(intervalo_nuevo)
        except Exception as e:
            _log(f"Error ajustando intervalo LIVE: {e}")

        result = data['result']
        if not self.running or self.current_status == DetectionStatus.PAUSED.value:
            return
        if "no_regions" in result:
            self._update_report_button_state()  # no desactivar informe si ya hubo detecciones
            self.update_status_wait(DetectionStatus.NO_REGIONS.value)
            self.last_detections = None
            self.clear_overlay()
            return

        pil_img, detecciones = result
        if self.last_detections == detecciones:
            return

        self.last_detections = detecciones
        self.clear_overlay()

        # Registrar para informe y activar botón (LIVE)
        self.informe_data.append((pil_img.copy(), detecciones.copy()))
        self._update_report_button_state()

        scene_w = max(1.0, self.scene.width())
        scene_h = max(1.0, self.scene.height())
        scale_x = pil_img.size[0] / scene_w
        scale_y = pil_img.size[1] / scene_h

        for priority, ((x1, y1, x2, y2), label, conf, text) in enumerate(detecciones[::-1]):
            x1_corr = x1 / scale_x; y1_corr = y1 / scale_y
            x2_corr = x2 / scale_x; y2_corr = y2 / scale_y
            box = DetectionBox((x1_corr, y1_corr, x2_corr - x1_corr, y2_corr - y1_corr), label, conf, view=self)
            box.setZValue(priority)
            self.scene.addItem(box)
            self.boxes.append(box)

        self.update_status_wait(DetectionStatus.DETECTED.value)
        if detecciones:
            self._det_events += 1
            self._check_limit_and_lock_if_needed()

    # ---------- manejo de errores LIVE ----------
    @pyqtSlot(str)               # CAMBIO
    def _on_live_error(self, message: str):
        QMessageBox.warning(self, "Error en detección", message)
        self.update_status_special(DetectionStatus.DETECTION_ERROR.value)  # CAMBIO

    # ---------- estados temporizados ----------
    def update_status_wait(self, status, wait_time=None):
        if status in (DetectionStatus.DETECTED.value, DetectionStatus.NO_REGIONS.value, DetectionStatus.AUDIT_CAPTURED.value):
            wait_time = 2000; self.flash_border()
        else:
            wait_time = 1000 if wait_time is None else wait_time
        self.update_status(status)
        QTimer.singleShot(
            wait_time,
            lambda: self.update_status(
                DetectionStatus.THINKING.value if (self.running and self.detection_mode == DetectionMode.LIVE)
                else (DetectionStatus.AUDIT_WAITING.value if (self.detection_mode == DetectionMode.AUDIT and not self._report_active) else DetectionStatus.PAUSED.value)  # CAMBIO
            )
        )

    def update_status_special(self, text, delay=None):
        """
        Muestra un estado “especial” (p.ej. REPORT_READY / REPORT_ERROR / REPORT_CANCELLED)
        durante un tiempo breve y luego vuelve al estado normal del modo actual.
        """
        delay = (1000 if text in (
            DetectionStatus.REPORT_READY.value,
            DetectionStatus.REPORT_CANCELLED.value,
            DetectionStatus.REPORT_ERROR.value             # CAMBIO
        ) else 2000) if delay is None else delay
        self.update_status(text)
        QTimer.singleShot(
            delay,
            lambda: self.update_status(
                DetectionStatus.THINKING.value if (self.running and self.detection_mode == DetectionMode.LIVE)
                else (DetectionStatus.AUDIT_WAITING.value if (self.detection_mode == DetectionMode.AUDIT and not self._report_active) else DetectionStatus.PAUSED.value)  # CAMBIO
            )
        )

    # ---------- parada limpia / cierre ----------
    def _ensure_threads_stopped(self):
        lt = getattr(self, "live_thread", None)
        if lt:
            try: lt.pause(); lt.request_stop(); lt.wait(60000)
            except Exception: pass
        self.live_thread = None

        if self._audit_worker is not None:
            try:
                QMetaObject.invokeMethod(self._audit_worker, "request_stop", Qt.ConnectionType.QueuedConnection)
            except Exception:
                pass
        if self._audit_thread:
            try:
                self._audit_thread.quit()
                if not self._audit_thread.wait(15000):
                    self._audit_thread.terminate(); self._audit_thread.wait(2000)
            except Exception:
                pass
        self._audit_thread = None
        self._audit_worker = None

        rt = getattr(self, "_report_thread", None)
        if rt:
            try:
                rt.request_stop()
                if not rt.wait(30000):
                    rt.terminate(); rt.wait(2000)
            except Exception:
                pass
        self._report_thread = None

    def handle_close(self):
        if self._report_thread and self._report_thread.isRunning():
            r = QMessageBox.question(
                self, "Informe en curso",
                "Se está generando el informe.\n¿Deseas esperar a que termine?\n"
                "Si eliges 'No', se forzará la detención.",
                QMessageBox.StandardButton.Yes | QMessageBox.StandardButton.No,
                QMessageBox.StandardButton.Yes
            )
            if r == QMessageBox.StandardButton.Yes:
                return
        self.update_status(DetectionStatus.CLOSING.value)  # CAMBIO: usa CLOSING
        self.hide()
        self._ensure_threads_stopped()
        QApplication.quit()

    def closeEvent(self, event):
        self.hide()
        if self._report_thread and self._report_thread.isRunning():
            QMessageBox.information(self, "Informe en curso", "No se puede cerrar mientras se genera el informe. Usa el botón 'Cerrar' si quieres forzar.")
            event.ignore(); return
        self._ensure_threads_stopped()
        super().closeEvent(event)

    # ---------- límite ----------
    def _check_limit_and_lock_if_needed(self):
        if self._limit_reached:
            return
        if max(self._det_events, self._cap_events) >= MAX_DETECTIONS:
            self._limit_reached = True
            if self.running: self.pause_detection()
            self.update_status(DetectionStatus.LIMIT_REACHED.value)
            if self.detection_mode == DetectionMode.LIVE:
                self.pause_button.setEnabled(False); self.pause_button.setIcon(self._icon_pix("play_dis", BUTTON_ICON_SIZE))
            else:
                self.capture_button.setEnabled(False)
