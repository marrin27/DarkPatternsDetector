# components.py
"""
Componentes gráficos reutilizables para la interfaz de detección de dark patterns.
"""

from __future__ import annotations
from typing import Optional

from PyQt6.QtCore import Qt, QPoint, QRect, QRectF, pyqtSignal
from PyQt6.QtGui  import QBrush, QColor, QPen, QPainter, QGuiApplication
from PyQt6.QtWidgets import (
    QApplication, QGraphicsRectItem, QWidget, QLabel, QCheckBox, QHBoxLayout
)

from config.constants import (
    BORDER_COLOR, BOX_BG_COLOR, HOVER_COLOR, LABELS, LABEL_DESCRIPTIONS,
    PRIMARY_COLOR, PRIMARY_COLOR_H, TOOLTIP_BG_COLOR, TOOLTIP_BORDER, TOOLTIP_FONT
)

# ----------------------------------------------------------------------

class DetectionBox(QGraphicsRectItem):
    """Bounding-box con estilo coherente y hover con tooltip."""
    all_boxes: list["DetectionBox"] = []

    def __init__(
        self,
        rect: tuple,
        label,                     # admite int (id) o str (nombre)
        confidence: float,
        ocr_text: Optional[str] = None,
        view=None,
    ):
        super().__init__(QRectF(*rect))
        self.setAcceptHoverEvents(True)
        self.setAcceptedMouseButtons(Qt.MouseButton.NoButton)
        self.setFlag(QGraphicsRectItem.GraphicsItemFlag.ItemIsSelectable, False)

        self.default_pen = QPen(BORDER_COLOR, 3)
        self.hover_pen   = QPen(HOVER_COLOR, 3)
        self.setBrush(QBrush(BOX_BG_COLOR))
        self.setPen(self.default_pen)

        self.label       = label
        self.confidence  = confidence
        self.ocr_text    = ocr_text or ""
        self._hover      = False
        self.view        = view
        self.setToolTip("")  # Usamos CustomTooltip del overlay, no el QToolTip nativo

        DetectionBox.all_boxes.append(self)

    def area(self):
        r = self.rect()
        return r.width() * r.height()

    def set_hover(self, active: bool):
        if active and not self._hover:
            self.setPen(self.hover_pen)
            self._hover = True
            if self.view:
                self.view.show_detection_tooltip(self)
        elif not active and self._hover:
            self.setPen(self.default_pen)
            self._hover = False
            if self.view:
                self.view.hide_detection_tooltip()

    def hoverEnterEvent(self, event):
        if self.view:
            self.set_hover(True)
        event.ignore()

    def hoverLeaveEvent(self, event):
        if self.view:
            self.set_hover(False)
        event.ignore()

# ----------------------------------------------------------------------

class DraggableMenu(QWidget):
    """
    Menú flotante arrastrable.
    """
    def __init__(self, width: int, height: int, view_reference, *, show_bg: bool = True):
        super().__init__()
        self.setFixedSize(width, height)
        self.dragging  = False
        self.last_pos  = QPoint()
        self.view      = view_reference
        self.show_bg   = show_bg

        if self.show_bg:
            self._apply_styles(PRIMARY_COLOR)
        else:
            self.setAttribute(Qt.WidgetAttribute.WA_TranslucentBackground)
            self.setStyleSheet("background: transparent;")

    def _apply_styles(self, color: QColor):
        self.setStyleSheet(f"""
            background: {color.name(QColor.HexArgb)};
            border-radius: 24px;
        """)

    def mousePressEvent(self, event):
        if event.button() == Qt.MouseButton.LeftButton:
            self.dragging = True
            self.last_pos = event.globalPosition().toPoint()
            self.setCursor(Qt.CursorShape.ClosedHandCursor)

    def mouseMoveEvent(self, event):
        if self.dragging:
            current  = event.globalPosition().toPoint()
            dx       = current.x() - self.last_pos.x()
            new_x    = self.view.menu_proxy.pos().x() + dx

            screen_w = QApplication.primaryScreen().geometry().width()
            new_x    = max(0, min(new_x, screen_w - self.width()))

            # Mueve menú y polígono
            self.view.menu_proxy.setX(new_x)
            if hasattr(self.view, "menu_polygon"):
                self.view.menu_polygon.setX(new_x)

            # Sincroniza el toggle externo para mantenerlo "a un lado del menú"
            if hasattr(self.view, "sync_mode_toggle_x"):
                self.view.sync_mode_toggle_x(new_x + self.width())

            self.last_pos = current

    def mouseReleaseEvent(self, event):
        self.dragging = False
        self.setCursor(Qt.CursorShape.ArrowCursor)

    def enterEvent(self, event):
        if self.show_bg:
            self._apply_styles(PRIMARY_COLOR_H)
        if hasattr(self.view, "menu_polygon"):
            self.view.menu_polygon.setBrush(QBrush(PRIMARY_COLOR_H))
        super().enterEvent(event)

    def leaveEvent(self, event):
        if self.show_bg:
            self._apply_styles(PRIMARY_COLOR)
        if hasattr(self.view, "menu_polygon"):
            self.view.menu_polygon.setBrush(QBrush(PRIMARY_COLOR))
        super().leaveEvent(event)

# ----------------------------------------------------------------------

class CustomTooltip(QLabel):
    """
    Tooltip avanzado con borde ámbar y posicionamiento robusto:
    - Nunca se sale de la pantalla (usa availableGeometry por monitor).
    - Selecciona arriba/abajo/derecha/izquierda en ese orden preferente.
    - Si ninguna posición cabe al 100%, elige la de mayor área visible y
      la clampa dentro del área disponible del monitor.
    """
    GAP = 8           # separación respecto al elemento origen
    MARGIN = 2        # margen de seguridad al borde de pantalla

    def __init__(self, parent=None):
        super().__init__(parent)
        self.setWindowFlags(Qt.WindowType.ToolTip | Qt.WindowType.FramelessWindowHint)
        self.setWordWrap(True)
        self.setStyleSheet(f"""
            QLabel {{
                background: {TOOLTIP_BG_COLOR};
                color: #fff8e1;
                border: 2px solid {TOOLTIP_BORDER.name()};
                border-radius: 7px;
                padding: 2px 11px;
                font-size: 10pt;
                font-family: "{TOOLTIP_FONT}";
                min-width: 400px;
                max-width: 800px;
            }}
            b    {{ font-weight: bold; color: #ffd740; font-size: 10.6pt; }}
            span {{ font-size: 9.5pt; color: #fffde7; }}
            p    {{ font-size: 9pt; color: #ffe57f; margin: 3px 0 2px; }}
        """)
        self.hide()

    # --------- helpers de geometría ----------
    @staticmethod
    def _rect_area(r: QRect) -> int:
        return max(0, r.width()) * max(0, r.height())

    @classmethod
    def _intersection(cls, a: QRect, b: QRect) -> QRect:
        x1 = max(a.left(),   b.left())
        y1 = max(a.top(),    b.top())
        x2 = min(a.right(),  b.right())
        y2 = min(a.bottom(), b.bottom())
        if x2 < x1 or y2 < y1:
            return QRect(0, 0, 0, 0)
        return QRect(x1, y1, x2 - x1 + 1, y2 - y1 + 1)

    def _available_screen_rect(self, anchor: QRect) -> QRect:
        """
        Devuelve el rect 'availableGeometry' del monitor donde está el centro del anchor.
        Fallbacks robustos: widget.screen() -> QGuiApplication.screenAt() -> primaryScreen()
        """
        # 1) Intentar con el monitor donde está el centro del rect preferente
        center = anchor.center()
        scr = QGuiApplication.screenAt(center)
        if scr is None:
            # 2) Intentar el screen asociado a este tooltip
            scr = self.screen()
        if scr is None:
            # 3) Fallback: monitor principal
            scr = QApplication.primaryScreen()
        geo = scr.availableGeometry() if scr is not None else QApplication.primaryScreen().availableGeometry()
        # Añadimos un margen de seguridad
        return QRect(
            geo.left()   + self.MARGIN,
            geo.top()    + self.MARGIN,
            geo.width()  - 2 * self.MARGIN,
            geo.height() - 2 * self.MARGIN
        )

    def _candidate_positions(self, anchor: QRect, avail: QRect) -> list[QRect]:
        """
        Genera las 4 posiciones candidatas en orden preferente:
        1) Arriba centrado
        2) Abajo centrado
        3) Derecha centrado verticalmente
        4) Izquierda centrado verticalmente
        """
        w, h = self.width(), self.height()
        cx = anchor.left() + (anchor.width() - w) // 2
        # Arriba
        above = QRect(cx, anchor.top() - h - self.GAP, w, h)
        # Abajo
        below = QRect(cx, anchor.bottom() + self.GAP, w, h)
        # Derecha
        right = QRect(anchor.right() + self.GAP, anchor.top() + (anchor.height() - h) // 2, w, h)
        # Izquierda
        left  = QRect(anchor.left() - w - self.GAP, anchor.top() + (anchor.height() - h) // 2, w, h)

        return [above, below, right, left]

    def _best_fit_rect(self, candidates: list[QRect], avail: QRect) -> QRect:
        """
        Selecciona la mejor colocación:
        - Si alguna cabe completa en 'avail', elige la primera en orden.
        - Si no, elige la de mayor intersección visible y luego la clampa dentro de 'avail'.
        """
        full_fits = [c for c in candidates if avail.contains(c)]
        if full_fits:
            return full_fits[0]

        # Elegir por área visible máxima
        best = candidates[0]
        best_area = -1
        for c in candidates:
            inter = self._intersection(c, avail)
            area = self._rect_area(inter)
            if area > best_area:
                best_area = area
                best = c

        # Clampear dentro de la pantalla disponible
        x = min(max(best.left(),  avail.left()),  avail.right()  - best.width()  + 1)
        y = min(max(best.top(),   avail.top()),   avail.bottom() - best.height() + 1)
        return QRect(x, y, best.width(), best.height())

    # --------- API pública ----------
    def show_tooltip(self, html: str, prefer_rect: QRect):
        """
        Muestra el tooltip usando el mejor acomodo posible según el rect de referencia
        (prefer_rect) y el área disponible del monitor correspondiente.
        """
        self.setText(html)
        self.adjustSize()

        # Rect disponible del monitor adecuado
        avail = self._available_screen_rect(prefer_rect)

        # Generar candidatos y escoger el mejor
        candidates = self._candidate_positions(prefer_rect, avail)
        chosen = self._best_fit_rect(candidates, avail)

        self.move(chosen.topLeft())
        self.show()

    def hide_tooltip(self):
        self.hide()

# ----------------------------------------------------------------------

class ModeToggle(QWidget):
    """
    Toggle real (checkable) para alternar LIVE/AUDIT.
    Clickable en *toda* el área del widget (no sólo en el checkbox interno).
    Pensado para usarse en un QGraphicsProxyWidget fuera del menú.
    """
    toggled = pyqtSignal(bool)  # True => AUDIT, False => LIVE

    def __init__(self, parent=None):
        super().__init__(parent)
        self.setAttribute(Qt.WidgetAttribute.WA_TranslucentBackground)
        self.setCursor(Qt.CursorShape.PointingHandCursor)
        self.setFocusPolicy(Qt.FocusPolicy.StrongFocus)

        # Checkbox "lógico": nos sirve de estado y señal, pero no recibe el click
        self.switch = QCheckBox(self)
        self.switch.setAttribute(Qt.WidgetAttribute.WA_TransparentForMouseEvents)
        self.switch.setChecked(False)  # False=LIVE, True=AUDIT
        self.switch.stateChanged.connect(self._emit_toggled)

        self.mode_label = QLabel("LIVE", self)
        self.mode_label.setAlignment(Qt.AlignmentFlag.AlignVCenter | Qt.AlignmentFlag.AlignLeft)
        self.mode_label.setStyleSheet("color:white;font-weight:bold;")

        lay = QHBoxLayout(self)
        lay.setContentsMargins(6, 2, 6, 2)
        lay.setSpacing(8)
        lay.addWidget(self.mode_label)
        lay.addWidget(self.switch, alignment=Qt.AlignmentFlag.AlignVCenter)

        # Ocultamos el indicador por defecto del checkbox
        self.setStyleSheet("""
            QCheckBox::indicator { width: 0px; height: 0px; }
            QCheckBox { background: transparent; }
        """)

        self.setFixedSize(140, 28)

    # API
    def set_mode(self, audit: bool):
        self.switch.blockSignals(True)
        self.switch.setChecked(audit)
        self.mode_label.setText("AUDIT" if audit else "LIVE")
        self.switch.blockSignals(False)
        self.update()

    # Señal pública
    def _emit_toggled(self, state: int):
        self.mode_label.setText("AUDIT" if state else "LIVE")
        self.toggled.emit(bool(state))

    # Interacción en toda el área
    def mousePressEvent(self, event):
        self.switch.setChecked(not self.switch.isChecked())
        self.update()
        super().mousePressEvent(event)

    def keyPressEvent(self, event):
        if event.key() in (Qt.Key.Key_Space, Qt.Key.Key_Return, Qt.Key.Key_Enter):
            self.switch.setChecked(not self.switch.isChecked())
            self.update()
        else:
            super().keyPressEvent(event)

    # Render del "switch" tipo píldora
    def paintEvent(self, event):
        painter = QPainter(self)
        painter.setRenderHint(QPainter.RenderHint.Antialiasing)

        pill_rect = QRectF(self.width() - 58, 6, 48, 16)
        # color depende del estado
        if self.switch.isChecked():
            # AUDIT -> ámbar
            bg = QColor(255, 193, 7, 220)
        else:
            # LIVE -> azul primario
            bg = QColor(34, 113, 179, 220)
        painter.setPen(Qt.PenStyle.NoPen)
        painter.setBrush(QBrush(bg))
        painter.drawRoundedRect(pill_rect, 8, 8)

        # knob
        knob_x = pill_rect.left() + (pill_rect.width() - 14 - 2 if self.switch.isChecked() else 2)
        knob_rect = QRectF(knob_x, pill_rect.top() + 2, 14, 12)
        painter.setBrush(QBrush(Qt.GlobalColor.white))
        painter.drawRoundedRect(knob_rect, 6, 6)

        super().paintEvent(event)
