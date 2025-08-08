"""
Componentes gráficos reutilizables para la interfaz de detección de dark patterns.
Consistentes, claros y adaptados al contexto del sistema.
"""
from __future__ import annotations
from typing import List, Optional

from PyQt6.QtCore import Qt, QPoint, QRectF, QRect
from PyQt6.QtGui import QBrush, QColor, QPen, QCursor, QFont
from PyQt6.QtWidgets import (
    QToolTip, QApplication, QGraphicsRectItem, QWidget, QLabel
)

from .constants import LABELS, LABEL_DESCRIPTIONS

# === PALETA DE COLORES Y ESTILO GLOBAL ===
PRIMARY_COLOR    = QColor(34, 113, 179, 180)    # Fondo menú
PRIMARY_COLOR_H  = QColor(34, 113, 179, 220)    # Hover menú
BORDER_COLOR     = QColor(255, 224, 178, 255)   # Bordes cajas
HOVER_COLOR      = QColor(255, 224,  50, 255)   # Hover cajas
BOX_BG_COLOR     = QColor(255, 224, 178, 50)    # Fondo caja
TOOLTIP_BG_COLOR = "rgba(30, 30, 35, 225)"      # Fondo tooltip
TOOLTIP_BORDER   = "#FFC107"
TOOLTIP_FONT     = "'Segoe UI', Arial, sans-serif"

def _get_label(idx: int) -> str:
    return LABELS.get(idx, "Sin etiqueta")

def _get_label_desc(idx: int) -> str:
    return LABEL_DESCRIPTIONS.get(idx, "")

class DetectionBox(QGraphicsRectItem):
    """
    Representa una región detectada (bounding box) en la interfaz.
    Incluye estilo consistente, hover y tooltip.
    """
    all_boxes = []

    def __init__(self, rect: tuple, label: int, confidence: float, ocr_text: Optional[str]=None, view=None):
        super().__init__(QRectF(*rect))
        self.setAcceptHoverEvents(True)
        self.setAcceptedMouseButtons(Qt.MouseButton.NoButton)
        self.setFlag(QGraphicsRectItem.GraphicsItemFlag.ItemIsSelectable, False)
        self.default_pen = QPen(BORDER_COLOR, 3)
        self.hover_pen   = QPen(HOVER_COLOR, 3)
        self.setBrush(QBrush(BOX_BG_COLOR))
        self.setPen(self.default_pen)
        self.label = label
        self.confidence = confidence
        self.ocr_text = ocr_text or ""
        self._hover = False
        self.view = view
        DetectionBox.all_boxes.append(self)

    def area(self):
        rect = self.rect()
        return rect.width() * rect.height()

    def set_hover(self, active: bool):
        """Cambia el estado visual del borde y muestra/oculta el tooltip."""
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

    def sceneEventFilter(self, watched, event):
        # Si en el futuro hay filtros por evento, van aquí
        return False

class DraggableMenu(QWidget):
    """
    Menú flotante y arrastrable, con opacidad variable en hover.
    Visualmente robusto y preparado para expandirse con nuevos controles.
    """
    def __init__(self, width: int, height: int, view_reference):
        super().__init__()
        self.setFixedSize(width, height)
        self.dragging = False
        self.offset = QPoint()
        self.view = view_reference
        self.setStyleSheet(f"""
            background: {PRIMARY_COLOR.name(QColor.HexArgb)};
            border-top-left-radius: 24px;
            border-top-right-radius: 24px;
            border-bottom-left-radius: 24px;
            border-bottom-right-radius: 10px;
            box-shadow: 0 2px 18px 2px rgba(0,0,0,0.10);
        """)

    def mousePressEvent(self, event):
        if event.button() == Qt.MouseButton.LeftButton:
            self.dragging = True
            self.offset = event.globalPosition().toPoint() - self.view.menu_proxy.pos().toPoint()

    def mouseMoveEvent(self, event):
        if self.dragging:
            new_x = (event.globalPosition().toPoint() - self.offset).x()
            new_x = max(0, min(new_x, QApplication.primaryScreen().geometry().width() - self.width()))
            self.view.menu_proxy.setPos(new_x, 0)
            if hasattr(self.view, "menu_polygon"):
                self.view.menu_polygon.setPos(new_x, 0)

    def mouseReleaseEvent(self, event):
        self.dragging = False

    def enterEvent(self, event):
        if hasattr(self.view, "menu_polygon"):
            self.view.menu_polygon.setBrush(QBrush(PRIMARY_COLOR_H))
        self.setStyleSheet(self.styleSheet().replace(PRIMARY_COLOR.name(QColor.HexArgb), PRIMARY_COLOR_H.name(QColor.HexArgb)))
        super().enterEvent(event)

    def leaveEvent(self, event):
        if hasattr(self.view, "menu_polygon"):
            self.view.menu_polygon.setBrush(QBrush(PRIMARY_COLOR))
        self.setStyleSheet(self.styleSheet().replace(PRIMARY_COLOR_H.name(QColor.HexArgb), PRIMARY_COLOR.name(QColor.HexArgb)))
        super().leaveEvent(event)

class CustomTooltip(QLabel):
    """
    Tooltip visual avanzado para mostrar información detallada sobre detecciones.
    Admite HTML, wordwrap y se posiciona de forma inteligente.
    """
    def __init__(self, parent=None):
        super().__init__(parent)
        self.setWindowFlags(Qt.WindowType.ToolTip | Qt.WindowType.FramelessWindowHint)
        self.setWordWrap(True)
        self.setStyleSheet(f"""
            QLabel {{
                background: {TOOLTIP_BG_COLOR};
                color: #fff8e1;
                border: 2px solid {TOOLTIP_BORDER};
                border-radius: 7px;
                padding: 2px 11px 2px 11px;
                font-size: 10pt;
                font-family: {TOOLTIP_FONT};
                min-width: 400px;
                max-width: 800px;
            }}
            b {{ font-weight: bold; color: #ffd740; font-size: 10.6pt; }}
            span {{ font-size: 9.5pt; color: #fffde7; }}
            p {{ font-size: 9pt; color: #ffe57f; margin-top: 3px; margin-bottom: 2px;}}
        """)
        self.hide()

    def show_tooltip(self, html: str, prefer_rect: QRect):
        self.setText(html)
        self.adjustSize()
        box_geom = prefer_rect
        screen = self.screen().geometry()
        x = int(box_geom.left() + (box_geom.width() - self.width()) / 2)
        y = int(box_geom.top() - self.height() - 8)
        if x < screen.left() + 2:
            x = screen.left() + 2
        elif x + self.width() > screen.right() - 2:
            x = screen.right() - self.width() - 2
        if y < screen.top() + 2:
            y = box_geom.bottom() + 8
        self.move(x, y)
        self.show()

    def hide_tooltip(self):
        self.hide()
