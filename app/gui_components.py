"""
Pequeños QGraphicsItems / QWidget reutilizables que no dependen de OverlayGraphicsView.
"""
from __future__ import annotations
from typing import List

from PyQt6.QtCore import Qt, QPoint, QPointF, QRectF, QRect
from PyQt6.QtGui import QBrush, QColor, QPen, QPolygonF,QCursor
from PyQt6.QtWidgets import (QToolTip,QApplication, QGraphicsRectItem, QWidget,QLabel)

from .constants import LABELS, LABEL_DESCRIPTIONS

class DetectionBox(QGraphicsRectItem):
    all_boxes = []

    def __init__(self, rect, label, confidence, ocr_text=None, view=None):
        super().__init__(QRectF(*rect))
        self.setAcceptHoverEvents(True)
        self.setAcceptedMouseButtons(Qt.MouseButton.NoButton)
        self.setFlag(QGraphicsRectItem.GraphicsItemFlag.ItemIsSelectable, False)
        self.default_pen = QPen(QColor(255, 224, 178, 255), 3)
        self.hover_pen   = QPen(QColor(255, 224,  50, 255), 3)
        self.setBrush(QBrush(QColor(255, 224, 178, 50)))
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
        event.ignore()

    def hoverLeaveEvent(self, event):
        event.ignore()

    def sceneEventFilter(self, watched, event):
        return False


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

class CustomTooltip(QLabel):
        def __init__(self, parent=None):
            super().__init__(parent)
            self.setWindowFlags(Qt.WindowType.ToolTip | Qt.WindowType.FramelessWindowHint)
            self.setWordWrap(True)
            self.setStyleSheet("""
                QLabel {
                    background: rgba(30, 30, 35, 225);
                    color: #fff8e1;
                    border: 2px solid #FFC107;
                    border-radius: 7px;
                    padding: 2px 11px 2px 11px;
                    font-size: 10pt;
                    font-family: 'Segoe UI', Arial, sans-serif;
                    min-width: 400px;
                    max-width: 800px; /* MÁS ancho para nombres largos */
                }
                b { font-weight: bold; color: #ffd740; font-size: 10.6pt; }
                span { font-size: 9.5pt; color: #fffde7; }
                p { font-size: 9pt; color: #ffe57f; margin-top: 3px; margin-bottom: 2px;}
            """)
            self.hide()

        def show_tooltip(self, html, prefer_rect: QRect):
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