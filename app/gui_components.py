"""
Pequeños QGraphicsItems / QWidget reutilizables que no dependen de OverlayGraphicsView.
"""
from __future__ import annotations
from typing import List

from PyQt6.QtCore import Qt, QPoint, QPointF, QRectF
from PyQt6.QtGui import QBrush, QColor, QPen, QPolygonF,QCursor
from PyQt6.QtWidgets import (QToolTip,QApplication, QGraphicsPolygonItem, QGraphicsProxyWidget,
                             QGraphicsRectItem, QGraphicsSimpleTextItem, QPushButton, QWidget)


class DetectionBox(QGraphicsRectItem):
    all_boxes = []

    def __init__(self, rect, label, confidence, ocr_text=None):
        super().__init__(QRectF(*rect))
        self.setAcceptHoverEvents(True)
        self.default_pen = QPen(QColor(255, 224, 178), 1)
        self.hover_pen = QPen(QColor(255, 224, 178), 2)
        self.setBrush(QBrush(QColor(255, 224, 178, 50)))
        self.setPen(self.default_pen)
        self.label = label
        self.confidence = confidence
        self.ocr_text = ocr_text or ""
        DetectionBox.all_boxes.append(self)

    def hoverEnterEvent(self, event):
        # Highlight visual: todas transparentes salvo la activa, solo borde visible en la activa
        for box in DetectionBox.all_boxes:
            box.setBrush(QBrush(Qt.GlobalColor.transparent))
            box.setPen(box.default_pen)
        self.setPen(self.hover_pen)

        # Tooltip Qt
        tooltip_text = f"{self.label} ({self.confidence:.2f})"
        if self.ocr_text:
            tooltip_text += f"\nTexto OCR: {self.ocr_text[:128]}{'...' if len(self.ocr_text)>128 else ''}"
        QToolTip.showText(QCursor.pos(), tooltip_text)

        super().hoverEnterEvent(event)

    def hoverLeaveEvent(self, event):
        # Todas recuperan el fondo y borde normal
        for box in DetectionBox.all_boxes:
            box.setBrush(QBrush(QColor(255, 224, 178, 50)))
            box.setPen(box.default_pen)
        QToolTip.hideText()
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
