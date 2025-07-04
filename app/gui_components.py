"""
Pequeños QGraphicsItems / QWidget reutilizables que no dependen de OverlayGraphicsView.
"""
from __future__ import annotations
from typing import List

from PyQt6.QtCore import Qt, QPoint, QPointF, QRectF
from PyQt6.QtGui import QBrush, QColor, QPen, QPolygonF
from PyQt6.QtWidgets import (QApplication, QGraphicsPolygonItem, QGraphicsProxyWidget,
                             QGraphicsRectItem, QGraphicsSimpleTextItem, QPushButton, QWidget)

class DetectionBox(QGraphicsRectItem):
    """Rectángulo con texto flotante; gestiona highlight sobre el más pequeño bajo el cursor."""
    all_boxes: List["DetectionBox"] = []

    def __init__(self, rect, label, confidence):
        super().__init__(QRectF(*rect))
        self.default_pen = QPen(QColor(255, 224, 178), 1)
        self.hover_pen   = QPen(QColor(255, 224, 178), 2)
        self.setBrush(QBrush(QColor(255, 224, 178, 50)))
        self.setPen(self.default_pen)
        self.setAcceptHoverEvents(True)

        self._label_item = QGraphicsSimpleTextItem(f"{label} ({confidence:.2f})", self)
        self._label_item.setBrush(QBrush(Qt.GlobalColor.black))
        self._label_item.setPos(rect[0] + 5, rect[1] - 20)
        self._label_item.setVisible(False)

        DetectionBox.all_boxes.append(self)

    # ---------- Eventos de hover ----------
    def hoverEnterEvent(self, event):
        cursor = event.scenePos()
        smallest = min((b for b in DetectionBox.all_boxes if b.contains(cursor)),
                       key=lambda b: b.rect().width()*b.rect().height(),
                       default=None)
        if smallest is self:    # solo resaltar el más pequeño
            for box in DetectionBox.all_boxes:
                box.setBrush(QBrush(Qt.GlobalColor.transparent))
                box.setPen(self.default_pen)
            self.setPen(self.hover_pen)
            self._label_item.setVisible(True)
        super().hoverEnterEvent(event)

    def hoverLeaveEvent(self, event):
        for box in DetectionBox.all_boxes:
            box.setBrush(QBrush(QColor(255, 224, 178, 50)))
            box.setPen(box.default_pen)
        self._label_item.setVisible(False)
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
