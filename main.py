"""
Lanza la aplicación y crea la vista principal.
"""
import sys
from PyQt6.QtWidgets import QApplication
from app.overlay_view import OverlayGraphicsView

def main():
    app = QApplication(sys.argv)
    OverlayGraphicsView()
    sys.exit(app.exec())

if __name__ == "__main__":
    main()
