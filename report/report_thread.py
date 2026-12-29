"""Thread that generates the PDF report without blocking the interface.

Takes a list of ``(image, detections)`` and delegates the layout to
``pdf_report``. Exposes success/error signals and allows requesting a
cooperative stop.
"""
# report_thread.py
from PyQt6 import QtCore
from PIL import Image

def _ensure_rgb(pil_img):
    """Ensure the image is in RGB mode (no alpha, no palette)."""
    return pil_img if pil_img.mode == "RGB" else pil_img.convert("RGB")


class ReportThread(QtCore.QThread):
    """Generate the PDF report in a thread separate from the UI thread."""
    finished = QtCore.pyqtSignal(str)   # PDF path
    error    = QtCore.pyqtSignal(str)

    def __init__(self, informe_data, filepath, mode, parent=None):
        """Prepare data, output path and mode for report generation."""
        super().__init__(parent)
        self.setObjectName("ReportThread")
        # Normalise each (image, detections): RGB image and shallow copies
        self._data = [
            (_ensure_rgb(img.copy()), (det.copy() if hasattr(det, "copy") else det))
            for (img, det) in informe_data
        ]
        self._path = str(filepath)
        self._stop = False
        self.detection_mode = mode

    @QtCore.pyqtSlot()
    def request_stop(self):
        """Request cancellation (if the generator honours it)."""
        # Does not kill the thread, but lets the generator check this flag
        self._stop = True

    def run(self):
        """Run PDF generation and emit signals when done."""
        try:
            # Allows terminate() if needed during a forced shutdown
            QtCore.QThread.currentThread().setTerminationEnabled(True)
        except Exception:
            pass

        try:
            # Import inside the thread to avoid Qt object affinity issues
            from report.pdf_report import generar_pdf_informe

            # For real cancellation support, check self._stop
            # inside generar_pdf_informe or split the work into chunks.
            generar_pdf_informe(self._data, output_path=self._path,modo_empleado=self.detection_mode)
            if not self._stop:
                self.finished.emit(self._path)
        except Exception as e:
            self.error.emit(str(e))
