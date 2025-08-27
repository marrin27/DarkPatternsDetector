# report_worker.py
from PyQt6 import QtCore
from PIL import Image

def _ensure_rgb(pil_img):
    """Garantiza que la imagen esté en modo RGB (sin alfa, sin paletas)."""
    return pil_img if pil_img.mode == "RGB" else pil_img.convert("RGB")


class ReportThread(QtCore.QThread):
    finished = QtCore.pyqtSignal(str)   # path del PDF
    error    = QtCore.pyqtSignal(str)

    def __init__(self, informe_data, filepath, mode, parent=None):
        super().__init__(parent)
        self.setObjectName("ReportThread")
        # Normaliza cada (imagen, detecciones): imagen en RGB y copias superficiales
        self._data = [
            (_ensure_rgb(img.copy()), (det.copy() if hasattr(det, "copy") else det))
            for (img, det) in informe_data
        ]
        self._path = str(filepath)
        self._stop = False
        self.detection_mode = mode

    @QtCore.pyqtSlot()
    def request_stop(self):
        # No “mata” el hilo, pero permite que tu generación cheque este flag
        self._stop = True

    def run(self):
        try:
            # Permite terminate() si hiciera falta en apagado forzado
            QtCore.QThread.currentThread().setTerminationEnabled(True)
        except Exception:
            pass

        try:
            # Import dentro del hilo para evitar afinar afinidades de objetos Qt
            from report.pdf_report import generar_pdf_informe

            # Si quieres soporte real de cancelación, chequea self._stop
            # dentro de generar_pdf_informe o divide el trabajo en chunks.
            generar_pdf_informe(self._data, output_path=self._path,modo_empleado=self.detection_mode)
            if not self._stop:
                self.finished.emit(self._path)
        except Exception as e:
            self.error.emit(str(e))
