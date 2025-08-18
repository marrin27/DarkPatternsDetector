# report_worker.py
from PyQt6 import QtCore

class ReportThread(QtCore.QThread):
    finished = QtCore.pyqtSignal(str)   # path del PDF
    error    = QtCore.pyqtSignal(str)

    def __init__(self, informe_data, filepath, mode, parent=None):
        super().__init__(parent)
        self.setObjectName("ReportThread")
        self._data = list(informe_data)    # datos simples; evita QObjects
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
