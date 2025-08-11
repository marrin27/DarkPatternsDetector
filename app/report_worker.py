# report_worker.py
from __future__ import annotations
from PyQt6.QtCore import QObject, pyqtSignal, pyqtSlot

class ReportWorker(QObject):
    finished = pyqtSignal(str)   # ruta PDF
    error    = pyqtSignal(str)

    def __init__(self, informe_data, filepath):
        super().__init__(None)   # SIN parent -> lo gestionamos con deleteLater
        self.informe_data = informe_data
        self.filepath     = filepath

    @pyqtSlot()
    def run(self):
        try:
            # Import dentro del hilo para evitar problemas de import circular
            from utils.pdf_report import generar_pdf_informe
            generar_pdf_informe(self.informe_data, output_path=self.filepath)
            self.finished.emit(self.filepath)
        except Exception as e:
            self.error.emit(str(e))
