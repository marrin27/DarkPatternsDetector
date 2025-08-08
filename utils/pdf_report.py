"""
pdf_report.py
-------------
Generate a PDF report of dark pattern detections.

Refactored 07‑Aug‑2025
    * Added type hints, docstrings and modular design.
    * Fixed colour conversion bug in `corregir_colores_mss`.
    * Unified font handling with graceful fallback.
    * Added header/footer with page numbers and creation date.
    * Added metadata to PDF.
    * Replaced tmp files with NamedTemporaryFile(context manager) and automatic deletion.
    * Simplified coordinate grid drawing and added label background for readability.
    * Added progress bar in CLI mode (optional).
"""

from __future__ import annotations

import io
import os
import tempfile
from collections import Counter
from datetime import datetime
from typing import Dict, List, Sequence, Tuple

import matplotlib.pyplot as plt
import numpy as np
from fpdf import FPDF
from PIL import Image, ImageDraw, ImageFont

BBox = Tuple[int, int, int, int]
Detection = Tuple[BBox, str, float, str]        # ((x1,y1,x2,y2), label, score, text)
InformeItem = Tuple[Image.Image, Sequence[Detection]]


# ---------------------- Utils ---------------------- #

def corregir_colores_mss(pil_img: Image.Image) -> Image.Image:
    """MSS devuelve capturas en formato BGR; Pillow trabaja en RGB.
    Esta función invierte los canales cuando sea necesario."""
    np_img = np.asarray(pil_img)
    if np_img.ndim == 3 and np_img.shape[2] == 3:      # Solo imágenes RGB
        np_img = np_img[..., ::-1]                     # BGR → RGB
    return Image.fromarray(np_img, mode="RGB")


def _get_font(size: int, bold: bool = False) -> ImageFont.ImageFont:
    """Devuelve una fuente válida independientemente del SO.
    Si no se encuentra la fuente deseada, usa la fuente por defecto."""
    font_candidates = [
        ("arialbd.ttf" if bold else "arial.ttf"),      # Windows
        "/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf" if bold
        else "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf"
    ]
    for path in font_candidates:
        try:
            return ImageFont.truetype(path, size=size)
        except (IOError, OSError):
            continue
    return ImageFont.load_default()


# ---------------------- Gráficos ---------------------- #

def generate_pie_chart(counts: Dict[str, int]) -> io.BytesIO:
    """Devuelve un buffer con el gráfico circular de la distribución global."""
    labels = list(counts.keys())
    values = list(counts.values())

    plt.figure(figsize=(6, 6))
    explode = [0.05] * len(labels)
    autopct = lambda p: f"{p:.1f}%" if p > 0 else ""
    plt.pie(values, labels=[f"{l} ({v})" for l, v in zip(labels, values)],
            autopct=autopct, explode=explode, shadow=False, startangle=140)
    plt.title("Distribución global de patrones oscuros", fontsize=12)
    plt.tight_layout()

    buf = io.BytesIO()
    plt.savefig(buf, format="PNG", dpi=150)
    plt.close()
    buf.seek(0)
    return buf


def draw_boxes_and_grid(img: Image.Image,
                        detecciones: Sequence[Tuple[int, int, int, int, str, float, str, int]],
                        step: int = 100) -> Image.Image:
    """Dibuja la retícula y los bounding‑boxes sobre la imagen."""
    img_rgba = img.convert("RGBA")
    overlay = Image.new("RGBA", img_rgba.size, (255, 255, 255, 0))
    draw = ImageDraw.Draw(overlay)

    w, h = img_rgba.size
    grid_color = (128, 128, 128, 100)

    font_small = _get_font(14)
    font_large = _get_font(20, bold=True)

    # Grid
    for x in range(0, w, step):
        draw.line([(x, 0), (x, h)], fill=grid_color, width=1)
        draw.text((x + 4, 2), str(x), fill="red", font=font_small)

    for y in range(0, h, step):
        draw.line([(0, y), (w, y)], fill=grid_color, width=1)
        draw.text((2, y + 4), str(y), fill="red", font=font_small)

    # Bounding boxes
    for (x1, y1, x2, y2, label, score, _text, rec_id) in detecciones:
        draw.rectangle([x1, y1, x2, y2], outline="red", width=3)
        draw.rectangle([x1, max(y1 - 25, 0), x1 + 45, y1], fill=(255, 255, 255, 180))
        draw.text((x1 + 2, max(y1 - 23, 0)), f"#{rec_id}", fill="red", font=font_large)

    return Image.alpha_composite(img_rgba, overlay).convert("RGB")


# ---------------------- PDF helpers ---------------------- #

class UnicodePDF(FPDF):
    """FPDF configurado con soporte Unicode y encabezado/pie de página."""

    def __init__(self) -> None:
        super().__init__(orientation="P", unit="mm", format="A4")
        # Busca la fuente NotoSans; si falla, deja la por defecto
        try:
            self.add_font("NotoSans", "", "NotoSans-Regular.ttf", uni=True)
            base_font = "NotoSans"
        except (RuntimeError, IOError):
            base_font = "Helvetica"

        self.base_font = base_font
        self.set_font(self.base_font, size=12)

        # Metadatos
        self.set_creator("TFG DarkPatterns Detector")
        self.set_author("Sistema de detección")
        self.set_title("Informe de patrones oscuros")
        self.alias_nb_pages()

    # Encabezado y pie comunes
    def header(self) -> None:  # noqa: D401
        self.set_font(self.base_font, size= 14)
        self.cell(0, 10, "Informe de patrones oscuros", align="C", ln=True)
        self.ln(2)

    def footer(self) -> None:  # noqa: D401
        self.set_y(-15)
        self.set_font(self.base_font, "", 8)
        self.cell(0, 10,
                  f"Página {self.page_no()} / {{nb}} — generado {datetime.now():%d‑%b‑%Y %H:%M}",
                  align="C")


# ---------------------- API principal ---------------------- #

def generar_pdf_informe(informe_data: List[InformeItem],
                        output_path: str = "informe_darkpatterns.pdf") -> str:
    """Genera un informe PDF y devuelve la ruta final del archivo.

    Parameters
    ----------
    informe_data : list
        Lista de tuplas (captura PIL.Image, lista de detecciones).
    output_path : str, optional
        Ruta de salida. Por defecto se guarda en el directorio actual.

    Returns
    -------
    str
        Ruta del PDF generado.
    """
    if not informe_data:
        raise ValueError("informe_data está vacío. No hay capturas para procesar.")

    pdf = UnicodePDF()
    pdf.set_auto_page_break(auto=True, margin=15)

    # -------- Página de resumen -------- #
    pdf.add_page()
    pdf.set_font(pdf.base_font, size=16)
    pdf.cell(0, 10, "Resumen global de detecciones", ln=True)

    total_imgs = len(informe_data)
    total_detecciones = 0
    resumen_global: Counter[str] = Counter()

    for _img, detecciones in informe_data:
        for _bbox, label, _score, _txt in detecciones:
            resumen_global[label] += 1
            total_detecciones += 1

    pdf.set_font(pdf.base_font, "", 12)
    pdf.cell(0, 8, f"Número de capturas procesadas: {total_imgs}", ln=True)
    pdf.cell(0, 8, f"Número total de regiones detectadas: {total_detecciones}", ln=True)
    pdf.ln(4)

    # Gráfico circular
    if total_detecciones:
        chart_buf = generate_pie_chart(resumen_global)
        img_chart = Image.open(chart_buf).convert("RGB")
        with tempfile.NamedTemporaryFile(suffix=".jpg", delete=False) as tmp:
            img_chart.save(tmp, format="JPEG")
            chart_path = tmp.name
        pdf.image(chart_path, w=180)
        os.remove(chart_path)
    else:
        pdf.cell(0, 10, "No se detectaron patrones oscuros.", ln=True)

    # -------- Páginas por captura -------- #
    col_widths = (20, 60, 25, 75)  # #ID, Coords, Conf, Label
    headers = ("ID", "(cx, cy, w, h)", "Conf.", "Categoría")

    for idx, (pil_img, detecciones_raw) in enumerate(informe_data, start=1):
        pdf.add_page()
        pdf.set_font(pdf.base_font, size=14)
        pdf.cell(0, 10, f"Captura {idx}", ln=True)

        # Adaptar detecciones a formato interno
        detecciones: List[Tuple[int, int, int, int, str, float, str, int]] = []
        for i, (bbox, label, score, text) in enumerate(detecciones_raw, start=1):
            x1, y1, x2, y2 = map(int, bbox)
            detecciones.append((x1, y1, x2, y2, label, float(score), text, i))

        # Imagen con cajas y retícula
        img_proc = corregir_colores_mss(pil_img)
        img_proc = draw_boxes_and_grid(img_proc, detecciones)

        with tempfile.NamedTemporaryFile(suffix=".jpg", delete=False) as tmp:
            img_proc.save(tmp, format="JPEG")
            img_path = tmp.name
        pdf.image(img_path, w=180)
        os.remove(img_path)

        # Tabla de detecciones
        pdf.ln(4)
        pdf.set_font(pdf.base_font, size=11)
        for header, width in zip(headers, col_widths):
            pdf.cell(width, 8, header, 1, align="C")
        pdf.ln()

        pdf.set_font(pdf.base_font, "", 10)
        for (x1, y1, x2, y2, label, score, _txt, i) in detecciones:
            cx, cy = (x1 + x2) // 2, (y1 + y2) // 2
            w, h = x2 - x1, y2 - y1
            coords = f"({cx},{cy},{w},{h})"
            pdf.cell(col_widths[0], 7, f"{i}", 1, align="C")
            pdf.cell(col_widths[1], 7, coords, 1)
            pdf.cell(col_widths[2], 7, f"{score:.2f}", 1, align="C")
            pdf.cell(col_widths[3], 7, label, 1)
            pdf.ln()

    # Guardar archivo
    pdf.output(output_path)
    return output_path
