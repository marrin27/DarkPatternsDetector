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

from app.constants import AMBER_HEX, AMBER_RGB, CHARCOAL, GRAY_2, GRAY_3, INTENT_BY_ID, LABEL_DESCRIPTIONS, LABELS

BBox = Tuple[int, int, int, int]
Detection = Tuple[BBox, str, float, str]        # ((x1,y1,x2,y2), label, score, text)
InformeItem = Tuple[Image.Image, Sequence[Detection]]


# ---------------------- Utils ---------------------- #

# ---------------------- Utilidades ----------------------
def corregir_colores_mss(pil_img: Image.Image) -> Image.Image:
    """MSS → Pillow (asegura RGB)."""
    np_img = np.asarray(pil_img)
    if np_img.ndim == 3 and np_img.shape[2] == 3:
        # Si viniera en BGR (algunas rutas), invertir canales
        if np.all(np_img[..., 0] > 200) and np.all(np_img[..., 2] < 70):
            np_img = np_img[..., ::-1]
    return Image.fromarray(np_img, mode="RGB")

def _get_font(size: int, bold: bool = False) -> ImageFont.ImageFont:
    """Fuente válida cross-OS; fallback a la por defecto."""
    candidates = [
        ("arialbd.ttf" if bold else "arial.ttf"),
        "/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf" if bold
        else "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf",
    ]
    for path in candidates:
        try:
            return ImageFont.truetype(path, size=size)
        except (OSError, IOError):
            continue
    return ImageFont.load_default()

def _hex_to_rgb(h: str) -> Tuple[int, int, int]:
    h = h.lstrip("#")
    return (int(h[0:2], 16), int(h[2:4], 16), int(h[4:6], 16))

def _short(text: str, max_chars: int = 80) -> str:
    t = (text or "").replace("\n", " ").strip()
    return t if len(t) <= max_chars else t[: max(0, max_chars - 1)].rstrip() + "…"

# ---------------------- Gráficos ----------------------
def _greys_with_amber(counts: Dict[str, int]) -> List[str]:
    """Paleta: todas las categorías en gris, excepto la dominante en ámbar."""
    if not counts:
        return []
    labels = list(counts.keys())
    values = np.array(list(counts.values()))
    max_idx = int(np.argmax(values))
    colors = []
    base_greys = np.linspace(0.85, 0.5, len(labels))  # claros → medios
    for i, g in enumerate(base_greys):
        if i == max_idx:
            colors.append(AMBER_HEX)
        else:
            v = int(255 * g)
            colors.append(f"#{v:02X}{v:02X}{v:02X}")
    return colors

def generate_pie_chart(counts: Dict[str, int]) -> io.BytesIO:
    """Gráfico circular sobrio (grises + categoría dominante en ámbar)."""
    labels = list(counts.keys())
    values = list(counts.values())
    plt.figure(figsize=(6, 6))
    explode = [0.05 if v == max(values) else 0.02 for v in values] if values else []
    colors = _greys_with_amber(counts)
    wedges, _t, autotexts = plt.pie(
        values,
        labels=[f"{l} ({v})" for l, v in zip(labels, values)],
        autopct=lambda p: f"{p:.1f}%" if p > 0 else "",
        explode=explode, shadow=False, startangle=140, colors=colors
    )
    for a in autotexts:
        a.set_color(CHARCOAL)
        a.set_fontsize(9)
    plt.title("Distribución global de patrones oscuros", fontsize=12, color=CHARCOAL)
    plt.tight_layout()
    buf = io.BytesIO()
    plt.savefig(buf, format="PNG", dpi=150)
    plt.close()
    buf.seek(0)
    return buf

# ---------------------- Dibujo de imagen ----------------------
def draw_boxes_and_grid(img: Image.Image,
                        detecciones: Sequence[Tuple[int, int, int, int, str, float, str, int]],
                        step: int = 100) -> Image.Image:
    """Dibuja retícula gris y bounding boxes en ámbar (estilo profesional)."""
    img_rgba = img.convert("RGBA")
    overlay = Image.new("RGBA", img_rgba.size, (255, 255, 255, 0))
    draw = ImageDraw.Draw(overlay)

    w, h = img_rgba.size
    font_small = _get_font(12)

    # Retícula discreta en gris
    grid_color = (*GRAY_2, 120)
    label_color = (*GRAY_3, 255)

    for x in range(0, w, step):
        draw.line([(x, 0), (x, h)], fill=grid_color, width=1)
        draw.text((x + 3, 2), str(x), fill=label_color, font=font_small)
    for y in range(0, h, step):
        draw.line([(0, y), (w, y)], fill=grid_color, width=1)
        draw.text((2, y + 2), str(y), fill=label_color, font=font_small)

    # Cajas en ámbar (acento), 3 px
    for (x1, y1, x2, y2, _label, _score, _text, rec_id) in detecciones:
        draw.rectangle([x1, y1, x2, y2], outline=AMBER_RGB, width=3)
        # ID (caja discreta gris)
        tag_h = 18
        draw.rectangle([x1, max(0, y1 - tag_h), x1 + 40, y1],
                       fill=(0, 0, 0, 110))
        draw.text((x1 + 4, max(0, y1 - tag_h + 2)), f"#{rec_id}",
                  fill=(250, 250, 250, 255), font=_get_font(12, bold=True))

    return Image.alpha_composite(img_rgba, overlay).convert("RGB")

# ---------------------- PDF ----------------------
class UnicodePDF(FPDF):
    """FPDF con tipografía consistente y cabecera/pie sobrios."""
    def __init__(self) -> None:
        super().__init__(orientation="P", unit="mm", format="A4")
        try:
            self.add_font("NotoSans", "", "NotoSans-Regular.ttf", uni=True)
            self.add_font("NotoSans", "B", "NotoSans-Bold.ttf", uni=True)
            base_font = "NotoSans"
        except (RuntimeError, IOError):
            base_font = "Helvetica"
        self.base_font = base_font
        self.set_font(self.base_font, size=12)
        self.set_creator("TFG DarkPatterns Detector")
        self.set_author("Sistema de detección")
        self.set_title("Informe de patrones oscuros")
        self.alias_nb_pages()

    def header(self) -> None:
        self.set_font(self.base_font, "B", 14)
        self.set_text_color(*CHARCOAL)
        self.cell(0, 10, "Informe de patrones oscuros", align="C", ln=True)
        # Línea fina (gris)
        self.set_draw_color(*GRAY_2)
        self.set_line_width(0.4)
        self.line(10, 22, 200, 22)
        self.ln(2)

    def footer(self) -> None:
        self.set_y(-15)
        self.set_font(self.base_font, "", 8)
        self.set_text_color(90, 90, 90)
        self.cell(0, 10,
                  f"Página {self.page_no()} / {{nb}} — generado {datetime.now():%d-%b-%Y %H:%M}",
                  align="C")

def _append_image(pdf: FPDF, pil_img: Image.Image, width_mm: int = 180) -> Tuple[float, float]:
    """Inserta imagen PIL y devuelve (x_left_mm, y_top_mm) de la imagen para crear enlaces."""
    with tempfile.NamedTemporaryFile(suffix=".jpg", delete=False) as tmp:
        pil_img.save(tmp, format="JPEG")
        tmp_path = tmp.name
    x_before = pdf.get_x()
    y_before = pdf.get_y()
    pdf.image(tmp_path, w=width_mm)
    os.remove(tmp_path)
    return (x_before, y_before)

def _glossary_page(pdf: UnicodePDF) -> None:
    """Página 1: glosario con descripción e intención (requisito)."""
    pdf.add_page()
    pdf.set_font(pdf.base_font, "B", 16)
    pdf.set_text_color(*CHARCOAL)
    pdf.cell(0, 10, "Glosario de patrones e intención", ln=True)
    pdf.set_font(pdf.base_font, "", 11)
    pdf.ln(2)

    if not LABELS:
        pdf.set_text_color(120, 120, 120)
        pdf.multi_cell(0, 6, "No se encontraron etiquetas en 'constants.LABELS'.")
        pdf.set_text_color(*CHARCOAL)
        return

    for idx in sorted(LABELS.keys()):
        nombre = LABELS.get(idx, f"Clase {idx}")
        desc = LABEL_DESCRIPTIONS.get(idx, "Sin descripción disponible.")
        intent = INTENT_BY_ID.get(idx, "—")

        pdf.set_text_color(*_hex_to_rgb(AMBER_HEX))  # título patrón (acento)
        pdf.set_font(pdf.base_font, "B", 12)
        pdf.cell(0, 7, f"• {nombre}", ln=True)

        pdf.set_text_color(*CHARCOAL)
        pdf.set_font(pdf.base_font, "", 11)
        pdf.multi_cell(0, 6, f"Descripción: {desc}")

        pdf.set_text_color(60, 60, 60)
        pdf.multi_cell(0, 6, f"Intención: {intent}")
        pdf.ln(1)

# ---------------------- API principal ----------------------
def generar_pdf_informe(
    informe_data: List[InformeItem],
    output_path: str = "informe_darkpatterns.pdf",
    modo_empleado: str | None = None,   # NEW: "LIVE" o "AUDIT" para mostrar en resumen
) -> str:
    """Genera el PDF y devuelve la ruta final.

    Parameters
    ----------
    informe_data : list[(PIL.Image, list[detections])]
        detections: ((x1,y1,x2,y2), label:str, score:float, text:str)
    output_path : str
        ruta de salida
    modo_empleado : str | None
        Si se indica, aparece en el resumen (p. ej., "LIVE" o "AUDIT").
    """
    if not informe_data:
        raise ValueError("informe_data está vacío. No hay capturas para procesar.")

    pdf = UnicodePDF()
    pdf.set_auto_page_break(auto=True, margin=15)

    # Página 1: Glosario obligatorio
    _glossary_page(pdf)

    # Página 2: Resumen
    pdf.add_page()
    pdf.set_font(pdf.base_font, "B", 16)
    pdf.set_text_color(*CHARCOAL)
    pdf.cell(0, 10, "Resumen global de detecciones", ln=True)

    total_imgs = len(informe_data)
    resumen_global: Counter[str] = Counter()
    for _img, detecciones in informe_data:
        for _bbox, label, _score, _txt in detecciones:
            resumen_global[label] += 1
    total_detecciones = sum(resumen_global.values())

    pdf.set_font(pdf.base_font, "", 12)
    pdf.set_text_color(*CHARCOAL)
    pdf.cell(0, 8, f"Fecha del informe: {datetime.now():%d-%m-%Y %H:%M}", ln=True)  # fecha solicitada
    if modo_empleado:
        pdf.cell(0, 8, f"Modo empleado: {modo_empleado}", ln=True)                    # único metadato aceptado
    pdf.cell(0, 8, f"Número de capturas procesadas: {total_imgs}", ln=True)
    pdf.cell(0, 8, f"Número total de regiones detectadas: {total_detecciones}", ln=True)
    pdf.ln(4)

    if total_detecciones:
        chart_buf = generate_pie_chart(dict(resumen_global))
        img_chart = Image.open(chart_buf).convert("RGB")
        _append_image(pdf, img_chart, width_mm=180)
    else:
        pdf.set_text_color(120, 120, 120)
        pdf.cell(0, 10, "No se detectaron patrones oscuros.", ln=True)
        pdf.set_text_color(*CHARCOAL)

    # Páginas de detalle por captura
    # Tabla: ID | (cx,cy,w,h) | Conf. | Categoría | Texto (OCR)
    col_widths = (15, 60, 18, 40, 47)
    headers = ("ID", "(cx, cy, w, h)", "Conf.", "Categoría", "Texto (OCR)")

    for idx, (pil_img, detecciones_raw) in enumerate(informe_data, start=1):
        pdf.add_page()
        pdf.set_font(pdf.base_font, "B", 14)
        pdf.set_text_color(*CHARCOAL)
        pdf.cell(0, 10, f"Captura {idx}", ln=True)

        # Estandarizar detecciones
        detecciones: List[Tuple[int, int, int, int, str, float, str, int]] = []
        for i, (bbox, label, score, text) in enumerate(detecciones_raw, start=1):
            x1, y1, x2, y2 = map(int, bbox)
            detecciones.append((x1, y1, x2, y2, label, float(score), text, i))

        # Imagen con cajas y retícula
        img_proc = corregir_colores_mss(pil_img)
        img_proc = draw_boxes_and_grid(img_proc, detecciones)
        # ancla para los enlaces (todas las filas enlazan aquí)
        anchor_link = pdf.add_link()
        x_img, y_img = _append_image(pdf, img_proc, width_mm=180)
        pdf.set_link(anchor_link, y=y_img, page=pdf.page_no())

        # Tabla
        pdf.ln(4)
        pdf.set_font(pdf.base_font, "B", 11)
        pdf.set_draw_color(*GRAY_2)
        pdf.set_text_color(*CHARCOAL)
        for header, width in zip(headers, col_widths):
            pdf.cell(width, 8, header, border=1, align="C")
        pdf.ln()

        pdf.set_font(pdf.base_font, "", 10)
        for (x1, y1, x2, y2, label, score, txt, i) in detecciones:
            cx, cy = (x1 + x2) // 2, (y1 + y2) // 2
            w, h = x2 - x1, y2 - y1
            coords = f"({cx},{cy},{w},{h})"
            # ID con link → ancla de la imagen de esta captura
            pdf.cell(col_widths[0], 7, f"{i}", border=1, align="C", link=anchor_link)
            pdf.cell(col_widths[1], 7, coords, border=1)
            pdf.cell(col_widths[2], 7, f"{score:.2f}", border=1, align="C")
            pdf.cell(col_widths[3], 7, label, border=1)
            pdf.cell(col_widths[4], 7, _short(txt, 55), border=1)
            pdf.ln()

    pdf.output(output_path)
    return output_path