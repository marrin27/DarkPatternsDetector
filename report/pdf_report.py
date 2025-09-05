"""Generación de informes PDF con anotaciones y estadísticas.

Incluye utilidades para renderizar capturas anotadas, construir un índice con
enlaces, mostrar estadísticas y glosario, y maquetar el informe de forma
robusta usando fpdf2. Opcionalmente incorpora un gráfico de tarta con
matplotlib si está disponible.
"""
# utils/pdf_report.py
from __future__ import annotations

import io
from collections import Counter
from typing import Dict, List, Sequence, Tuple, Optional

from PIL import Image, ImageDraw, ImageFont

from config.constants import _GRID_COLOR, _GRID_LABEL_COLOR, _GRID_STEP_PX_BASE, _ID_MIN_SIZE, _ID_PAD, _ID_SCALE, _IMAGE_EMBED_FORMAT, _LANDSCAPE_RATIO, _PNG_COMPRESS_LEVEL, _ROW_LINE_H

# ──────────────────────────────────────────────────────────────────────────────
# Dependencia externa para PDF
# ──────────────────────────────────────────────────────────────────────────────
try:
    from fpdf import FPDF
except Exception as e:
    raise RuntimeError("Falta la dependencia 'fpdf2'. Instálala con: pip install fpdf2") from e

# ──────────────────────────────────────────────────────────────────────────────
# (Opcional) Soporte para gráfico de tarta con matplotlib
# ──────────────────────────────────────────────────────────────────────────────
_HAS_MPL = False
try:
    import matplotlib.pyplot as plt  # type: ignore
    import matplotlib as mpl         # type: ignore
    _HAS_MPL = True
except Exception:
    _HAS_MPL = False

# ──────────────────────────────────────────────────────────────────────────────
# Importaciones del proyecto
#   ⚠️ Eliminado INTENT_BY_ID: ya no se usa en el informe.
#   Se hace robusto el import para distintos layouts de paquete.
# ──────────────────────────────────────────────────────────────────────────────
try:
    # utils/ está dentro del paquete → subir un nivel
    from config.constants import LABELS, LABEL_DESCRIPTIONS  # type: ignore
except Exception:
    try:
        # Alternativa: import absoluto si el paquete raíz está en PYTHONPATH
        from config.constants import LABELS, LABEL_DESCRIPTIONS  # type: ignore
    except Exception:
        # Último recurso: valores mínimos por defecto
        LABELS = {0: "Unknown"}
        LABEL_DESCRIPTIONS = {0: "Sin descripción disponible."}



# ──────────────────────────────────────────────────────────────────────────────
# Clase PDF base con helpers de tipografía y saneado de texto
# ──────────────────────────────────────────────────────────────────────────────
class ReportPDF(FPDF):
    """Extensión de ``FPDF`` con fuentes y helpers de saneado/maquetación."""
    def __init__(self, orientation="P", unit="mm", format="A4"):
        super().__init__(orientation=orientation, unit=unit, format=format)
        self.set_auto_page_break(auto=True, margin=12)
        self.set_margins(left=12, top=12, right=12)
        self.c_margin = 1.4
        self.base_font: str = "Helvetica"
        self.register_fonts()

        # Paleta
        self.COLOR_TEXT   = (33, 37, 41)
        self.COLOR_MUTED  = (108, 117, 125)
        self.COLOR_ACCENT = (255, 193, 7)
        self.COLOR_GRAY_2 = (206, 212, 218)

    def register_fonts(self):
        """Intenta registrar una pareja Regular/Bold Unicode; si falla, usa core font."""
        candidates = [
            ("DejaVu", "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf",
             "/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf"),
            ("NotoSans", "/usr/share/fonts/truetype/noto/NotoSans-Regular.ttf",
             "/usr/share/fonts/truetype/noto/NotoSans-Bold.ttf"),
            ("ArialUnicode", "C:/Windows/Fonts/ARIALUNI.TTF", None),
            ("DejaVu", "fonts/DejaVuSans.ttf", "fonts/DejaVuSans-Bold.ttf"),
        ]
        for family, regular, bold in candidates:
            try:
                if bold:
                    self.add_font(family, "", regular, uni=True)
                    self.add_font(family, "B", bold, uni=True)
                else:
                    self.add_font(family, "", regular, uni=True)
                self.base_font = family
                return
            except Exception:
                continue
        self.base_font = "Helvetica"

    def S(self, text: object) -> str:
        """Sanea a latin-1 si se usa una core font para evitar errores de codificación."""
        s = "" if text is None else str(text)
        if self.base_font in ("Helvetica", "Times", "Courier"):
            try:
                s = s.encode("latin-1", "replace").decode("latin-1")
            except Exception:
                s = s.encode("ascii", "replace").decode("ascii")
        return s

# ──────────────────────────────────────────────────────────────────────────────
# Helpers de maquetación
# ──────────────────────────────────────────────────────────────────────────────
def _safe_cell(pdf: ReportPDF, w: float, h: float, txt: str = "", **kwargs):
    """Cell con salto controlado si no queda ancho disponible en la línea actual."""
    avail = pdf.w - pdf.r_margin - pdf.get_x()
    if avail < w - 0.2:
        pdf.ln()
        pdf.set_x(pdf.l_margin)
    pdf.cell(w, h, txt, **kwargs)

def _safe_multicell(pdf: ReportPDF, w: float, h: float, txt: str = "",
                    x: Optional[float] = None, y: Optional[float] = None, **kwargs):
    """MultiCell con reubicación segura cuando se queda sin ancho visible."""
    if x is not None and y is not None:
        pdf.set_xy(x, y)
    avail = max(0.0, pdf.w - pdf.r_margin - pdf.get_x())
    if avail < 1.0:
        pdf.ln(h)
        pdf.set_x(pdf.l_margin)
        avail = max(0.0, pdf.w - pdf.r_margin - pdf.get_x())
    w_eff = min(w, avail) if w > 0 else avail
    w_eff = max(1.0, w_eff - 0.2)
    pdf.multi_cell(w_eff, h, txt, **kwargs)

def _wrap_text(pdf: ReportPDF, text: str, max_w_mm: float) -> List[str]:
    """Divide texto en líneas respetando el ancho máximo en mm (simple word-wrap)."""
    s = pdf.S(text or "").replace("\r", "")
    words = s.split("\n")
    lines: List[str] = []
    for para in words:
        tokens = para.split(" ")
        line = ""
        for tok in tokens:
            tok = pdf.S(tok)
            candidate = tok if not line else (line + " " + tok)
            if pdf.get_string_width(candidate) <= max_w_mm - 2 * getattr(pdf, "c_margin", 0):
                line = candidate
            else:
                if line:
                    lines.append(line)
                if pdf.get_string_width(tok) > max_w_mm:
                    buf = ""
                    for ch in tok:
                        cand2 = buf + ch
                        if pdf.get_string_width(cand2) <= max_w_mm - 2 * pdf.c_margin:
                            buf = cand2
                        else:
                            if buf:
                                lines.append(buf)
                            buf = ch
                    if buf:
                        lines.append(buf)
                    line = ""
                else:
                    line = tok
        if line:
            lines.append(line)
    if not lines:
        lines.append("")
    return lines

# ──────────────────────────────────────────────────────────────────────────────
# Normalización de imagen, malla y anotaciones
# ──────────────────────────────────────────────────────────────────────────────
def _normalize_rgb(img: Image.Image) -> Image.Image:
    """Convierte cualquier modo a RGB plano con fondo blanco si tenía alpha."""
    if img.mode == "RGB":
        return img
    if img.mode in ("RGBA", "LA"):
        bg = Image.new("RGB", img.size, (255, 255, 255))
        alpha = img.split()[-1]
        rgb = img.convert("RGB")
        bg.paste(rgb, mask=alpha)
        return bg
    return img.convert("RGB")

def _grid_step_for_img(img: Image.Image) -> int:
    dpi = None
    if isinstance(img.info.get("dpi"), tuple) and len(img.info["dpi"]) >= 1:
        dpi = img.info["dpi"][0]
    dpi = dpi or 96
    step = int(round(_GRID_STEP_PX_BASE * (dpi / 96.0)))
    return max(60, min(220, step))

def _draw_grid(draw: ImageDraw.ImageDraw, W: int, H: int, step: int):
    """Pinta una cuadrícula ligera con labels de coordenadas X/Y en la captura."""
    label_sz = max(14, int(min(W, H) * 0.024))
    try:
        font = ImageFont.truetype("arial.ttf", label_sz)
    except Exception:
        try:
            font = ImageFont.truetype("/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf", label_sz)
        except Exception:
            font = ImageFont.load_default()

    # verticales
    for x in range(0, W + 1, step):
        draw.line([(x, 0), (x, H)], fill=_GRID_COLOR, width=1)
        label = str(x)
        try:
            l, t, r, b = draw.textbbox((0, 0), label, font=font)
            tw, th = r - l, b - t
        except Exception:
            tw, th = draw.textsize(label, font=font)
        draw.rectangle([x + 2, 2, x + 2 + tw + 6, 2 + th + 6], fill=(255, 255, 255))
        draw.text((x + 5, 5), label, fill=_GRID_LABEL_COLOR, font=font)

    # horizontales
    for y in range(0, H + 1, step):
        draw.line([(0, y), (W, y)], fill=_GRID_COLOR, width=1)
        label = str(y)
        try:
            l, t, r, b = draw.textbbox((0, 0), label, font=font)
            tw, th = r - l, b - t
        except Exception:
            tw, th = draw.textsize(label, font=font)
        draw.rectangle([2, y + 2, 2 + tw + 6, y + 2 + th + 6], fill=(255, 255, 255))
        draw.text((5, y + 5), label, fill=_GRID_LABEL_COLOR, font=font)

def _draw_boxes_on_image(
    pil_img: Image.Image,
    detecciones: Sequence[Tuple[Tuple[int, int, int, int], str, float, str]],
) -> Image.Image:
    """Dibuja la rejilla y las cajas numeradas (#ID) encima de la captura."""
    base = _normalize_rgb(pil_img)
    img = base.copy()
    draw = ImageDraw.Draw(img)
    W, H = img.size

    _draw_grid(draw, W, H, _grid_step_for_img(img))

    size = max(_ID_MIN_SIZE, int(min(W, H) * _ID_SCALE))
    try:
        font = ImageFont.truetype("arial.ttf", size)
    except Exception:
        try:
            font = ImageFont.truetype("/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf", size)
        except Exception:
            font = ImageFont.load_default()

    for idx, (box, _label, _score, _txt) in enumerate(detecciones, start=1):
        x1, y1, x2, y2 = map(int, box)
        draw.rectangle([x1, y1, x2, y2], outline=(255, 193, 7),
                       width=max(2, int(min(W, H) * 0.004)))
        tag = f"#{idx}"
        try:
            l, t, r, b = draw.textbbox((0, 0), tag, font=font)
            tw, th = r - l, b - t
        except Exception:
            tw, th = draw.textsize(tag, font=font)
        bx1, by1 = x1, max(0, y1 - th - 2 * _ID_PAD - 1)
        draw.rectangle([bx1, by1, bx1 + tw + 2 * _ID_PAD, by1 + th + 2 * _ID_PAD], fill=(0, 0, 0))
        draw.text((bx1 + _ID_PAD, by1 + _ID_PAD), tag, fill=(255, 255, 255), font=font)

    return img

# ──────────────────────────────────────────────────────────────────────────────
# Gráfico de distribución por categorías
# ──────────────────────────────────────────────────────────────────────────────
def _build_distribution_chart(counts: Dict[str, int]) -> io.BytesIO | None:
    """Construye un gráfico de tarta en memoria para la distribución por categorías."""
    if not _HAS_MPL or not counts:
        return None
    labels = list(counts.keys())
    sizes  = [counts[k] for k in labels]

    buf = io.BytesIO()
    fig = plt.figure(figsize=(5.8, 4.6), dpi=160)
    ax  = fig.add_subplot(111)

    cmap = mpl.cm.get_cmap("tab20")
    colors = [cmap(i % 20) for i in range(len(sizes))]
    if sizes:
        max_i = max(range(len(sizes)), key=lambda i: sizes[i])
        colors[max_i] = (1.0, 0.76, 0.27, 1.0)  # ámbar

    ax.pie(sizes, labels=labels, autopct="%1.0f%%", startangle=90, colors=colors)
    ax.axis("equal")
    fig.tight_layout()
    fig.savefig(buf, format="png", bbox_inches="tight", dpi=160)
    plt.close(fig)
    buf.seek(0)
    return buf

# ──────────────────────────────────────────────────────────────────────────────
# Helpers de títulos/índice
# ──────────────────────────────────────────────────────────────────────────────
def _bookmark(pdf: ReportPDF, title: str, level: int = 0):
    """Crea un bookmark si fpdf2 lo soporta; si no, silencia."""
    try:
        if hasattr(pdf, "bookmark"):
            pdf.bookmark(pdf.S(title), level=level)
        elif hasattr(pdf, "set_section_title"):
            pdf.set_section_title(pdf.S(title), level=level)
    except Exception:
        pass

def _add_title(pdf: ReportPDF, title: str, level: int = 0):
    """Añade un título y un bookmark/section si la versión de fpdf2 lo soporta."""
    pdf.set_x(pdf.l_margin)
    pdf.set_font(pdf.base_font, "B", 18)
    pdf.set_text_color(*pdf.COLOR_TEXT)
    pdf.cell(0, 10, pdf.S(title), ln=True)
    pdf.ln(1)
    _bookmark(pdf, title, level=level)

def _add_subtitle(pdf: ReportPDF, subtitle: str):
    """Añade un subtítulo secundario con estilo atenuado."""
    pdf.set_x(pdf.l_margin)
    pdf.set_font(pdf.base_font, "", 12)
    pdf.set_text_color(*pdf.COLOR_MUTED)
    pdf.cell(0, 7, pdf.S(subtitle), ln=True)

def _add_how_to_read(pdf: ReportPDF):
    """Sección de ayuda: cómo interpretar el informe."""
    pdf.set_x(pdf.l_margin)
    pdf.set_font(pdf.base_font, "B", 12)
    pdf.set_text_color(*pdf.COLOR_TEXT)
    pdf.cell(0, 8, pdf.S("Cómo leer este informe"), ln=True)

    items = [
        "Portada y Glosario: resumen del objetivo y listado de categorías detectables.",
        "Estadísticas: distribución de detecciones por categoría (tarta) y tabla de frecuencias.",
        "Detalle por captura: imagen con grilla (x,y), cajas #ID y tabla con (cx,cy,w,h), Conf., Categoría y texto OCR completo.",
    ]
    usable_w = pdf.w - pdf.l_margin - pdf.r_margin
    pdf.set_font(pdf.base_font, "", 11)
    for i, txt in enumerate(items, start=1):
        pdf.set_x(pdf.l_margin)
        _safe_multicell(pdf, usable_w, 6.2, pdf.S(f"{i}. {txt}"))
        pdf.ln(1.4)

def _add_glossary(pdf: ReportPDF):
    """Glosario de categorías. 
    ⚠️ Eliminado el campo de intención proveniente de INTENT_BY_ID; 
       ahora solo se muestra la descripción enriquecida."""
    pdf.set_x(pdf.l_margin)
    pdf.set_font(pdf.base_font, "B", 12)
    pdf.set_text_color(*pdf.COLOR_TEXT)
    pdf.cell(0, 8, pdf.S("Glosario de categorías"), ln=True)

    usable_w = pdf.w - pdf.l_margin - pdf.r_margin
    idx = 1
    for k in sorted(LABELS.keys()):
        name   = LABELS.get(k, str(k))
        desc   = LABEL_DESCRIPTIONS.get(k, "Sin descripción disponible.")

        pdf.set_x(pdf.l_margin)
        pdf.set_font(pdf.base_font, "B", 11)
        _safe_cell(pdf, 0, 6.5, pdf.S(f"{idx}. {name}"), ln=True)
        pdf.set_font(pdf.base_font, "", 10)
        pdf.set_x(pdf.l_margin)
        _safe_multicell(pdf, usable_w, 5.2, pdf.S(desc))
        pdf.ln(1.2)
        idx += 1

def _add_stats_page(
    pdf: ReportPDF,
    resumen: Dict[str, int],
    n_capturas: int,
    n_total: int,
    modo_empleado: Optional[str],
):
    """Crea la página de estadísticas (encabezado, gráfico de tarta y tabla)."""
    pdf.add_page()
    _add_title(pdf, "Estadísticas", level=0)
    pdf.set_x(pdf.l_margin)
    pdf.set_font(pdf.base_font, "", 11)
    pdf.set_text_color(*pdf.COLOR_TEXT)
    header = f"Capturas analizadas: {n_capturas}   ·   Detecciones totales: {n_total}"
    pdf.cell(0, 6, pdf.S(header), ln=True)
    if modo_empleado:
        pdf.set_x(pdf.l_margin)
        pdf.cell(0, 6, pdf.S(f"Modo empleado: {modo_empleado}"), ln=True)
    pdf.ln(3)

    # Tarta centrada
    chart = _build_distribution_chart(resumen) if resumen else None
    if chart is not None:
        usable_w = pdf.w - pdf.l_margin - pdf.r_margin
        chart_w  = min(usable_w, 130)
        x = pdf.l_margin + (usable_w - chart_w) / 2.0
        y = pdf.get_y()
        try:
            pdf.image(chart, x=x, y=y, w=chart_w)
            pdf.set_y(y + chart_w * 0.78 + 6)
        except Exception:
            pass

    # Tabla de frecuencias
    pdf.set_x(pdf.l_margin)
    pdf.set_font(pdf.base_font, "B", 12)
    pdf.set_text_color(*pdf.COLOR_TEXT)
    pdf.cell(0, 7, pdf.S("Distribución de categorías"), ln=True)
    pdf.set_font(pdf.base_font, "", 10)

    if not resumen:
        pdf.set_x(pdf.l_margin)
        pdf.cell(0, 6, pdf.S("No hay detecciones para resumir."), ln=True)
        return

    usable_w = pdf.w - pdf.l_margin - pdf.r_margin
    col1, col2 = int(usable_w * 0.65), int(usable_w * 0.35)
    pdf.set_draw_color(*pdf.COLOR_GRAY_2)

    pdf.set_x(pdf.l_margin)
    _safe_cell(pdf, col1, 7, pdf.S("Categoría"), border=1, align="C")
    _safe_cell(pdf, col2, 7, pdf.S("Conteo"), border=1, align="C")
    pdf.ln()

    for label, cnt in sorted(resumen.items(), key=lambda kv: (-kv[1], kv[0])):
        pdf.set_x(pdf.l_margin)
        _safe_cell(pdf, col1, 6, pdf.S(label), border=1)
        _safe_cell(pdf, col2, 6, pdf.S(str(cnt)), border=1, align="C")
        pdf.ln()

def _add_toc_page(pdf: ReportPDF, entries: List[Tuple[int, int, int]]):
    """Índice con enlaces a cada captura."""
    pdf.add_page()
    _add_title(pdf, "Índice", level=0)
    pdf.set_font(pdf.base_font, "", 11)
    pdf.set_text_color(*pdf.COLOR_TEXT)
    pdf.set_x(pdf.l_margin)
    pdf.cell(0, 6, pdf.S("Acceso rápido a las capturas (clic para saltar)."), ln=True)
    pdf.ln(2)

    pdf.set_font(pdf.base_font, "", 11)
    usable_w = pdf.w - pdf.l_margin - pdf.r_margin
    for idx, nd, link_id in entries:
        pdf.set_x(pdf.l_margin)
        _safe_cell(pdf, usable_w, 6.2, pdf.S(f"Captura #{idx}  ·  detecciones: {nd}"), ln=True, link=link_id)

def _add_capture_detail_page(
    pdf: ReportPDF,
    idx: int,
    pil_img: Image.Image,
    detecciones: Sequence[Tuple[Tuple[int, int, int, int], str, float, str]],
    link_id: Optional[int] = None,
):
    """Página de detalle por captura con la imagen anotada y tabla completa."""
    # orientación auto
    w0, h0 = pil_img.size
    orient = "L" if (w0 / max(1.0, float(h0))) > _LANDSCAPE_RATIO else "P"
    pdf.add_page(orientation=orient)
    _add_title(pdf, f"Captura #{idx}", level=1)
    if link_id is not None:
        try:
            pdf.set_link(link_id, y=pdf.get_y())
        except Exception:
            pass

    usable_w = pdf.w - pdf.l_margin - pdf.r_margin
    max_img_h = 140 if orient == "P" else 150

    img_annot = _draw_boxes_on_image(pil_img, detecciones)

    w, h = img_annot.size
    scale = min(usable_w / float(w), max_img_h / float(h))
    fig_w = max(1.0, w * scale)
    fig_h = max(1.0, h * scale)

    buf = io.BytesIO()
    _normalize_rgb(img_annot).save(buf, format=_IMAGE_EMBED_FORMAT, compress_level=_PNG_COMPRESS_LEVEL)
    buf.seek(0)

    x0 = pdf.l_margin
    y0 = pdf.get_y()
    pdf.image(buf, x=x0, y=y0, w=fig_w, h=fig_h)
    pdf.set_y(y0 + fig_h + 6)

    # Tabla de detecciones con OCR completo
    pdf.set_x(pdf.l_margin)
    pdf.set_font(pdf.base_font, "B", 11)
    pdf.set_text_color(*pdf.COLOR_TEXT)
    pdf.set_draw_color(*pdf.COLOR_GRAY_2)

    headers = ["ID", "(cx,cy,w,h)", "Conf.", "Categoría", "Texto (OCR)"]
    ratios  = [0.08, 0.28, 0.12, 0.21, 0.31]
    col_w   = [round(usable_w * r, 2) for r in ratios]

    pdf.set_x(pdf.l_margin)
    for header, width in zip(headers, col_w):
        _safe_cell(pdf, width, 8, pdf.S(header), border=1, align="C")
    pdf.ln()

    pdf.set_font(pdf.base_font, "", 10)
    pdf.set_text_color(*pdf.COLOR_TEXT)

    if not detecciones:
        pdf.set_x(pdf.l_margin)
        _safe_cell(pdf, usable_w, 7, pdf.S("Sin detecciones en esta captura."), border=1, align="C")
        pdf.ln()
        return

    for ridx, (box, label, score, text) in enumerate(detecciones, start=1):
        x1, y1, x2, y2 = map(int, box)
        cx, cy = (x1 + x2) // 2, (y1 + y2) // 2
        coords = f"({cx},{cy},{x2-x1},{y2-y1})"

        ocr_lines = _wrap_text(pdf, text or "", col_w[4])
        row_h = max(7.0, _ROW_LINE_H * max(1, len(ocr_lines)))

        if pdf.get_y() + row_h > (pdf.h - pdf.b_margin):
            pdf.add_page(orientation=orient)
            pdf.set_x(pdf.l_margin)
            pdf.set_font(pdf.base_font, "B", 11)
            for header, width in zip(headers, col_w):
                _safe_cell(pdf, width, 8, pdf.S(header), border=1, align="C")
            pdf.ln()
            pdf.set_font(pdf.base_font, "", 10)

        y_start = pdf.get_y()
        x_start = pdf.l_margin

        pdf.set_xy(x_start, y_start)
        _safe_cell(pdf, col_w[0], row_h, pdf.S(str(ridx)), border=1, align="C")

        pdf.set_xy(x_start + col_w[0], y_start)
        _safe_cell(pdf, col_w[1], row_h, pdf.S(coords), border=1)

        pdf.set_xy(x_start + col_w[0] + col_w[1], y_start)
        _safe_cell(pdf, col_w[2], row_h, pdf.S(f"{float(score):.2f}"), border=1, align="C")

        pdf.set_xy(x_start + col_w[0] + col_w[1] + col_w[2], y_start)
        _safe_cell(pdf, col_w[3], row_h, pdf.S(label), border=1)

        x_ocr = x_start + col_w[0] + col_w[1] + col_w[2] + col_w[3]
        pdf.rect(x_ocr, y_start, col_w[4], row_h)
        _safe_multicell(pdf, col_w[4], _ROW_LINE_H, pdf.S(text or ""), x=x_ocr, y=y_start)
        pdf.set_y(y_start + row_h)

# ──────────────────────────────────────────────────────────────────────────────
# API pública
# ──────────────────────────────────────────────────────────────────────────────
def generar_pdf_informe(
    informe_data: Sequence[Tuple[Image.Image, Sequence[Tuple[Tuple[int, int, int, int], str, float, str]]]],
    output_path: str,
    modo_empleado: Optional[str] = None,
):
    """Genera el informe PDF completo (portada, glosario, estadísticas e ítems por captura)."""
    pdf = ReportPDF(orientation="P", unit="mm", format="A4")
    pdf.set_creator("Dark Patterns Auditor")
    pdf.set_author("Dark Patterns Auditor")
    pdf.set_title("Informe de patrones oscuros")

    # Portada + glosario + ayuda de lectura
    pdf.add_page()
    _add_title(pdf, "Informe de patrones oscuros", level=0)
    if modo_empleado:
        pdf.set_x(pdf.l_margin)
        pdf.set_font(pdf.base_font, "", 11)
        pdf.set_text_color(*pdf.COLOR_TEXT)
        pdf.cell(0, 6, pdf.S(f"Modo empleado: {modo_empleado}"), ln=True)
    pdf.ln(2)
    _add_how_to_read(pdf)
    _add_glossary(pdf)

    # Estadísticas
    counter = Counter()
    for _img, dets in informe_data:
        for _box, label, _score, _txt in dets:
            counter[label] += 1
    resumen    = dict(sorted(counter.items(), key=lambda kv: (-kv[1], kv[0])))
    total_dets = sum(counter.values())
    _add_stats_page(pdf, resumen, n_capturas=len(informe_data), n_total=total_dets, modo_empleado=modo_empleado)

    # Índice con enlaces
    toc_entries: List[Tuple[int, int, int]] = []
    for idx, (_img, dets) in enumerate(informe_data, start=1):
        try:
            link_id = pdf.add_link()
        except Exception:
            link_id = -1
        toc_entries.append((idx, len(dets), link_id))
    _add_toc_page(pdf, toc_entries)

    # Detalle por captura
    for (idx, (pil_img, dets)), (_, _, link_id) in zip(enumerate(informe_data, start=1), toc_entries):
        pil_img = _normalize_rgb(pil_img)
        _add_capture_detail_page(pdf, idx, pil_img, dets, link_id if link_id != -1 else None)

    # Salida
    try:
        pdf.output(output_path)
    except PermissionError as e:
        raise PermissionError(
            "No se pudo guardar el PDF (¿archivo abierto en otro visor?). "
            "Cierra el visor o elige otra ruta."
        ) from e
    except Exception as e:
        raise RuntimeError(str(e)) from e
