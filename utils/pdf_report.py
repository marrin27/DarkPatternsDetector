# utils/pdf_report.py
from __future__ import annotations

import io
from collections import Counter
from typing import Dict, List, Sequence, Tuple, Optional

from PIL import Image, ImageDraw, ImageFont

try:
    from fpdf import FPDF
except Exception as e:
    raise RuntimeError("Falta la dependencia 'fpdf2'. Instálala con: pip install fpdf2") from e

# --- Opcional: gráfico de tarta ---
_HAS_MPL = False
try:
    import matplotlib.pyplot as plt  # type: ignore
    import matplotlib as mpl         # type: ignore
    _HAS_MPL = True
except Exception:
    _HAS_MPL = False

# --- Dependencias del proyecto ---
try:
    from app.constants import LABELS, LABEL_DESCRIPTIONS, INTENT_BY_ID
except Exception:
    try:
        from app.constants import LABELS, LABEL_DESCRIPTIONS, INTENT_BY_ID
    except Exception:
        LABELS = {0: "Unknown"}
        LABEL_DESCRIPTIONS = {0: "Sin descripción disponible."}
        INTENT_BY_ID = {0: "Desconocida"}

# --------------------------------------------------------------------------------------
#                                   Config
# --------------------------------------------------------------------------------------
_IMAGE_EMBED_FORMAT = "JPEG"   # evita transparencias/perfiles que causan “negativo”
_JPEG_QUALITY       = 92

_GRID_STEP_PX       = 100      # separación grilla
_GRID_COLOR         = (210, 210, 210)  # tenue
_GRID_LABEL_COLOR   = (120, 120, 120)

_ID_MIN_SIZE        = 14       # px
_ID_SCALE           = 0.028    # % de min(W,H)
_ID_PAD             = 3        # px padding fondo etiqueta

_ROW_LINE_H         = 5.0      # alto de línea para MultiCell OCR

# --------------------------------------------------------------------------------------
#                                   PDF base
# --------------------------------------------------------------------------------------

class ReportPDF(FPDF):
    """
    FPDF configurado con:
      - Márgenes y auto page break sensatos
      - Fuente Unicode (DejaVu / Noto / Arial Unicode) con fallback a Helvetica
      - Helper .S() que sanea texto según fuente disponible
    """

    def __init__(self, orientation="P", unit="mm", format="A4"):
        super().__init__(orientation=orientation, unit=unit, format=format)
        self.set_auto_page_break(auto=True, margin=12)
        self.set_margins(left=12, top=12, right=12)
        self.c_margin = 1.2
        self.base_font: str = "Helvetica"
        self.register_fonts()

        # Colores
        self.COLOR_TEXT   = (33, 37, 41)
        self.COLOR_MUTED  = (108, 117, 125)
        self.COLOR_ACCENT = (255, 193, 7)
        self.COLOR_GRAY_2 = (206, 212, 218)

    def register_fonts(self):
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
        s = "" if text is None else str(text)
        if self.base_font in ("Helvetica", "Times", "Courier"):
            try:
                s = s.encode("latin-1", "replace").decode("latin-1")
            except Exception:
                s = s.encode("ascii", "replace").decode("ascii")
        return s

# --------------------------------------------------------------------------------------
#                          Helpers ancho/tabla y wrapping
# --------------------------------------------------------------------------------------

def _safe_cell(pdf: ReportPDF, w: float, h: float, txt: str = "", **kwargs):
    avail = pdf.w - pdf.r_margin - pdf.get_x()
    if avail < w:
        pdf.ln()
        pdf.set_x(pdf.l_margin)
    pdf.cell(w, h, txt, **kwargs)

def _wrap_text(pdf: ReportPDF, text: str, max_w_mm: float) -> List[str]:
    """
    Wrap manual por palabras usando get_string_width para asegurar ajuste al ancho.
    Devuelve lista de líneas. Mantiene ASCII seguro si no hay fuente Unicode.
    """
    s = pdf.S(text or "").replace("\r", "")
    words = s.split("\n")
    # convierto todos los saltos en “párrafos” y luego re-wrap por espacios
    lines: List[str] = []
    for para in words:
        tokens = para.split(" ")
        line = ""
        for tok in tokens:
            tok = pdf.S(tok)  # sanear
            candidate = tok if not line else (line + " " + tok)
            if pdf.get_string_width(candidate) <= max_w_mm - 2 * getattr(pdf, "c_margin", 0):
                line = candidate
            else:
                if line:
                    lines.append(line)
                # si una sola palabra no cabe, la cortamos por caracteres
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

# --------------------------------------------------------------------------------------
#                    Normalización imagen + grilla + anotaciones
# --------------------------------------------------------------------------------------

def _normalize_rgb(img: Image.Image) -> Image.Image:
    """RGB plano (sin alfa/paletas/CMYK) para evitar “negativo” en algunos visores."""
    if img.mode == "RGB":
        return img
    if img.mode in ("RGBA", "LA"):
        bg = Image.new("RGB", img.size, (255, 255, 255))
        alpha = img.split()[-1]
        rgb = img.convert("RGB")
        bg.paste(rgb, mask=alpha)
        return bg
    return img.convert("RGB")

def _draw_grid(draw: ImageDraw.ImageDraw, W: int, H: int, step: int):
    """Grilla tenue con etiquetas de coordenadas en ejes."""
    # Líneas verticales
    for x in range(0, W+1, step):
        draw.line([(x, 0), (x, H)], fill=_GRID_COLOR, width=1)
        # etiqueta X arriba
        label = str(x)
        try:
            font = ImageFont.truetype("arial.ttf", 12)
        except Exception:
            try:
                font = ImageFont.truetype("/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf", 12)
            except Exception:
                font = ImageFont.load_default()
        tw, th = draw.textbbox((0, 0), label, font=font)[2:]
        draw.rectangle([x+2, 2, x+2+tw+4, 2+th+4], fill=(255, 255, 255))
        draw.text((x+4, 4), label, fill=_GRID_LABEL_COLOR, font=font)
    # Líneas horizontales
    for y in range(0, H+1, step):
        draw.line([(0, y), (W, y)], fill=_GRID_COLOR, width=1)
        # etiqueta Y izquierda
        label = str(y)
        try:
            font = ImageFont.truetype("arial.ttf", 12)
        except Exception:
            try:
                font = ImageFont.truetype("/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf", 12)
            except Exception:
                font = ImageFont.load_default()
        tw, th = draw.textbbox((0, 0), label, font=font)[2:]
        draw.rectangle([2, y+2, 2+tw+4, y+2+th+4], fill=(255, 255, 255))
        draw.text((4, y+4), label, fill=_GRID_LABEL_COLOR, font=font)

def _draw_boxes_on_image(
    pil_img: Image.Image,
    detecciones: Sequence[Tuple[Tuple[int, int, int, int], str, float, str]],
) -> Image.Image:
    """
    Imagen normalizada, con grilla, cajas y etiquetas #ID grandes y legibles.
    """
    base = _normalize_rgb(pil_img)
    img = base.copy()
    draw = ImageDraw.Draw(img)
    W, H = img.size

    # 1) Grilla
    _draw_grid(draw, W, H, _GRID_STEP_PX)

    # 2) Fuente para ID (dinámica)
    size = max(_ID_MIN_SIZE, int(min(W, H) * _ID_SCALE))
    try:
        font = ImageFont.truetype("arial.ttf", size)
    except Exception:
        try:
            font = ImageFont.truetype("/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf", size)
        except Exception:
            font = ImageFont.load_default()

    # 3) Cajas + ID
    for idx, (box, _label, _score, _txt) in enumerate(detecciones, start=1):
        x1, y1, x2, y2 = map(int, box)
        # Caja ámbar
        draw.rectangle([x1, y1, x2, y2], outline=(255, 193, 7),
                       width=max(2, int(min(W, H) * 0.004)))
        # ID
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

# --------------------------------------------------------------------------------------
#                                  Gráfico de tarta
# --------------------------------------------------------------------------------------

def _build_distribution_chart(counts: Dict[str, int]) -> io.BytesIO | None:
    """PNG en memoria con paleta categórica (tab20) y clase top resaltada."""
    if not _HAS_MPL or not counts:
        return None
    labels = list(counts.keys())
    sizes  = [counts[k] for k in labels]

    buf = io.BytesIO()
    fig = plt.figure(figsize=(4.4, 3.4), dpi=160)
    ax  = fig.add_subplot(111)

    cmap = mpl.cm.get_cmap("tab20")
    colors = [cmap(i % 20) for i in range(len(sizes))]
    if sizes:
        max_i = max(range(len(sizes)), key=lambda i: sizes[i])
        colors[max_i] = (1.0, 0.76, 0.27, 1.0)  # ámbar

    wedges, texts, autotexts = ax.pie(
        sizes, labels=labels, autopct="%1.0f%%", startangle=90, colors=colors
    )
    ax.axis("equal")
    fig.tight_layout()
    fig.savefig(buf, format="png", bbox_inches="tight", dpi=160)
    plt.close(fig)
    buf.seek(0)
    return buf

# --------------------------------------------------------------------------------------
#                                     Secciones
# --------------------------------------------------------------------------------------

def _add_title(pdf: ReportPDF, title: str):
    pdf.set_font(pdf.base_font, "B", 18)
    pdf.set_text_color(*pdf.COLOR_TEXT)
    pdf.cell(0, 10, pdf.S(title), ln=True)
    pdf.ln(1)

def _add_subtitle(pdf: ReportPDF, subtitle: str):
    pdf.set_font(pdf.base_font, "", 12)
    pdf.set_text_color(*pdf.COLOR_MUTED)
    pdf.cell(0, 7, pdf.S(subtitle), ln=True)

def _add_how_to_read(pdf: ReportPDF):
    pdf.set_font(pdf.base_font, "B", 12)
    pdf.set_text_color(*pdf.COLOR_TEXT)
    pdf.cell(0, 8, pdf.S("Cómo leer este informe"), ln=True)
    pdf.set_font(pdf.base_font, "", 10)
    bullets = [
        "Portada y Glosario: resumen del objetivo y listado de categorías detectables.",
        "Estadísticas: distribución de detecciones por categoría (tarta) y tabla de frecuencias.",
        "Detalle por captura: imagen con grilla de coordenadas (x,y), cajas numeradas (#ID) y tabla:",
        "   · (cx,cy,w,h): centro y tamaño del bbox en píxeles.",
        "   · Conf.: probabilidad asignada por el clasificador multimodal.",
        "   · Categoría: etiqueta detectada.",
        "   · Texto (OCR): texto completo reconocido dentro del bbox.",
    ]
    for b in bullets:
        pdf.multi_cell(0, 5, pdf.S("• " + b))
    pdf.ln(1.5)

def _add_glossary(pdf: ReportPDF):
    pdf.set_font(pdf.base_font, "B", 12)
    pdf.set_text_color(*pdf.COLOR_TEXT)
    pdf.cell(0, 8, pdf.S("Glosario de categorías"), ln=True)
    pdf.set_font(pdf.base_font, "", 10)
    for k in sorted(LABELS.keys()):
        name   = LABELS.get(k, str(k))
        desc   = LABEL_DESCRIPTIONS.get(k, "Sin descripción disponible.")
        intent = INTENT_BY_ID.get(k, "Desconocida")
        pdf.set_text_color(*pdf.COLOR_TEXT)
        pdf.cell(0, 6, pdf.S(f"• {name}"), ln=True)
        pdf.set_text_color(*pdf.COLOR_MUTED)
        pdf.multi_cell(0, 5, pdf.S(f"   {desc}  (Intención: {intent})"))
        pdf.ln(0.8)

def _add_stats_page(
    pdf: ReportPDF,
    resumen: Dict[str, int],
    n_capturas: int,
    n_total: int,
    modo_empleado: Optional[str],
):
    pdf.add_page()
    _add_title(pdf, "Estadísticas")
    pdf.set_font(pdf.base_font, "", 11)
    pdf.set_text_color(*pdf.COLOR_TEXT)
    header = f"Capturas analizadas: {n_capturas}   ·   Detecciones totales: {n_total}"
    pdf.cell(0, 6, pdf.S(header), ln=True)
    if modo_empleado:
        pdf.cell(0, 6, pdf.S(f"Modo empleado: {modo_empleado}"), ln=True)
    pdf.ln(3)

    # Tarta
    chart = _build_distribution_chart(resumen) if resumen else None
    if chart is not None:
        x = pdf.get_x()
        y = pdf.get_y()
        try:
            pdf.image(chart, x=x, y=y, w=80)
            pdf.set_xy(x + 86, y)
        except Exception:
            pass

    # Tabla de frecuencias
    pdf.set_font(pdf.base_font, "B", 12)
    pdf.set_text_color(*pdf.COLOR_TEXT)
    pdf.cell(0, 7, pdf.S("Distribución de categorías"), ln=True)
    pdf.set_font(pdf.base_font, "", 10)

    if not resumen:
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

def _add_capture_detail_page(
    pdf: ReportPDF,
    idx: int,
    pil_img: Image.Image,
    detecciones: Sequence[Tuple[Tuple[int, int, int, int], str, float, str]],
):
    pdf.add_page()
    _add_title(pdf, f"Captura #{idx}")

    # Imagen anotada (grilla + cajas + ID)
    usable_w = pdf.w - pdf.l_margin - pdf.r_margin
    max_img_h = 140
    img_annot = _draw_boxes_on_image(pil_img, detecciones)

    w, h = img_annot.size
    scale = min(usable_w / float(w), max_img_h / float(h))
    fig_w = max(1.0, w * scale)
    fig_h = max(1.0, h * scale)

    # JPEG RGB en memoria (evita “negativo”)
    buf = io.BytesIO()
    _normalize_rgb(img_annot).save(buf, format=_IMAGE_EMBED_FORMAT, quality=_JPEG_QUALITY, subsampling=1)
    buf.seek(0)

    x0 = pdf.l_margin
    y0 = pdf.get_y()
    pdf.image(buf, x=x0, y=y0, w=fig_w, h=fig_h)
    pdf.set_y(y0 + fig_h + 4)

    # --- Tabla detecciones con OCR completo (MultiCell) ---
    pdf.set_font(pdf.base_font, "B", 11)
    pdf.set_text_color(*pdf.COLOR_TEXT)
    pdf.set_draw_color(*pdf.COLOR_GRAY_2)

    headers = ["ID", "(cx,cy,w,h)", "Conf.", "Categoría", "Texto (OCR)"]
    ratios  = [0.08, 0.28, 0.12, 0.21, 0.31]  # suman 1.0
    col_w   = [round(usable_w * r, 2) for r in ratios]

    # Cabecera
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

    # Filas con altura variable calculada por wrapping en OCR
    for ridx, (box, label, score, text) in enumerate(detecciones, start=1):
        x1, y1, x2, y2 = map(int, box)
        cx, cy = (x1 + x2) // 2, (y1 + y2) // 2
        coords = f"({cx},{cy},{x2-x1},{y2-y1})"

        # wrap OCR
        ocr_lines = _wrap_text(pdf, text or "", col_w[4])
        row_h = max(7.0, _ROW_LINE_H * max(1, len(ocr_lines)))

        # salto de página si no cabe la fila completa
        if pdf.get_y() + row_h > (pdf.h - pdf.b_margin):
            pdf.add_page()
            # repetir cabecera
            pdf.set_font(pdf.base_font, "B", 11)
            pdf.set_x(pdf.l_margin)
            for header, width in zip(headers, col_w):
                _safe_cell(pdf, width, 8, pdf.S(header), border=1, align="C")
            pdf.ln()
            pdf.set_font(pdf.base_font, "", 10)

        y_start = pdf.get_y()
        x_start = pdf.l_margin

        # ID
        pdf.set_xy(x_start, y_start)
        _safe_cell(pdf, col_w[0], row_h, pdf.S(str(ridx)), border=1, align="C")

        # Coords
        pdf.set_xy(x_start + col_w[0], y_start)
        _safe_cell(pdf, col_w[1], row_h, pdf.S(coords), border=1)

        # Conf
        pdf.set_xy(x_start + col_w[0] + col_w[1], y_start)
        _safe_cell(pdf, col_w[2], row_h, pdf.S(f"{float(score):.2f}"), border=1, align="C")

        # Categoría
        pdf.set_xy(x_start + col_w[0] + col_w[1] + col_w[2], y_start)
        _safe_cell(pdf, col_w[3], row_h, pdf.S(label), border=1)

        # OCR (MultiCell dentro del rectángulo)
        x_ocr = x_start + col_w[0] + col_w[1] + col_w[2] + col_w[3]
        pdf.set_xy(x_ocr, y_start)
        # borde del área OCR
        pdf.rect(x_ocr, y_start, col_w[4], row_h)
        # escribir líneas
        for line in ocr_lines:
            pdf.multi_cell(col_w[4], _ROW_LINE_H, pdf.S(line), border=0)
        # colocar cursor al final de la fila
        pdf.set_y(y_start + row_h)

# --------------------------------------------------------------------------------------
#                                 API pública
# --------------------------------------------------------------------------------------

def generar_pdf_informe(
    informe_data: Sequence[Tuple[Image.Image, Sequence[Tuple[Tuple[int, int, int, int], str, float, str]]]],
    output_path: str,
    modo_empleado: Optional[str] = None,
):
    """
    Genera el PDF de informe.

    Parameters
    ----------
    informe_data:
        Secuencia de tuplas (PIL.Image, detecciones)
        donde cada 'detecciones' es una secuencia de tuplas: ((x1,y1,x2,y2), label:str, score:float, ocr_text:str)
    output_path:
        Ruta del archivo PDF a escribir.
    modo_empleado:
        Se mostrará en portada/estadísticas (p.ej., "LIVE / Vigilancia en Vivo" o "AUDIT / Auditoría").
    """
    pdf = ReportPDF(orientation="P", unit="mm", format="A4")
    pdf.set_creator("Dark Patterns Auditor")
    pdf.set_author("Dark Patterns Auditor")
    pdf.set_title("Informe de patrones oscuros")

    # -------- Portada + Glosario + Cómo se lee --------
    pdf.add_page()
    _add_title(pdf, "Informe de patrones oscuros")
    if modo_empleado:
        pdf.set_font(pdf.base_font, "", 11)
        pdf.set_text_color(*pdf.COLOR_TEXT)
        pdf.cell(0, 6, pdf.S(f"Modo empleado: {modo_empleado}"), ln=True)
    pdf.ln(2)
    _add_how_to_read(pdf)
    _add_glossary(pdf)

    # -------- Estadísticas en página separada --------
    counter = Counter()
    for _img, dets in informe_data:
        for _box, label, _score, _txt in dets:
            counter[label] += 1
    resumen    = dict(sorted(counter.items(), key=lambda kv: (-kv[1], kv[0])))
    total_dets = sum(counter.values())
    _add_stats_page(pdf, resumen, n_capturas=len(informe_data), n_total=total_dets, modo_empleado=modo_empleado)

    # -------- Detalle por captura --------
    for idx, (pil_img, dets) in enumerate(informe_data, start=1):
        pil_img = _normalize_rgb(pil_img)
        _add_capture_detail_page(pdf, idx, pil_img, dets)

    # Guardar
    try:
        pdf.output(output_path)
    except PermissionError as e:
        raise PermissionError(
            "No se pudo guardar el PDF (¿archivo abierto en otro visor?). "
            "Cierra el visor o elige otra ruta."
        ) from e
    except Exception as e:
        raise RuntimeError(str(e)) from e
