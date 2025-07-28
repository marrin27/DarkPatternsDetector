<<<<<<< HEAD
import io
import os
import tempfile
from fpdf import FPDF
from collections import Counter
from matplotlib import pyplot as plt
from PIL import Image, ImageDraw, ImageFont
import numpy as np

def corregir_colores_mss(pil_img):
    np_img = np.array(pil_img)
    if np_img.shape[2] == 3:
        np_img = np_img[..., ::-1]
    return Image.fromarray(np_img, 'RGB')

def generate_pie_chart(counts):
    labels = list(counts.keys())
    values = list(counts.values())
    total = sum(values)
    explode = [0.05] * len(labels)

    plt.figure(figsize=(6, 6))
    plt.pie(values, labels=[f"{l} ({v})" for l, v in zip(labels, values)],
            autopct=lambda p: f"{p:.1f}%" if p > 0 else "", startangle=140, explode=explode)
    plt.title("Distribución global de dark patterns detectados", fontsize=12)
    plt.tight_layout()

    buf = io.BytesIO()
    plt.savefig(buf, format='PNG')
    plt.close()
    buf.seek(0)
    return buf


def draw_boxes_and_grid(img, detecciones, step=100):
    img = img.convert("RGBA")
    overlay = Image.new("RGBA", img.size, (255, 255, 255, 0))
    draw = ImageDraw.Draw(overlay)
    width, height = img.size
    grid_color = (128, 128, 128, 128)
    font_small = ImageFont.load_default()
    font_large = ImageFont.truetype("arial.ttf", size=26) if os.name == "nt" else font_small
    font_coords = ImageFont.truetype("arial.ttf", size=22) if os.name == "nt" else font_small

    for x in range(0, width, step):
        draw.line([(x, 0), (x, height)], fill=grid_color, width=1)
        draw.text((x + 2, 2), str(x), fill="red", font=font_coords)

    for y in range(0, height, step):
        draw.line([(0, y), (width, y)], fill=grid_color, width=1)
        draw.text((2, y + 2), str(y), fill="red", font=font_coords)

    for (x1, y1, x2, y2, label, score, _, rec_id) in detecciones:
        draw.rectangle([x1, y1, x2, y2], outline="red", width=4)
        cx = int((x1 + x2) / 2)
        cy = int((y1 + y2) / 2)
        w = int(x2 - x1)
        h = int(y2 - y1)
        draw.text((x1 + 5, max(y1 - 28, 2)), f"#{rec_id}", fill="red", font=font_large)

    return Image.alpha_composite(img, overlay).convert("RGB")


class UnicodePDF(FPDF):
    def __init__(self):
        super().__init__()
        self.add_font("NotoSans", "", "NotoSans-Regular.ttf", uni=True)
        self.set_font("NotoSans", "", 12)


def generar_pdf_informe(informe_data, output_path="informe_darkpatterns.pdf"):
    pdf = UnicodePDF()
    pdf.set_auto_page_break(auto=True, margin=15)
    pdf.add_page()

    pdf.set_font("NotoSans", "", 16)
    pdf.cell(0, 10, "Resumen global de detecciones", ln=True)

    total_imgs = len(informe_data)
    total_detecciones = 0
    resumen_global = Counter()

    for _, detecciones in informe_data:
        for (_, label, _, _) in detecciones:
            resumen_global[label] += 1
            total_detecciones += 1

    pdf.set_font("NotoSans", "", 12)
    pdf.cell(0, 10, f"Número total de capturas procesadas: {total_imgs}", ln=True)
    pdf.cell(0, 10, f"Número total de regiones detectadas: {total_detecciones}", ln=True)

    if total_detecciones > 0:
        chart_buf = generate_pie_chart(resumen_global)
        img = Image.open(chart_buf).convert("RGB")
        with tempfile.NamedTemporaryFile(delete=False, suffix=".jpg") as tmp:
            img.save(tmp, format='JPEG')
            tmp.close()
            pdf.image(tmp.name, w=180)
            os.unlink(tmp.name)
    else:
        pdf.cell(0, 10, "No se detectaron dark patterns.", ln=True)

    for idx, (img, detecciones_raw) in enumerate(informe_data, 1):
        pdf.add_page()
        pdf.set_font("NotoSans", "", 14)
        pdf.cell(0, 10, f"Captura {idx}", ln=True)

        detecciones = []
        for i, (bbox, label, score, text) in enumerate(detecciones_raw, 1):
            x1, y1, x2, y2 = bbox
            detecciones.append((x1, y1, x2, y2, label, score, text, i))

        img = corregir_colores_mss(img)
        img = draw_boxes_and_grid(img, detecciones)

        with tempfile.NamedTemporaryFile(delete=False, suffix=".jpg") as tmp:
            img.save(tmp, format='JPEG')
            tmp.close()
            pdf.image(tmp.name, w=180)
            os.unlink(tmp.name)

        pdf.ln(5)
        pdf.set_font("NotoSans", "", 12)
        pdf.cell(0, 10, "Detalles de detecciones:", ln=True)
        pdf.ln(2)

        col_widths = [25, 60, 25, 75]
        headers = ["#ID", "(cx, cy, w, h)", "Confianza", "Categoría"]

        for header, width in zip(headers, col_widths):
            pdf.cell(width, 8, header, 1)
        pdf.ln()

        pdf.set_font("NotoSans", "", 10)
        for (x1, y1, x2, y2, label, score, _, i) in detecciones:
            cx = int((x1 + x2) / 2)
            cy = int((y1 + y2) / 2)
            w = int(x2 - x1)
            h = int(y2 - y1)
            coords = f"({cx},{cy},{w},{h})"
            pdf.cell(col_widths[0], 7, f"#{i}", 1)
            pdf.cell(col_widths[1], 7, coords, 1)
            pdf.cell(col_widths[2], 7, f"{score:.2f}", 1)
            pdf.cell(col_widths[3], 7, label, 1)
            pdf.ln()

    pdf.output(output_path)
=======
import io
import os
import tempfile
from fpdf import FPDF
from collections import Counter
from matplotlib import pyplot as plt
from PIL import Image, ImageDraw, ImageFont
import numpy as np

def corregir_colores_mss(pil_img):
    np_img = np.array(pil_img)
    if np_img.shape[2] == 3:
        np_img = np_img[..., ::-1]
    return Image.fromarray(np_img, 'RGB')

def generate_pie_chart(counts):
    labels = list(counts.keys())
    values = list(counts.values())
    total = sum(values)
    explode = [0.05] * len(labels)

    plt.figure(figsize=(6, 6))
    plt.pie(values, labels=[f"{l} ({v})" for l, v in zip(labels, values)],
            autopct=lambda p: f"{p:.1f}%" if p > 0 else "", startangle=140, explode=explode)
    plt.title("Distribución global de dark patterns detectados", fontsize=12)
    plt.tight_layout()

    buf = io.BytesIO()
    plt.savefig(buf, format='PNG')
    plt.close()
    buf.seek(0)
    return buf


def draw_boxes_and_grid(img, detecciones, step=100):
    img = img.convert("RGBA")
    overlay = Image.new("RGBA", img.size, (255, 255, 255, 0))
    draw = ImageDraw.Draw(overlay)
    width, height = img.size
    grid_color = (128, 128, 128, 128)
    font_small = ImageFont.load_default()
    font_large = ImageFont.truetype("arial.ttf", size=26) if os.name == "nt" else font_small
    font_coords = ImageFont.truetype("arial.ttf", size=22) if os.name == "nt" else font_small

    for x in range(0, width, step):
        draw.line([(x, 0), (x, height)], fill=grid_color, width=1)
        draw.text((x + 2, 2), str(x), fill="red", font=font_coords)

    for y in range(0, height, step):
        draw.line([(0, y), (width, y)], fill=grid_color, width=1)
        draw.text((2, y + 2), str(y), fill="red", font=font_coords)

    for (x1, y1, x2, y2, label, score, _, rec_id) in detecciones:
        draw.rectangle([x1, y1, x2, y2], outline="red", width=4)
        cx = int((x1 + x2) / 2)
        cy = int((y1 + y2) / 2)
        w = int(x2 - x1)
        h = int(y2 - y1)
        draw.text((x1 + 5, max(y1 - 28, 2)), f"#{rec_id}", fill="red", font=font_large)

    return Image.alpha_composite(img, overlay).convert("RGB")


class UnicodePDF(FPDF):
    def __init__(self):
        super().__init__()
        self.add_font("NotoSans", "", "NotoSans-Regular.ttf", uni=True)
        self.set_font("NotoSans", "", 12)


def generar_pdf_informe(informe_data, output_path="informe_darkpatterns.pdf"):
    pdf = UnicodePDF()
    pdf.set_auto_page_break(auto=True, margin=15)
    pdf.add_page()

    pdf.set_font("NotoSans", "", 16)
    pdf.cell(0, 10, "Resumen global de detecciones", ln=True)

    total_imgs = len(informe_data)
    total_detecciones = 0
    resumen_global = Counter()

    for _, detecciones in informe_data:
        for (_, label, _, _) in detecciones:
            resumen_global[label] += 1
            total_detecciones += 1

    pdf.set_font("NotoSans", "", 12)
    pdf.cell(0, 10, f"Número total de capturas procesadas: {total_imgs}", ln=True)
    pdf.cell(0, 10, f"Número total de regiones detectadas: {total_detecciones}", ln=True)

    if total_detecciones > 0:
        chart_buf = generate_pie_chart(resumen_global)
        img = Image.open(chart_buf).convert("RGB")
        with tempfile.NamedTemporaryFile(delete=False, suffix=".jpg") as tmp:
            img.save(tmp, format='JPEG')
            tmp.close()
            pdf.image(tmp.name, w=180)
            os.unlink(tmp.name)
    else:
        pdf.cell(0, 10, "No se detectaron dark patterns.", ln=True)

    for idx, (img, detecciones_raw) in enumerate(informe_data, 1):
        pdf.add_page()
        pdf.set_font("NotoSans", "", 14)
        pdf.cell(0, 10, f"Captura {idx}", ln=True)

        detecciones = []
        for i, (bbox, label, score, text) in enumerate(detecciones_raw, 1):
            x1, y1, x2, y2 = bbox
            detecciones.append((x1, y1, x2, y2, label, score, text, i))

        img = corregir_colores_mss(img)
        img = draw_boxes_and_grid(img, detecciones)

        with tempfile.NamedTemporaryFile(delete=False, suffix=".jpg") as tmp:
            img.save(tmp, format='JPEG')
            tmp.close()
            pdf.image(tmp.name, w=180)
            os.unlink(tmp.name)

        pdf.ln(5)
        pdf.set_font("NotoSans", "", 12)
        pdf.cell(0, 10, "Detalles de detecciones:", ln=True)
        pdf.ln(2)

        col_widths = [25, 60, 25, 75]
        headers = ["#ID", "(cx, cy, w, h)", "Confianza", "Categoría"]

        for header, width in zip(headers, col_widths):
            pdf.cell(width, 8, header, 1)
        pdf.ln()

        pdf.set_font("NotoSans", "", 10)
        for (x1, y1, x2, y2, label, score, _, i) in detecciones:
            cx = int((x1 + x2) / 2)
            cy = int((y1 + y2) / 2)
            w = int(x2 - x1)
            h = int(y2 - y1)
            coords = f"({cx},{cy},{w},{h})"
            pdf.cell(col_widths[0], 7, f"#{i}", 1)
            pdf.cell(col_widths[1], 7, coords, 1)
            pdf.cell(col_widths[2], 7, f"{score:.2f}", 1)
            pdf.cell(col_widths[3], 7, label, 1)
            pdf.ln()

    pdf.output(output_path)
>>>>>>> 08d9cad940a5bd501bbaabe7017adf3e0b0b8667
