import os
import datetime
from collections import defaultdict
from PIL import Image, ImageDraw, ImageFont
from fpdf import FPDF
from PyQt6.QtWidgets import QFileDialog
import matplotlib.pyplot as plt

# Configuración de etiquetas
LABELS = {
    0: "Intrusive pop-ups",
    1: "Trick wording",
    2: "Visual interference",
    3: "Preselection",
    4: "Fake Urgency",
    5: "Deceptive offer",
    6: "Obstruction",
    7: "Fake social proof",
    8: "Confirmshaming",
    9: "Forced Action",
    10: "Forced Continuity",
    11: "Hidden Information",
    12: "Hidden costs"
}

def draw_boxes_on_image(image, detections):
    draw = ImageDraw.Draw(image)
    for box, label, score, text in detections:
        x1, y1, x2, y2 = box
        draw.rectangle([x1, y1, x2, y2], outline="red", width=3)
        draw.text((x1 + 4, y1 - 10), f"{label} ({score:.2f})", fill="red")
    return image


def generate_summary_chart(counts, path):
    labels = list(counts.keys())
    values = list(counts.values())

    plt.figure(figsize=(8, 4))
    plt.barh(labels, values)
    plt.title("Distribución global de dark patterns detectados")
    plt.tight_layout()
    plt.savefig(path)
    plt.close()


def generar_pdf_informe(lista_detecciones, output_path=None):
    resumen_global = defaultdict(int)
    pdf = FPDF()
    captura_id = 1

    # === Contar totales globales ===
    for _, detections in lista_detecciones:
        for _, label, _, _ in detections:
            resumen_global[label] += 1

    # === Página de resumen general ===
    pdf.add_page()
    pdf.set_font("Arial", "B", 16)
    pdf.cell(0, 10, "Informe de detección de dark patterns", ln=True)
    pdf.ln(4)
    pdf.set_font("Arial", "", 12)
    pdf.cell(0, 10, f"Total de capturas analizadas: {len(lista_detecciones)}", ln=True)
    total_pads = sum(resumen_global.values())
    pdf.cell(0, 10, f"Total de regiones con dark patterns: {total_pads}", ln=True)
    pdf.ln(4)

    for label, count in resumen_global.items():
        pdf.cell(0, 8, f"{label}: {count}", ln=True)

    # === Gráfico resumen ===
    chart_path = "report_output/resumen.png"
    generate_summary_chart(resumen_global, chart_path)
    pdf.image(chart_path, x=30, y=pdf.get_y() + 5, w=150)
    pdf.add_page()

    # === Página por captura ===
    for img, detections in lista_detecciones:
        timestamp = datetime.datetime.now().strftime("%Y%m%d_%H%M%S_%f")
        image_path = f"report_frames/frame_{captura_id}_{timestamp}.jpg"
        img.save(image_path)
        drawn = draw_boxes_on_image(img.copy(), detections)
        drawn.save(image_path)

        pdf.set_font("Arial", "B", 14)
        pdf.cell(0, 10, f"Captura {captura_id}", ln=True)
        pdf.image(image_path, x=20, y=pdf.get_y(), w=170)
        pdf.ln(105)

        pdf.set_font("Arial", "B", 10)
        pdf.cell(40, 8, "Coordenadas", 1)
        pdf.cell(50, 8, "Clase", 1)
        pdf.cell(25, 8, "Confianza", 1)
        pdf.cell(75, 8, "Texto OCR", 1)
        pdf.ln()

        pdf.set_font("Arial", "", 9)
        for box, label, score, text in detections:
            pdf.cell(40, 6, str(box), 1)
            pdf.cell(50, 6, label, 1)
            pdf.cell(25, 6, f"{score:.2f}", 1)
            pdf.cell(75, 6, text[:50], 1)
            pdf.ln()

        pdf.add_page()
        captura_id += 1

    # === Guardar PDF final ===
    if output_path is None:
        output_path = f"report_output/informe_darkpatterns_{datetime.datetime.now().strftime('%Y%m%d_%H%M%S')}.pdf"
    pdf.output(output_path)
    print(f"[✓] Informe guardado en: {output_path}")
