
import pandas as pd
from reportlab.lib import colors
from reportlab.lib.pagesizes import landscape, A4
from reportlab.platypus import (
    SimpleDocTemplate, Table, TableStyle,
    Paragraph, Spacer
)
from reportlab.lib.styles import getSampleStyleSheet, ParagraphStyle
from reportlab.lib.enums import TA_CENTER
from reportlab.lib.units import mm

# Read prediction CSV
df = pd.read_csv(
    "outputs/behaviour_classification/prediction_table.csv"
)

# PDF setup
pdf = SimpleDocTemplate(
    "Elephant_Prediction_Report.pdf",
    pagesize=landscape(A4),
    rightMargin=15*mm,
    leftMargin=15*mm,
    topMargin=15*mm,
    bottomMargin=15*mm
)

styles = getSampleStyleSheet()

title_style = ParagraphStyle(
    "CustomTitle",
    parent=styles["Title"],
    alignment=TA_CENTER,
    fontSize=17,
    textColor=colors.HexColor("#17365D"),
    spaceAfter=8
)

subtitle_style = ParagraphStyle(
    "Subtitle",
    parent=styles["Normal"],
    alignment=TA_CENTER,
    fontSize=9,
    textColor=colors.grey
)

content = []

content.append(Paragraph(
    "ELEPHANT CLASSIFICATION",
    title_style
))

content.append(Paragraph(
    "Actual vs Predicted Results",
    subtitle_style
))

content.append(Spacer(1, 12))

# Format table values
df = df.fillna("-").astype(str)

data = [df.columns.tolist()] + df.values.tolist()

table = Table(
    data,
    repeatRows=1,
    hAlign="CENTER"
)

table.setStyle(TableStyle([
    ("BACKGROUND", (0, 0), (-1, 0),
     colors.HexColor("#17365D")),
    ("TEXTCOLOR", (0, 0), (-1, 0), colors.white),
    ("FONTNAME", (0, 0), (-1, 0), "Helvetica-Bold"),
    ("FONTNAME", (0, 1), (-1, -1), "Helvetica"),
    ("FONTSIZE", (0, 0), (-1, -1), 7),
    ("GRID", (0, 0), (-1, -1), 0.5, colors.grey),
    ("ALIGN", (0, 0), (-1, -1), "CENTER"),
    ("VALIGN", (0, 0), (-1, -1), "MIDDLE"),
    ("ROWBACKGROUNDS", (0, 1), (-1, -1),
     [colors.white, colors.HexColor("#EAF0F6")]),
    ("TOPPADDING", (0, 0), (-1, -1), 6),
    ("BOTTOMPADDING", (0, 0), (-1, -1), 6),
]))

content.append(table)

def add_page_number(canvas, doc):
    canvas.saveState()
    canvas.setFont("Helvetica", 8)
    canvas.drawRightString(
        280*mm, 8*mm,
        f"Page {doc.page}"
    )
    canvas.restoreState()

pdf.build(
    content,
    onFirstPage=add_page_number,
    onLaterPages=add_page_number
)

print("Professional PDF report created!")
