import markdown
import sys
import os
from xhtml2pdf import pisa

md_file = r"d:\BIOINFORMATICS\HACKATHON\SEPIQ 2026 Challenge\SEPIQ-2026-VHH-Epitope-Prediction\reports\SEPIQ2026_Technical_Report.md"
pdf_file = r"d:\BIOINFORMATICS\HACKATHON\SEPIQ 2026 Challenge\SEPIQ-2026-VHH-Epitope-Prediction\reports\SEPIQ2026_Technical_Report.pdf"

with open(md_file, "r", encoding="utf-8") as f:
    md_content = f.read()

# Convert to HTML
html_content = markdown.markdown(md_content)

# Add some basic styling and setup image paths
# xhtml2pdf handles images better if they are absolute, which they are in the MD, 
# but let's make sure they display well.
full_html = f"""
<html>
<head>
<style>
    @page {{
        size: a4 portrait;
        @frame content_frame {{
            left: 50pt; width: 512pt; top: 50pt; height: 692pt;
        }}
    }}
    body {{ font-family: Helvetica; font-size: 11pt; line-height: 1.5; }}
    h1 {{ font-family: Helvetica; font-size: 18pt; }}
    h2 {{ font-family: Helvetica; font-size: 14pt; }}
    h3 {{ font-family: Helvetica; font-size: 12pt; }}
    img {{ width: 100%; zoom: 50%; }}
    table {{ border: 1px solid #000; width: 100%; }}
    th {{ background-color: #eee; font-weight: bold; border-bottom: 1px solid #000; }}
    th, td {{ padding: 5px; }}
</style>
</head>
<body>
{html_content}
</body>
</html>
"""

# open output file for writing (truncated binary)
with open(pdf_file, "wb") as result_file:
    # convert HTML to PDF
    pisa_status = pisa.CreatePDF(
        full_html,
        dest=result_file)

if pisa_status.err:
    print(f"Error generating PDF: {pisa_status.err}")
    sys.exit(1)
else:
    print(f"Successfully generated PDF at {pdf_file}")
