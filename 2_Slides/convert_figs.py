"""
Convert paper PDF figures to PNG for use in Quarto/Reveal.js slides.

Requirements:
    pip install PyMuPDF

Usage (run from the 2_Slides/ directory):
    python convert_figs.py

Source : ../0_Paper/1_Figures/*.pdf
Output : ./figures/*.png  (2× zoom, ~144 DPI)
"""

import os
import sys

try:
    import fitz  # PyMuPDF
except ImportError:
    print("ERROR: PyMuPDF not found. Install with:  pip install PyMuPDF")
    sys.exit(1)

SRC_DIR = os.path.join("..", "0_Paper", "1_Figures")
DST_DIR = "figures"
ZOOM    = 2.5   # 2.5× → ~180 DPI on a 72-dpi PDF page — crisp on 1080p display

os.makedirs(DST_DIR, exist_ok=True)

pdf_files = sorted(f for f in os.listdir(SRC_DIR) if f.lower().endswith(".pdf"))

if not pdf_files:
    print(f"No PDF files found in {SRC_DIR}")
    sys.exit(0)

print(f"Converting {len(pdf_files)} figures  {SRC_DIR}  -->  {DST_DIR}/\n")

mat = fitz.Matrix(ZOOM, ZOOM)

for fn in pdf_files:
    src = os.path.join(SRC_DIR, fn)
    dst = os.path.join(DST_DIR, fn.replace(".pdf", ".png"))
    try:
        doc  = fitz.open(src)
        page = doc[0]                   # first page only
        pix  = page.get_pixmap(matrix=mat, alpha=False)
        pix.save(dst)
        doc.close()
        print(f"  OK  {fn:40s}  -->  {dst}")
    except Exception as e:
        print(f"  ERR {fn}: {e}")

print(f"\nDone! {len(pdf_files)} PNGs written to ./{DST_DIR}/")
