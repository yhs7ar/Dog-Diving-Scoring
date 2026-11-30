"""Desk-only helper: dump the meeting-notes PDF page-by-page so claims can be
cited by PDF page number (the brief requires citations that resolve).

Not a pipeline run: reads one PDF, writes one text file under out/prebake/.
"""
from pypdf import PdfReader

SRC = r"C:/Users/harri/Downloads/Dog Diving Weekly Meeting Notes.pdf"
OUT = r"C:/Users/harri/Documents/GitHub/Dog-Diving-Scoring/test-bench-11-7/out/prebake/_brain_pdf.txt"

r = PdfReader(SRC)
pages = [(i + 1, (pg.extract_text() or "")) for i, pg in enumerate(r.pages)]
with open(OUT, "w", encoding="utf-8") as fh:
    for i, t in pages:
        fh.write(f"\n===== PAGE {i} =====\n{t}")
print("pages", len(pages), "chars", sum(len(t) for _, t in pages))
print("blank/near-blank:", [(i, len(t)) for i, t in pages if len(t.strip()) < 40])
for i, t in pages:
    print(f"\n--- p{i} ({len(t)} chars) ---")
    print(t[:500].replace("\n", " | "))
