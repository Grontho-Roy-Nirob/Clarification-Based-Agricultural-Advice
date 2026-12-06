import pymupdf
import pytesseract
import json
from PIL import Image
from pathlib import Path

# Project directories
BASE_DIR = Path(__file__).resolve().parent.parent
PDF_DIR = BASE_DIR / "data" / "raw_pdfs"
OUTPUT_DIR = BASE_DIR / "data" / "processed"

OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

# Tesseract path
pytesseract.pytesseract.tesseract_cmd = (
    r"C:\Program Files\Tesseract-OCR\tesseract.exe"
)

documents = []

# Process all PDF files
for pdf_path in sorted(PDF_DIR.glob("*.pdf")):

    print(f"\nExtracting: {pdf_path.name}")

    pdf = pymupdf.open(pdf_path)
    pages = []

    for page_number, page in enumerate(pdf, start=1):

        print(f"  Processing page {page_number}...")

        # Convert PDF page to image
        pix = page.get_pixmap(
            matrix=pymupdf.Matrix(3, 3),
            alpha=False
        )

        image = Image.frombytes(
            "RGB",
            [pix.width, pix.height],
            pix.samples
        )

        # Bengali + English OCR
        text = pytesseract.image_to_string(
            image,
            lang="ben+eng",
            config="--psm 6"
        )

        pages.append({
            "page_number": page_number,
            "text": text.strip()
        })

    documents.append({
        "document_name": pdf_path.name,
        "total_pages": len(pdf),
        "pages": pages
    })

    pdf.close()

# Save all extracted text
output_file = OUTPUT_DIR / "extracted_text.json"

with open(output_file, "w", encoding="utf-8") as file:
    json.dump(documents, file, ensure_ascii=False, indent=4)

print("\nAll PDF OCR extraction completed!")
print(f"Total PDFs extracted: {len(documents)}")
print(f"Output saved at: {output_file}")