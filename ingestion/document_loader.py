
import fitz
import json
import csv
from pathlib import Path

BASE_DIR = Path(__file__).resolve().parents[1]
INPUT_DIR = BASE_DIR / "data" / "documents"
OUTPUT_DIR = BASE_DIR / "data" / "processed"

OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

all_documents = []
validation_results = []

pdf_files = sorted(INPUT_DIR.glob("*.pdf"))

print("Total PDFs found:", len(pdf_files))

for pdf_path in pdf_files:
    try:
        with fitz.open(pdf_path) as pdf:
            pages = []
            total_words = 0
            empty_pages = 0

            for page_number, page in enumerate(pdf, start=1):
                text = page.get_text("text").strip()

                if not text:
                    empty_pages += 1

                word_count = len(text.split())
                total_words += word_count

                pages.append({
                    "page_number": page_number,
                    "text": text
                })

            document_text = "\n\n".join(
                page["text"] for page in pages if page["text"]
            )

            document = {
                "document_id": pdf_path.stem,
                "filename": pdf_path.name,
                "total_pages": len(pdf),
                "total_words": total_words,
                "text": document_text,
                "pages": pages
            }

            all_documents.append(document)

            validation_results.append({
                "filename": pdf_path.name,
                "pages": len(pdf),
                "words": total_words,
                "empty_pages": empty_pages,
                "status": "PASS" if total_words > 100 else "CHECK"
            })

            print(f"Processed: {pdf_path.name} | Words: {total_words}")

    except Exception as error:
        validation_results.append({
            "filename": pdf_path.name,
            "pages": 0,
            "words": 0,
            "empty_pages": 0,
            "status": f"FAILED: {error}"
        })

json_path = OUTPUT_DIR / "documents.jsonl"

with open(json_path, "w", encoding="utf-8") as file:
    for document in all_documents:
        file.write(json.dumps(document, ensure_ascii=False) + "\n")

csv_path = OUTPUT_DIR / "validation_report.csv"

with open(csv_path, "w", newline="", encoding="utf-8") as file:
    writer = csv.DictWriter(
        file,
        fieldnames=[
            "filename",
            "pages",
            "words",
            "empty_pages",
            "status"
        ]
    )

    writer.writeheader()
    writer.writerows(validation_results)

print("\nDOCUMENT INGESTION SUMMARY")
print("PDF files:", len(pdf_files))
print("Successfully processed:", len(all_documents))
print("Failed:", len(pdf_files) - len(all_documents))
print("Total extracted words:", sum(d["total_words"] for d in all_documents))
print("JSONL saved:", json_path)
print("Validation report saved:", csv_path)
