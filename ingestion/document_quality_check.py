
import json
import re
import csv
from pathlib import Path
from collections import Counter

BASE_DIR = Path(__file__).resolve().parents[1]
INPUT_FILE = BASE_DIR / "data" / "processed" / "documents.jsonl"
OUTPUT_FILE = BASE_DIR / "data" / "processed" / "quality_report.csv"

documents = []

with open(INPUT_FILE, "r", encoding="utf-8") as file:
    for line in file:
        documents.append(json.loads(line))

results = []
all_texts = []

for doc in documents:
    text = doc["text"]
    words = text.split()

    cleaned_lines = [
        line.strip() for line in text.splitlines()
        if line.strip()
    ]

    line_counts = Counter(cleaned_lines)

    repeated_lines = sum(
        count - 1 for count in line_counts.values()
        if count > 1
    )

    duplicate_ratio = (
        repeated_lines / len(cleaned_lines) * 100
        if cleaned_lines else 0
    )

    replacement_chars = text.count("\ufffd")
    suspicious_chars = len(re.findall(r"[^\x00-\x7F]", text))

    status = "PASS"

    if len(words) < 500:
        status = "CHECK: LOW TEXT"

    elif replacement_chars > 10:
        status = "CHECK: ENCODING"

    elif duplicate_ratio > 20:
        status = "CHECK: REPETITION"

    results.append({
        "filename": doc["filename"],
        "pages": doc["total_pages"],
        "words": len(words),
        "characters": len(text),
        "empty_pages": sum(
            1 for page in doc["pages"] if not page["text"].strip()
        ),
        "repeated_lines": repeated_lines,
        "duplicate_line_percentage": round(duplicate_ratio, 2),
        "replacement_characters": replacement_chars,
        "status": status
    })

    all_texts.append(text)

with open(OUTPUT_FILE, "w", newline="", encoding="utf-8") as file:
    writer = csv.DictWriter(
        file,
        fieldnames=results[0].keys()
    )
    writer.writeheader()
    writer.writerows(results)

print("DOCUMENT QUALITY AUDIT")
print("-----------------------")
print("Total documents:", len(documents))
print("Total words:", sum(len(d["text"].split()) for d in documents))
print("Documents needing review:", sum(
    1 for r in results if r["status"] != "PASS"
))
print("Empty documents:", sum(
    1 for d in documents if not d["text"].strip()
))

print("\nDOCUMENT PREVIEW")

for doc in documents[:5]:
    print("\nFile:", doc["filename"])
    print("Text:", doc["text"][:300].replace("\n", " "))

print("\nQuality report saved:", OUTPUT_FILE)
