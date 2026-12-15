
import json
import re
from pathlib import Path

BASE_DIR = Path(__file__).resolve().parents[1]

INPUT_FILE = BASE_DIR / "data" / "processed" / "documents.jsonl"
OUTPUT_FILE = BASE_DIR / "data" / "processed" / "cleaned_documents.jsonl"

REFERENCE_PATTERN = re.compile(
    r"(?im)^[ \t]*(?:references(?: and notes)?|bibliography|works cited)[ \t]*$"
)

APPENDIX_PATTERN = re.compile(
    r"(?im)^[ \t]*(?:appendix(?:[ \t]+[A-Z0-9]+)?|[A-Z][ \t]*\.[ \t]*\d+(?:\.\d+)*|[A-Z][ \t]*\.[ \t]*[A-Z][ \t]*\.[ \t]*\d+)[^\n]*$"
)

cleaned_documents = []
total_removed_words = 0
documents_with_references = 0

with open(INPUT_FILE, "r", encoding="utf-8") as file:
    for line in file:
        document = json.loads(line)
        original_text = document["text"]

        cleaned_text = re.sub(
            r"<pad>|<EOS>",
            "",
            original_text,
            flags=re.IGNORECASE
        )

        removed_reference_words = 0

        reference_match = REFERENCE_PATTERN.search(cleaned_text)

        if reference_match:
            appendix_match = APPENDIX_PATTERN.search(
                cleaned_text,
                reference_match.end()
            )

            if appendix_match:
                reference_text = cleaned_text[
                    reference_match.start():appendix_match.start()
                ]

                cleaned_text = (
                    cleaned_text[:reference_match.start()]
                    + cleaned_text[appendix_match.start():]
                )
            else:
                reference_text = cleaned_text[reference_match.start():]
                cleaned_text = cleaned_text[:reference_match.start()]

            removed_reference_words = len(reference_text.split())
            documents_with_references += 1

        cleaned_text = re.sub(r"[ \t]+", " ", cleaned_text)
        cleaned_text = re.sub(r"\n{3,}", "\n\n", cleaned_text)
        cleaned_text = re.sub(
            r"(?m)^[ \t]+|[ \t]+$",
            "",
            cleaned_text
        )

        document["original_word_count"] = len(original_text.split())
        document["cleaned_word_count"] = len(cleaned_text.split())
        document["removed_reference_words"] = removed_reference_words
        document["text"] = cleaned_text

        total_removed_words += removed_reference_words
        cleaned_documents.append(document)

OUTPUT_FILE.parent.mkdir(parents=True, exist_ok=True)

with open(OUTPUT_FILE, "w", encoding="utf-8") as file:
    for document in cleaned_documents:
        file.write(json.dumps(document, ensure_ascii=False) + "\n")

print("\nDOCUMENT CLEANING SUMMARY")
print("Documents processed:", len(cleaned_documents))
print("Documents with detected references:", documents_with_references)
print("Total reference words removed:", total_removed_words)
print("Original words:", sum(d["original_word_count"] for d in cleaned_documents))
print("Cleaned words:", sum(d["cleaned_word_count"] for d in cleaned_documents))
print("Output saved:", OUTPUT_FILE)
