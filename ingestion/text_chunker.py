
import json
from pathlib import Path

BASE_DIR = Path(__file__).resolve().parents[1]

INPUT_FILE = BASE_DIR / "data" / "processed" / "cleaned_documents.jsonl"
OUTPUT_FILE = BASE_DIR / "data" / "processed" / "chunks.jsonl"

CHUNK_SIZE = 500
CHUNK_OVERLAP = 100
STEP_SIZE = CHUNK_SIZE - CHUNK_OVERLAP

all_chunks = []

with open(INPUT_FILE, "r", encoding="utf-8") as file:
    for line in file:
        document = json.loads(line)

        words = document["text"].split()

        for start in range(0, len(words), STEP_SIZE):
            end = start + CHUNK_SIZE
            chunk_words = words[start:end]

            if not chunk_words:
                break

            chunk = {
                "chunk_id": f"{document['document_id']}_{start}",
                "document_id": document["document_id"],
                "filename": document["filename"],
                "start_word": start,
                "end_word": min(end, len(words)),
                "text": " ".join(chunk_words)
            }

            all_chunks.append(chunk)

            if end >= len(words):
                break

OUTPUT_FILE.parent.mkdir(parents=True, exist_ok=True)

with open(OUTPUT_FILE, "w", encoding="utf-8") as file:
    for chunk in all_chunks:
        file.write(json.dumps(chunk, ensure_ascii=False) + "\n")

print("CHUNKING SUMMARY")
print("Documents processed:", len({c["document_id"] for c in all_chunks}))
print("Total chunks:", len(all_chunks))
print("Chunk size:", CHUNK_SIZE)
print("Chunk overlap:", CHUNK_OVERLAP)
print("Output saved:", OUTPUT_FILE)
