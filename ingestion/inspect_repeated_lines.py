
import json
from pathlib import Path

BASE_DIR = Path(__file__).resolve().parents[1]
INPUT_FILE = BASE_DIR / "data" / "processed" / "documents.jsonl"

target = "1706.03762_attention_transformers.pdf"

with open(INPUT_FILE, "r", encoding="utf-8") as file:
    documents = [json.loads(line) for line in file]

document = next(
    doc for doc in documents
    if doc["filename"] == target
)

text = document["text"]

for token in ["<pad>", "<EOS>"]:
    print("\nSearching for:", token)

    position = text.find(token)

    if position != -1:
        print("Position:", position)
        print("Surrounding text:")
        print(text[max(0, position-200):position+200])
    else:
        print("Token not found")
