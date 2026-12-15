
import json
import numpy as np
from pathlib import Path
from sentence_transformers import SentenceTransformer

BASE_DIR = Path(__file__).resolve().parents[1]

INPUT_FILE = BASE_DIR / "data" / "processed" / "chunks.jsonl"
OUTPUT_DIR = BASE_DIR / "data" / "embeddings"

OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

MODEL_NAME = "sentence-transformers/all-MiniLM-L6-v2"

model = SentenceTransformer(MODEL_NAME)

chunks = []

with open(INPUT_FILE, "r", encoding="utf-8") as file:
    for line in file:
        chunks.append(json.loads(line))

texts = [chunk["text"] for chunk in chunks]

embeddings = model.encode(
    texts,
    batch_size=32,
    show_progress_bar=True,
    convert_to_numpy=True,
    normalize_embeddings=True
)

np.save(OUTPUT_DIR / "embeddings.npy", embeddings)

with open(OUTPUT_DIR / "chunk_metadata.jsonl", "w", encoding="utf-8") as file:
    for chunk in chunks:
        file.write(json.dumps(chunk, ensure_ascii=False) + "\n")

print("\nEMBEDDING GENERATION SUMMARY")
print("Total chunks:", len(chunks))
print("Embedding shape:", embeddings.shape)
print("Embedding dimensions:", embeddings.shape[1])
print("Embeddings saved:", OUTPUT_DIR / "embeddings.npy")
print("Metadata saved:", OUTPUT_DIR / "chunk_metadata.jsonl")
