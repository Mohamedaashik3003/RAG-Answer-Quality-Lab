
import json
import faiss
from pathlib import Path
from sentence_transformers import SentenceTransformer

BASE_DIR = Path(__file__).resolve().parents[1]

INDEX_FILE = BASE_DIR / "data" / "vector_store" / "faiss.index"
METADATA_FILE = BASE_DIR / "data" / "embeddings" / "chunk_metadata.jsonl"

MODEL_NAME = "sentence-transformers/all-MiniLM-L6-v2"

model = SentenceTransformer(MODEL_NAME)
index = faiss.read_index(str(INDEX_FILE))

chunks = []

with open(METADATA_FILE, "r", encoding="utf-8") as file:
    for line in file:
        chunks.append(json.loads(line))

question = "What is FAISS and how does similarity search work?"

query_embedding = model.encode(
    [question],
    convert_to_numpy=True,
    normalize_embeddings=True
)

query_embedding = query_embedding.astype("float32")

scores, indices = index.search(query_embedding, 10)

print("\nSEMANTIC SEARCH RESULTS")
print("Question:", question)

for rank, (score, idx) in enumerate(zip(scores[0], indices[0]), start=1):
    chunk = chunks[idx]

    print("\nRank:", rank)
    print("Similarity score:", round(float(score), 4))
    print("Document:", chunk["filename"])
    print("Chunk ID:", chunk["chunk_id"])
    print("Text:", chunk["text"])
    print("-" * 60)
