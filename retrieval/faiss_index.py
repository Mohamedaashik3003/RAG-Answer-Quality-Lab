
import numpy as np
import faiss
from pathlib import Path

BASE_DIR = Path(__file__).resolve().parents[1]

EMBEDDING_FILE = BASE_DIR / "data" / "embeddings" / "embeddings.npy"
INDEX_DIR = BASE_DIR / "data" / "vector_store"

INDEX_DIR.mkdir(parents=True, exist_ok=True)

embeddings = np.load(EMBEDDING_FILE)

embeddings = embeddings.astype("float32")

dimension = embeddings.shape[1]

index = faiss.IndexFlatIP(dimension)

index.add(embeddings)

faiss.write_index(
    index,
    str(INDEX_DIR / "faiss.index")
)

print("\nFAISS INDEX SUMMARY")
print("Total vectors:", index.ntotal)
print("Vector dimensions:", dimension)
print("Index type: IndexFlatIP")
print("Index saved:", INDEX_DIR / "faiss.index")
