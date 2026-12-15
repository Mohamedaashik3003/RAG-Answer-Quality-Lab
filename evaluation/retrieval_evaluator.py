
import json
import faiss
from pathlib import Path
from sentence_transformers import SentenceTransformer

BASE_DIR = Path(__file__).resolve().parents[1]

TEST_FILE = BASE_DIR / "evaluation" / "test_questions.json"
INDEX_FILE = BASE_DIR / "data" / "vector_store" / "faiss.index"
METADATA_FILE = BASE_DIR / "data" / "embeddings" / "chunk_metadata.jsonl"

MODEL_NAME = "sentence-transformers/all-MiniLM-L6-v2"
TOP_K = 5

model = SentenceTransformer(MODEL_NAME)
index = faiss.read_index(str(INDEX_FILE))

with open(TEST_FILE, "r", encoding="utf-8") as file:
    test_questions = json.load(file)

chunks = []

with open(METADATA_FILE, "r", encoding="utf-8") as file:
    for line in file:
        chunks.append(json.loads(line))

hits = 0
results = []

for item in test_questions:
    question = item["question"]
    relevant_documents = set(item["relevant_documents"])

    query_embedding = model.encode(
        [question],
        convert_to_numpy=True,
        normalize_embeddings=True
    ).astype("float32")

    scores, indices = index.search(query_embedding, TOP_K)

    retrieved_documents = []

    for idx in indices[0]:
        if idx >= 0:
            retrieved_documents.append(chunks[idx]["filename"])

    hit = bool(
        relevant_documents.intersection(retrieved_documents)
    )

    if hit:
        hits += 1

    results.append({
        "question": question,
        "hit": hit,
        "retrieved_documents": retrieved_documents
    })

    print("\nQUESTION:", question)
    print("HIT:", hit)
    print("RETRIEVED DOCUMENTS:", retrieved_documents)

hit_rate = hits / len(test_questions)

print("\n" + "=" * 50)
print("RETRIEVAL EVALUATION SUMMARY")
print("=" * 50)
print("Total questions:", len(test_questions))
print("Successful hits:", hits)
print("Failed hits:", len(test_questions) - hits)
print("Top-5 Retrieval Hit-Rate:", round(hit_rate * 100, 2), "%")
