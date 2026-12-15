
import json
import os
import requests
import faiss
import numpy as np
from sentence_transformers import SentenceTransformer
from pathlib import Path

BASE_DIR = Path(__file__).resolve().parent.parent

MODEL_NAME = "all-MiniLM-L6-v2"
OLLAMA_MODEL = "qwen2.5:3b"
OLLAMA_BASE_URL = os.getenv(
    "OLLAMA_BASE_URL",
    "http://localhost:11434"
)
TOP_K = 3

embedding_model = SentenceTransformer(MODEL_NAME)

index = faiss.read_index(
    str(BASE_DIR / "data/vector_store/faiss.index")
)

with open(
    BASE_DIR / "data/embeddings/chunk_metadata.jsonl",
    "r",
    encoding="utf-8"
) as file:
    metadata = [json.loads(line) for line in file]


def retrieve_chunks(question, top_k=TOP_K):
    query_embedding = embedding_model.encode(
        [question],
        normalize_embeddings=True
    )

    query_embedding = np.array(
        query_embedding,
        dtype="float32"
    )

    candidate_k = min(top_k * 5, index.ntotal)

    scores, indices = index.search(query_embedding, candidate_k)

    results = []
    seen_documents = set()

    for score, idx in zip(scores[0], indices[0]):
        if idx == -1:
            continue

        chunk = metadata[idx]
        document_id = chunk["document_id"]

        if document_id in seen_documents:
            continue

        seen_documents.add(document_id)

        results.append({
            "score": float(score),
            "chunk": chunk
        })

        if len(results) == top_k:
            break

    return results


def generate_answer(question, retrieved_chunks):
    context = ""

    for i, result in enumerate(retrieved_chunks, start=1):
        chunk = result["chunk"]

        context += (
            f"\n[Source {i}: {chunk['filename']}, "
            f"Chunk ID: {chunk['chunk_id']}]\n"
            f"{chunk['text']}\n"
        )

    prompt = f"""
You are a research assistant.

Answer the question using ONLY facts explicitly stated in the provided context. If the context does not explain a requested detail, say "The provided documents do not contain enough information to answer this part." Never expand abbreviations, invent definitions, or add facts from your general knowledge.

Rules:
1. Do not use outside knowledge.
2. Do not introduce technical terms that are not explained in the context.
3. Do not guess or assume missing information.
4. If a detail is not available, explicitly say it is not available.
5. Keep the answer clear and concise.
6. Add source numbers such as [Source 1] after supported statements.

Context:
{context}

Question:
{question}

Answer:
"""

    response = requests.post(
        f"{OLLAMA_BASE_URL.rstrip('/')}/api/generate",
        json={
            "model": OLLAMA_MODEL,
            "prompt": prompt,
            "stream": False,
            "options": {"temperature": 0}
        },
        timeout=180
    )

    response.raise_for_status()

    return response.json()["response"].strip()


def add_source_references(answer, retrieved_chunks):
    references = "\n\nSOURCES USED:\n"

    for i, result in enumerate(retrieved_chunks, start=1):
        chunk = result["chunk"]

        references += (
            f"[Source {i}] {chunk['filename']} "
            f"(Chunk ID: {chunk['chunk_id']})\n"
        )

    return answer + references


def ask_question(question):
    retrieved_chunks = retrieve_chunks(question)

    answer = generate_answer(question, retrieved_chunks)

    answer = add_source_references(
        answer,
        retrieved_chunks
    )

    return {
        "question": question,
        "answer": answer,
        "retrieved_chunks": retrieved_chunks
    }
