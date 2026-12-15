import sys
import json
import os
import re
import requests
import unicodedata
from pathlib import Path

BASE_DIR = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(BASE_DIR))

from generation.rag_pipeline import ask_question

OLLAMA_MODEL = "qwen2.5:3b"
OLLAMA_BASE_URL = os.getenv(
    "OLLAMA_BASE_URL",
    "http://localhost:11434"
)
OLLAMA_URL = f"{OLLAMA_BASE_URL.rstrip('/')}/api/generate"
TIMEOUT = 180
BASE_DIR = Path(__file__).resolve().parent.parent
RESULTS_DIR = BASE_DIR / "results"
RESULTS_FILE = RESULTS_DIR / "faithfulness_results.json"

QUESTIONS = [
    "What is Retrieval Augmented Generation and how does it work?",
    "What is the Transformer architecture and how does self-attention work?",
    "What are sentence embeddings and how are they used?",
    "What is FAISS and how does similarity search work?",
    "What is the purpose of LoRA in fine-tuning large language models?"
]


def normalize_text(text):
    text = unicodedata.normalize("NFKC", str(text))
    text = text.replace("\u00ad", "")
    text = re.sub(r"\s+", " ", text)
    return text.casefold().strip()


def is_abstention(answer):
    phrases = [
        "i don't know",
        "i do not know",
        "not enough information",
        "cannot answer",
        "can't answer",
        "no relevant information",
        "unable to find"
    ]

    normalized = normalize_text(answer)

    return any(phrase in normalized for phrase in phrases)


def save_results(results):
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)

    with open(RESULTS_FILE, "w", encoding="utf-8") as file:
        json.dump(results, file, indent=4, ensure_ascii=False)


def load_results():
    if not RESULTS_FILE.exists():
        return []

    with open(RESULTS_FILE, "r", encoding="utf-8") as file:
        return json.load(file)


def build_context(retrieved_chunks):
    context = []

    for item in retrieved_chunks:
        chunk = item["chunk"]

        context.append({
            "source": chunk.get("filename", "Unknown"),
            "chunk_id": chunk.get("chunk_id"),
            "text": chunk.get("text", "")
        })

    return context


def verify_evidence(evidence, context):
    if not evidence:
        return False, None, None

    normalized_evidence = normalize_text(evidence)

    for item in context:
        normalized_source = normalize_text(item["text"])

        if normalized_evidence in normalized_source:
            return True, item["source"], item["chunk_id"]

    return False, None, None


def call_ollama(prompt):
    response = requests.post(
        OLLAMA_URL,
        json={
            "model": OLLAMA_MODEL,
            "prompt": prompt,
            "stream": False,
            "format": "json",
            "options": {
                "temperature": 0,
                "num_predict": 500
            }
        },
        timeout=TIMEOUT
    )

    response.raise_for_status()

    content = response.json().get("response", "{}")

    return json.loads(content)


def extract_claims(answer):
    prompt = f"""
Extract every factual claim from the answer.

Rules:
- Extract one factual statement per claim.
- Include short factual sentences.
- Do not add outside information.
- Do not include greetings or opinions.
- Return an empty list only if there are no factual claims.

Answer:
{answer}

Return JSON:
{{
    "claims": [
        "factual claim"
    ]
}}
"""

    try:
        result = call_ollama(prompt)

        claims = result.get("claims", [])

        claims = [
            str(claim).strip()
            for claim in claims
            if str(claim).strip()
        ]

        if claims:
            return claims

    except Exception as error:
        print("Claim extraction error:", error)

    sentences = re.split(r"(?<=[.!?])\s+", answer.strip())

    return [
        sentence.strip()
        for sentence in sentences
        if len(sentence.strip().split()) >= 5
    ]


def evaluate_claim(claim, context):
    context_text = "\n\n".join(
        f"Source: {item['source']}\n"
        f"Chunk ID: {item['chunk_id']}\n"
        f"Text: {item['text']}"
        for item in context
    )

    prompt = f"""
Evaluate whether the claim is supported by the provided context.

Rules:
- supported: Context provides sufficient factual support.
- unsupported: Context contradicts the claim or clearly fails to support it.
- uncertain: Evidence is insufficient or ambiguous.
- Do not use outside knowledge.
- Give an exact short quotation from the context if supported.
- Never invent evidence.

Claim:
{claim}

Context:
{context_text}

Return JSON:
{{
    "verdict": "supported",
    "evidence": "exact quotation from context"
}}
"""

    try:
        result = call_ollama(prompt)

        verdict = str(result.get("verdict", "uncertain")).lower()

        if verdict not in ["supported", "unsupported", "uncertain"]:
            verdict = "uncertain"

        evidence = str(result.get("evidence", "")).strip()

        verified, source, chunk_id = verify_evidence(
            evidence,
            context
        )

        if verdict == "supported" and not verified:
            verdict = "uncertain"

        return {
            "claim": claim,
            "verdict": verdict,
            "evidence": evidence,
            "evidence_verified": verified,
            "source": source,
            "chunk_id": chunk_id
        }

    except Exception as error:
        return {
            "claim": claim,
            "verdict": "uncertain",
            "evidence": "",
            "evidence_verified": False,
            "source": None,
            "chunk_id": None,
            "error": str(error)
        }


def evaluate_faithfulness(question, answer, retrieved_chunks):
    if is_abstention(answer):
        return {
            "status": "abstention",
            "faithfulness_score": None,
            "supported_claims": 0,
            "unsupported_claims": 0,
            "uncertain_claims": 0,
            "total_claims": 0,
            "claims": []
        }

    context = build_context(retrieved_chunks)

    extracted_claims = extract_claims(answer)

    if not extracted_claims:
        return {
            "status": "inconclusive",
            "faithfulness_score": None,
            "supported_claims": 0,
            "unsupported_claims": 0,
            "uncertain_claims": 0,
            "total_claims": 0,
            "claims": []
        }

    evaluated_claims = []

    for claim in extracted_claims:
        result = evaluate_claim(claim, context)
        evaluated_claims.append(result)

    supported = sum(
        item["verdict"] == "supported"
        for item in evaluated_claims
    )

    unsupported = sum(
        item["verdict"] == "unsupported"
        for item in evaluated_claims
    )

    uncertain = sum(
        item["verdict"] == "uncertain"
        for item in evaluated_claims
    )

    total_claims = len(evaluated_claims)

    score = (
        supported / total_claims
        if total_claims
        else None
    )

    return {
        "status": "evaluated",
        "faithfulness_score": score,
        "supported_claims": supported,
        "unsupported_claims": unsupported,
        "uncertain_claims": uncertain,
        "total_claims": total_claims,
        "claims": evaluated_claims,
        "message": (
            "Preliminary LLM-based evaluation. "
            "Score is supported claims divided by all extracted claims. "
            "Uncertain claims count as not verified. "
            "Manual review is required."
        )
    }


def run_evaluation():
    results = []

    for question in QUESTIONS:
        print("\nEvaluating:", question)

        try:
            result = ask_question(question)

            answer = result["answer"].split(
                "SOURCES USED:"
            )[0].strip()

            retrieved_chunks = result["retrieved_chunks"]

            evaluation = evaluate_faithfulness(
                question,
                answer,
                retrieved_chunks
            )

            results.append({
                "question": question,
                "answer": answer,
                "evaluation": evaluation
            })

            save_results(results)

            print("Status:", evaluation["status"])
            print("Supported:", evaluation["supported_claims"])
            print("Unsupported:", evaluation["unsupported_claims"])
            print("Uncertain:", evaluation["uncertain_claims"])

            if evaluation["faithfulness_score"] is not None:
                print(
                    "Support Coverage:",
                    round(evaluation["faithfulness_score"] * 100, 2),
                    "%"
                )

        except Exception as error:
            print("Error:", error)

    print("\nEvaluation completed.")
    print("Results saved to:", RESULTS_FILE)


if __name__ == "__main__":
    run_evaluation()
