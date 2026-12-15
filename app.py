
import sys
import json
import streamlit as st
from pathlib import Path

BASE_DIR = Path(__file__).resolve().parent
sys.path.insert(0, str(BASE_DIR))

from generation.rag_pipeline import ask_question
from evaluation.faithfulness_evaluator import evaluate_faithfulness

st.set_page_config(
    page_title="RAG Answer Quality Lab",
    page_icon="🔬",
    layout="wide"
)

st.title("🔬 RAG Answer Quality Lab")
st.write("Research Paper Question Answering and Evaluation System")

evaluation_path = BASE_DIR / "results" / "faithfulness_results.json"

evaluation_results = []

if evaluation_path.exists():
    with open(evaluation_path, "r", encoding="utf-8") as file:
        evaluation_results = json.load(file)

saved_scores = [
    item["evaluation"]["faithfulness_score"]
    for item in evaluation_results
    if item.get("evaluation", {}).get("status") == "evaluated"
    and item["evaluation"].get("faithfulness_score") is not None
]

saved_average = (
    sum(saved_scores) / len(saved_scores) * 100
    if saved_scores else None
)

st.sidebar.title("Project Information")
st.sidebar.write("Research Documents: 24")
st.sidebar.write("Text Chunks: 695")
st.sidebar.write("Embedding Model: all-MiniLM-L6-v2")
st.sidebar.write("Vector Database: FAISS")
st.sidebar.write("LLM: Qwen 2.5 3B")

st.subheader("System Overview")

col1, col2, col3, col4 = st.columns(4)

col1.metric("Research Papers", "24")
col2.metric("Text Chunks", "695")
col3.metric("Retrieval Hit@5", "100%")
col4.metric(
    "Average Support Coverage",
    f"{saved_average:.2f}%" if saved_average is not None else "N/A"
)

st.caption(
    "Support coverage = supported claims / all extracted claims. "
    "Uncertain claims count as not verified. This is a preliminary "
    "LLM-based evaluation, not a ground-truth faithfulness score."
)

st.divider()

st.subheader("Ask Your Research Documents")

question = st.text_area(
    "Enter your question",
    placeholder="What is Retrieval Augmented Generation?"
)

if st.button("Generate Answer and Evaluate", type="primary"):

    if not question.strip():
        st.warning("Please enter a question.")

    else:
        with st.spinner("Retrieving documents and generating answer..."):

            try:
                result = ask_question(question)

                answer = result["answer"].split("SOURCES USED:")[0].strip()
                retrieved_chunks = result["retrieved_chunks"]

                st.subheader("Generated Answer")
                st.write(answer)

                st.divider()

                st.subheader("Live Answer Evaluation")

                with st.spinner("Evaluating answer faithfulness..."):
                    evaluation = evaluate_faithfulness(
                        question,
                        answer,
                        retrieved_chunks
                    )

                status = evaluation.get("status", "evaluated")
                score = evaluation.get("faithfulness_score")

                if status == "abstention":
                    st.info("The system abstained instead of generating an answer.")

                elif status == "inconclusive":
                    st.warning("The evaluator could not identify factual claims.")

                if score is not None:
                    st.metric("Verified-Support Coverage", f"{score * 100:.2f}%")
                else:
                    st.metric("Verified-Support Coverage", "N/A")

                supported = evaluation.get("supported_claims", 0)
                unsupported = evaluation.get("unsupported_claims", 0)
                uncertain = evaluation.get("uncertain_claims", 0)

                col1, col2, col3 = st.columns(3)

                col1.metric("Supported Claims", supported)
                col2.metric("Unsupported Claims", unsupported)
                col3.metric("Uncertain Claims", uncertain)

                st.divider()

                st.subheader("Claim-Level Analysis")

                evaluated_claims = evaluation.get("claims", [])

                if evaluated_claims:

                    for index, claim in enumerate(evaluated_claims, start=1):

                        verdict = claim.get("verdict", "uncertain")
                        claim_text = claim.get("claim", "Claim unavailable")

                        if verdict == "supported":
                            label = "SUPPORTED"
                            icon = "✅"
                        elif verdict == "unsupported":
                            label = "UNSUPPORTED"
                            icon = "❌"
                        else:
                            label = "UNCERTAIN"
                            icon = "⚠️"

                        with st.expander(
                            f"{icon} Claim {index}: {label}"
                        ):

                            st.write("**Claim:**", claim_text)

                            st.write(
                                "**Evidence verified:**",
                                "Yes" if claim.get("evidence_verified") else "No"
                            )

                            evidence = claim.get("evidence", "")

                            if evidence:
                                st.write("**Evidence quote:**")
                                st.info(evidence)

                            source = claim.get("source", "")

                            if source:
                                st.write("**Source document:**", source)

                            chunk_id = claim.get("chunk_id")

                            if chunk_id is not None:
                                st.write("**Chunk ID:**", chunk_id)

                else:
                    st.info("No claim-level details were returned by the evaluator.")

                st.caption(
                    "Exact evidence matching checks whether a quotation appears "
                    "in retrieved text. It does not independently prove semantic "
                    "support. LLM judgments require manual review."
                )

                st.divider()

                st.subheader("Retrieved Sources")

                for i, item in enumerate(retrieved_chunks, start=1):

                    chunk = item["chunk"]

                    with st.expander(f"Source {i}: {chunk['filename']}"):

                        st.write("Chunk ID:", chunk["chunk_id"])
                        st.write("Similarity Score:", round(item["score"], 4))
                        st.write(chunk["text"])

            except Exception as error:
                st.error(f"Error: {error}")

st.divider()

st.subheader("Saved Evaluation Results")

if evaluation_results:

    evaluated_results = [
        item for item in evaluation_results
        if item.get("evaluation", {}).get("status") == "evaluated"
    ]

    abstention_count = sum(
        item.get("evaluation", {}).get("status") == "abstention"
        for item in evaluation_results
    )

    inconclusive_count = sum(
        item.get("evaluation", {}).get("status") == "inconclusive"
        for item in evaluation_results
    )

    col1, col2, col3 = st.columns(3)

    col1.metric("Evaluated Answers", len(evaluated_results))
    col2.metric("Abstentions", abstention_count)
    col3.metric("Inconclusive", inconclusive_count)

    st.dataframe(
        [
            {
                "Question": item.get("question", ""),
                "Status": item["evaluation"].get("status", "unknown"),
                "Support Coverage": (
                    f"{item['evaluation']['faithfulness_score'] * 100:.2f}%"
                    if item["evaluation"].get("faithfulness_score") is not None
                    else "N/A"
                ),
                "Supported": item["evaluation"].get("supported_claims", 0),
                "Unsupported": item["evaluation"].get("unsupported_claims", 0),
                "Uncertain": item["evaluation"].get("uncertain_claims", 0)
            }
            for item in evaluation_results
            if "evaluation" in item
        ],
        use_container_width=True
    )

else:
    st.info("Run the faithfulness evaluator to display saved results.")

st.divider()

st.caption(
    "Built using Python | Sentence Transformers | FAISS | "
    "Ollama | Streamlit"
)
