# RAG Answer Quality Lab

An AI-powered Research Paper Question Answering and Evaluation System using Retrieval-Augmented Generation (RAG), FAISS, Sentence Transformers, and Ollama.

## Project Overview

RAG Answer Quality Lab allows users to ask questions about research papers and receive context-aware answers generated using a local Large Language Model.

It also evaluates generated answers through claim-level analysis to identify supported, unsupported, and uncertain claims.

## Key Features

- Research paper PDF ingestion and text extraction.
- Text cleaning and preprocessing.
- Overlapping text chunk generation.
- Sentence embedding generation.
- FAISS vector similarity search.
- Retrieval-Augmented Generation using Qwen 2.5 3B.
- Claim-level answer evaluation.
- Evidence quotation verification.
- Source document and chunk identification.
- Interactive Streamlit dashboard.

## System Architecture

1. **Document Ingestion:** Extracts text from research paper PDFs.
2. **Preprocessing:** Cleans extracted text.
3. **Chunking:** Splits documents into overlapping text chunks.
4. **Embedding Generation:** Converts chunks into 384-dimensional vectors using `all-MiniLM-L6-v2`.
5. **Vector Search:** FAISS retrieves relevant research content.
6. **Answer Generation:** Qwen 2.5 3B generates answers using retrieved context.
7. **Answer Evaluation:** Extracts factual claims and evaluates their evidence.
8. **Dashboard:** Displays answers, evaluation results, and retrieved sources.

## Technologies Used

- Python
- Sentence Transformers
- FAISS
- Ollama
- Qwen 2.5 3B
- Streamlit
- PyMuPDF
- NumPy

## Dataset and Processing

- Research papers: 24
- Generated text chunks: 695
- Chunk size: 500
- Chunk overlap: 100
- Embedding dimensions: 384

## Evaluation Method

The system evaluates each extracted claim using an LLM-based judge.

Claims are classified into:

- Supported
- Unsupported
- Uncertain

Evidence quotations are checked against retrieved source chunks. The system also records source filenames and chunk IDs.

**Verified-support coverage:**

`Supported claims / Total extracted claims × 100`

This is a preliminary evaluation metric. Exact quotation matching does not independently establish semantic correctness, and LLM judgments require manual review.

## Installation

Clone the repository:

```bash
git clone https://github.com/Mohamedaashik3003/RAG-Answer-Quality-Lab.git
cd RAG-Answer-Quality-Lab
```

Install dependencies:

```bash
pip install -r requirements.txt
```

Install Ollama and download the model:

```bash
ollama pull qwen2.5:3b
```

## Run the Project

Run the Streamlit dashboard:

```bash
python -m streamlit run app.py
```

Run the evaluation:

```bash
python evaluation/faithfulness_evaluator.py
```

## Evaluation Results

The evaluation pipeline tests five research questions covering:

- Retrieval-Augmented Generation
- Transformer architecture
- Sentence embeddings
- FAISS similarity search
- LoRA fine-tuning

Results are saved in:

`results/faithfulness_results.json`

## Limitations

- Evaluation depends on an LLM-based judge.
- Exact quotation matching does not guarantee semantic support.
- Some claims may remain uncertain due to limited retrieved context.
- Evaluation results require human verification.

## Author

Mohamed Aashik M.

B.E. Computer Science and Engineering – AI & ML

GitHub: https://github.com/Mohamedaashik3003