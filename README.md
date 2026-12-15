# RAG Answer Quality Lab

A Retrieval-Augmented Generation (RAG) system that answers questions from research papers and evaluates the quality of generated answers using evidence-based claim verification.

The project combines document processing, semantic search, FAISS vector retrieval, local Large Language Model (LLM) generation, and automated answer evaluation.

## Project Overview

RAG Answer Quality Lab is designed to investigate how reliably a RAG system retrieves relevant information and generates answers grounded in source documents.

The system uses 24 AI, Machine Learning, and LLM research papers as its knowledge base. Users can ask questions through a Streamlit dashboard, retrieve relevant document chunks, generate answers using a locally hosted LLM, and evaluate individual claims against retrieved evidence.

## Key Features

- **PDF ingestion:** Extracts text from research papers using PyMuPDF.
- **Text preprocessing:** Cleans extracted content and prepares it for retrieval.
- **Text chunking:** Splits documents into overlapping chunks.
- **Semantic embeddings:** Generates 384-dimensional sentence embeddings.
- **Vector search:** Uses FAISS for similarity-based retrieval.
- **RAG generation:** Generates context-grounded answers using Qwen 2.5 3B through Ollama.
- **Faithfulness evaluation:** Extracts factual claims and evaluates their support using an LLM judge.
- **Evidence verification:** Checks whether generated evidence quotations appear in retrieved text.
- **Live dashboard:** Allows users to ask questions and inspect evaluation results.
- **Docker support:** Provides containerized application deployment using Docker Compose.

## System Architecture

```text
              Research PDF Documents
                       |
                       v
                Document Loader
                       |
                       v
                Text Extraction
                       |
                       v
                Text Cleaning
                       |
                       v
                 Text Chunking
                       |
                       v
              Sentence Embeddings
                       |
                       v
                  FAISS Index
                       |
                       |
User Question --------+
       |
       v
 Query Embedding
       |
       v
 FAISS Similarity Search
       |
       v
 Retrieved Context
       |
       v
    Ollama LLM
   Qwen 2.5 3B
       |
       v
 Generated Answer
       |
       v
  Claim Extraction
       |
       v
 Evidence Verification
       |
       v
 Faithfulness Evaluation
       |
       v
  Streamlit Dashboard
```

## Dataset and Processing

The knowledge base contains 24 research papers covering topics such as:

- Retrieval-Augmented Generation
- Transformer architecture
- Attention mechanisms
- Sentence embeddings
- Vector databases and FAISS
- Large Language Models
- LoRA and model fine-tuning
- RAG evaluation

### Processing Statistics

| Metric | Value |
|---|---:|
| Research papers | 24 |
| Original extracted words | 338,342 |
| Cleaned words | 275,524 |
| Total text chunks | 695 |
| Chunk size | 500 |
| Chunk overlap | 100 |
| Embedding dimensions | 384 |

## Technology Stack

| Component | Technology |
|---|---|
| Programming language | Python 3.11 |
| PDF processing | PyMuPDF |
| Data processing | NumPy, Pandas |
| Embedding model | all-MiniLM-L6-v2 |
| Vector database | FAISS |
| LLM | Qwen 2.5 3B |
| LLM runtime | Ollama |
| API communication | Requests |
| Frontend | Streamlit |
| Containerization | Docker |
| Container orchestration | Docker Compose |

## Answer Evaluation Methodology

The project implements claim-level evaluation to examine whether generated answers are supported by retrieved document evidence.

### Evaluation Pipeline

1. Generate an answer using retrieved document chunks.
2. Extract individual factual claims from the answer.
3. Evaluate each claim against the retrieved context using an LLM judge.
4. Classify each claim into one of three categories.
5. Verify whether the evidence quotation exists in the retrieved source text.
6. Calculate verified-support coverage.

### Claim Categories

| Category | Meaning |
|---|---|
| Supported | The context provides sufficient support and the evidence quotation is verified. |
| Unsupported | The context contradicts the claim or the judge determines that it is not supported. |
| Uncertain | The evidence is insufficient, ambiguous, or cannot be verified. |

### Support Coverage

The project calculates:

```text
Support Coverage =
Supported Claims / Total Extracted Claims
```

Uncertain claims count as not verified.

The score is a preliminary LLM-based support measure, not a ground-truth faithfulness score. Exact quotation matching confirms that text occurs in a retrieved chunk but does not independently establish semantic correctness. Human review is necessary for reliable evaluation.

## Project Structure

```text
RAG-Answer-Quality-Lab/
│
├── app.py
├── Dockerfile
├── docker-compose.yml
├── .dockerignore
├── .gitignore
├── README.md
├── requirements.txt
├── download_documents.ipynb
│
├── data/
│   ├── documents/
│   ├── processed/
│   ├── embeddings/
│   └── vector_store/
│
├── evaluation/
│   ├── faithfulness_evaluator.py
│   ├── retrieval_evaluator.py
│   └── test_questions.json
│
├── generation/
│   └── rag_pipeline.py
│
├── ingestion/
│   ├── document_loader.py
│   ├── clean_documents.py
│   ├── document_quality_check.py
│   ├── inspect_repeated_lines.py
│   └── text_chunker.py
│
├── retrieval/
│   ├── embedding_generator.py
│   ├── faiss_index.py
│   └── search_test.py
│
└── results/
    └── faithfulness_results.json
```

## Installation and Setup

### Prerequisites

- Python 3.11
- Ollama
- Docker Desktop (for Docker deployment)
- Git

### 1. Clone the Repository

```bash
git clone https://github.com/Mohamedaashik3003/RAG-Answer-Quality-Lab.git

cd RAG-Answer-Quality-Lab
```

### 2. Create a Virtual Environment

```bash
python -m venv venv
```

Activate it on Windows:

```powershell
venv\Scripts\activate
```

### 3. Install Dependencies

```bash
pip install -r requirements.txt
```

### 4. Install the LLM

Install Ollama from:

https://ollama.com/

Download the required model:

```bash
ollama pull qwen2.5:3b
```

Ensure Ollama is running and its API is accessible at:

```text
http://localhost:11434
```

### 5. Run the Application

```bash
streamlit run app.py
```

Open the dashboard:

```text
http://localhost:8501
```

## Docker Deployment

The project includes Docker support for running the Streamlit application in a container while using Ollama on the Windows host.

### Prerequisites

- Docker Desktop running with the Linux container engine
- Ollama installed on the host
- Qwen 2.5 3B model downloaded

### 1. Configure Ollama for Docker

The container connects to Ollama through `host.docker.internal`.

On Windows, configure Ollama to listen on the host network. If Ollama is already running, close its existing process first.

In PowerShell:

```powershell
$env:OLLAMA_HOST="0.0.0.0:11434"
ollama serve
```

Keep this terminal running.

### 2. Build and Start the Application

From the project root:

```bash
docker compose up --build
```

Docker builds the application image, installs the dependencies, and starts the Streamlit container.

### 3. Access the Dashboard

Open:

```text
http://localhost:8501
```

### 4. Stop the Container

```bash
docker compose down
```

The Ollama model runs separately on the host machine. It is not downloaded or bundled inside the application container.

## Evaluation

The repository includes:

- `evaluation/faithfulness_evaluator.py` for claim-level answer evaluation.
- `evaluation/retrieval_evaluator.py` for retrieval evaluation.
- `evaluation/test_questions.json` for evaluation questions.
- `results/faithfulness_results.json` for saved evaluation results.

Run the faithfulness evaluator:

```bash
python evaluation/faithfulness_evaluator.py
```

The evaluator saves its results to:

```text
results/faithfulness_results.json
```

## Limitations

- Evaluation depends on LLM-generated judgments.
- Exact quotation matching does not guarantee semantic support.
- Uncertain claims require manual inspection.
- Retrieval quality depends on document preprocessing, chunking, and embedding quality.
- The application requires Ollama and the configured model to be available.
- Docker containerization does not include the Ollama model itself.

## Future Improvements

- Introduce more robust semantic evidence verification.
- Add additional retrieval evaluation metrics.
- Compare different embedding models and retrieval strategies.
- Experiment with reranking methods.
- Improve claim extraction and evaluation reliability.
- Add more research documents and evaluation datasets.
- Explore alternative LLM judges.

## Author

**Mohamed Aashik M.**

B.E. Computer Science and Engineering – Artificial Intelligence and Machine Learning

Annamalai University

- GitHub: https://github.com/Mohamedaashik3003
- Project Repository: https://github.com/Mohamedaashik3003/RAG-Answer-Quality-Lab

---

This project was developed as a practical exploration of Retrieval-Augmented Generation, semantic retrieval, evidence-grounded generation, and automated answer quality evaluation.