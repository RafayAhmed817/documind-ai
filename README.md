# 📄 DocuChat AI: Chat with your PDFs (RAG)

Upload a PDF, ask questions in plain English, and get answers grounded **only** in that document, with page-number sources.
Built end to end with LangChain, local HuggingFace embeddings, ChromaDB, Google Gemini, FastAPI, Streamlit and Docker Compose, and evaluated with proper retrieval metrics against a random baseline.

![Python](https://img.shields.io/badge/Python-3.11-blue) ![LangChain](https://img.shields.io/badge/LangChain-RAG-green) ![FastAPI](https://img.shields.io/badge/FastAPI-API-teal) ![Streamlit](https://img.shields.io/badge/Streamlit-UI-red) ![Docker](https://img.shields.io/badge/Docker-Compose-blue)

<!-- Add a screenshot or GIF of the app here: ![demo](docs/demo.png) -->

## Features

- PDF upload with validation (type, size, password-protected, empty or scanned PDFs)
- Page-aware chunking, so every answer can cite its page
- Local embeddings (`all-MiniLM-L6-v2`): no API cost for indexing
- Persistent Chroma vector store, with SHA-256 de-duplication so the same PDF is never indexed twice
- Per-document filtering: questions only search the selected PDF
- Gemini answers only from retrieved context and says so when the answer isn't in the document
- Streamlit UI with a chat tab (answers with sources) and an evaluation tab, plus a REST API with Swagger docs
- Retrieval evaluation: precision@k, recall@k, hit rate, MRR, compared with a random baseline, from the command line or the UI

## Architecture

```mermaid
flowchart LR
    U[User] --> UI[Streamlit UI]
    UI -->|POST /documents| API[FastAPI]
    UI -->|POST /ask| API
    UI -->|POST /evaluate| API

    subgraph Ingestion
        API --> EX[PyMuPDF<br/>page-wise text]
        EX --> CH[Recursive splitter<br/>900 chars, 150 overlap]
        CH --> EM[MiniLM embeddings]
        EM --> DB[(ChromaDB)]
    end

    subgraph Question answering
        API --> R[Similarity search<br/>top-k, filtered by doc_id]
        DB --> R
        R --> P[Prompt with<br/>page-tagged context]
        P --> LLM[Google Gemini]
        LLM --> A[Answer + page sources]
    end
    A --> UI
```

## Evaluation

A RAG system is only as good as its retrieval, so retrieval is measured separately from generation.
Each test document has a hand-written question set, where every question is labelled with the page(s) that contain the answer. A retrieved chunk counts as relevant when it comes from one of those pages.

| Document | Chunks | Questions | k | Precision@k | Recall@k | Hit rate | MRR |
|---|---|---|---|---|---|---|---|
| *Attention Is All You Need* (15 pages) | 57 | 12 | 4 | **0.58** (random 0.09) | **1.00** (random 0.29) | **1.00** | **0.81** |
| *Nurpur* sample book (6 short pages) | 6 | 10 | 1 | **1.00** (random 0.16) | **1.00** (random 0.16) | **1.00** | **1.00** |

**How to read this**
- **Hit rate = 1.00:** for every question, at least one retrieved chunk came from the right page.
- **MRR = 0.81** on the paper: the right chunk was ranked first for 9 of 12 questions and fourth for the other 3.
- **Why the random baseline matters:** in a short document a few random chunks already land on the right page fairly often, so recall alone can flatter a bad retriever. Beating the baseline is what shows retrieval actually works. The small book is tested at k = 1 for that reason.
- **Limits:** the question sets are small and were written while reading the documents, so their wording is close to the text. They measure retrieval only, not answer quality.

### Run it

From the command line (no API key needed, no LLM calls):

```bash
python eval/run_evaluation.py --pdf eval/Nurpur_Small_Book.pdf --k 1
python eval/run_evaluation.py --pdf eval/attention.pdf --dataset eval/dataset_attention.json --k 4
```

Each run prints a per-question table and saves the full report to `eval/report_<pdf name>_k<k>.json`.

The paper is not included in this repository. Download it from [arXiv:1706.03762](https://arxiv.org/abs/1706.03762) and save it as `eval/attention.pdf`.

From the UI: upload one of the two PDFs, open the **Evaluation** tab, choose k and click **Run evaluation**. Documents are matched to their question set by content hash (`eval/datasets.json`), so a different version of the paper will not be listed.

## Quick start (Docker)

Requirements: Docker Desktop, and a free Google AI Studio API key.

```bash
git clone https://github.com/<your-username>/docuchat-ai.git
cd docuchat-ai
cp .env.example .env        # then put your GOOGLE_API_KEY in .env
docker compose up --build -d
```

- UI: http://localhost:8501
- API docs: http://localhost:8000/docs
- Health check: http://localhost:8000/health

The first upload is slower while the embedding model downloads. Logs: `docker compose logs -f api`. Stop: `docker compose down` (add `-v` to also delete indexed documents and the model cache).

## Run locally (without Docker)

```bash
python -m venv .venv
# Windows: .venv\Scripts\activate    macOS/Linux: source .venv/bin/activate
pip install -r requirements.txt
cp .env.example .env               # add your GOOGLE_API_KEY

uvicorn app.main:app --reload                  # terminal 1
streamlit run frontend/streamlit_app.py        # terminal 2
```

## API

| Method | Endpoint | Body | Returns |
|---|---|---|---|
| `POST` | `/documents` | multipart `file` (PDF, max 15 MB) | `document_id`, `chunks`, `status` |
| `POST` | `/ask` | `{"document_id": "...", "question": "...", "k": 4}` | `answer`, `sources` (page, file, excerpt) |
| `GET` | `/evaluation/documents` | | uploaded documents that have a question set |
| `POST` | `/evaluate/{document_id}?k=4` | | metrics, random baseline and per-question results |
| `GET` | `/health` | | `{"status": "ok"}` |

## Tests

```bash
pytest -q
```

Unit tests cover the evaluation metrics and run in milliseconds, without the model or the API.

## Project structure

```
docuchat-ai/
├── app/
│   ├── config.py          # settings loaded from .env
│   ├── rag.py             # PDF extraction, chunking, Chroma, retrieval, Gemini chain
│   ├── main.py            # FastAPI endpoints
│   └── evaluation.py      # precision@k, recall@k, MRR, random baseline
├── frontend/
│   └── streamlit_app.py   # chat and evaluation tabs
├── eval/
│   ├── Nurpur_Small_Book.pdf    # small fictional sample document
│   ├── dataset.json             # questions + expected pages for the sample book
│   ├── dataset_attention.json   # questions + expected pages for the Transformer paper
│   ├── datasets.json            # maps each document hash to its question set
│   └── run_evaluation.py        # command-line evaluation
├── tests/
│   └── test_evaluation.py
├── Dockerfile
├── compose.yaml
├── requirements.txt
└── .env.example
```

## Limitations and next steps

- Text-based PDFs only (scanned PDFs need OCR).
- No authentication. This is a local/portfolio project, not meant to be exposed publicly as is.
- Retrieval is evaluated on two documents with small, hand-written question sets; paraphrased questions and more documents would be a harder test.
- Ideas: answer-quality evaluation (LLM-as-judge), hybrid search (BM25 + vectors), re-ranking, streaming responses.

## Tech stack

Python · LangChain · ChromaDB · sentence-transformers · Google Gemini · FastAPI · Streamlit · Docker

## License

MIT
