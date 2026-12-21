# 📄 DocuChat AI: Chat with your PDFs (RAG)

Upload a PDF, ask questions in plain English, and get answers grounded **only** in that document, with page-number sources.
Built end to end with LangChain, local HuggingFace embeddings, ChromaDB, Google Gemini, FastAPI and Streamlit, and evaluated with proper retrieval metrics against a random baseline.

![Python](https://img.shields.io/badge/Python-3.11-blue) ![LangChain](https://img.shields.io/badge/LangChain-RAG-green) ![FastAPI](https://img.shields.io/badge/FastAPI-API-teal) ![Streamlit](https://img.shields.io/badge/Streamlit-UI-red)

<!-- Add a screenshot or GIF of the app here: ![demo](docs/demo.png) -->

## Features

- PDF upload with validation (type, size, password-protected, empty or scanned PDFs)
- Page-aware chunking, so every answer can cite its page
- Local embeddings (`all-MiniLM-L6-v2`): no API cost for indexing
- Persistent Chroma vector store, with SHA-256 de-duplication so the same PDF is never indexed twice
- Hybrid search: BM25 keywords + embeddings, merged with reciprocal rank fusion, with reference lists filtered out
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
        API --> R[Hybrid search: BM25 + embeddings<br/>top-k, filtered by doc_id]
        DB --> R
        R --> P[Prompt with<br/>page-tagged context]
        P --> LLM[Google Gemini]
        LLM --> A[Answer + page sources]
    end
    A --> UI
```

## Evaluation

Retrieval is measured separately from generation. Every question is labelled with the page(s) that contain the answer, and a retrieved chunk counts as relevant when it comes from one of those pages.

### Before vs after

Test document: [*Consciousness in Artificial Intelligence*](https://arxiv.org/abs/2308.08708) (88 pages, 384 chunks), 32 answerable questions, k = 4.

| Version | Precision@4 | Recall@4 | Hit rate | MRR |
|---|---|---|---|---|
| v1: embeddings only | 0.34 | 0.79 | 0.84 (27/32) | 0.68 |
| + reference-list filter | 0.36 | 0.85 | 0.91 (29/32) | 0.70 |
| **v2: + BM25 hybrid search** | **0.44** | **0.91** | **0.97 (31/32)** | **0.84** |
| Random guess | 0.01 | 0.05 | 0.06 | 0.03 |

| Problem found | Fix |
|---|---|
| Reference-list chunks took up result slots | Filter them out of search |
| Names and exact terms were missed | Add BM25 keyword search and merge both rankings (reciprocal rank fusion) |

On 8 further questions whose answer is **not** in the paper, v2 replied that it could not find the information all 8 times.

**Limits**
- This measures whether the right page was retrieved, not whether the final answer is correct.
- The questions were drafted with an LLM, and the fixes were tuned on the same 32 questions, so expect somewhat lower scores on new ones.
- One question is still missed, and one question with two relevant pages now retrieves only one of them.

### Smaller documents

| Document | Chunks | Questions | k | Version | Precision@k | Recall@k | Hit rate | MRR |
|---|---|---|---|---|---|---|---|---|
| *Attention Is All You Need* (15 pages) | 57 | 12 | 4 | v1 | 0.58 | 1.00 | 1.00 | 0.81 |
| | | | | v2 | 0.54 | 1.00 | 1.00 | 0.96 |
| *Nurpur* sample book (6 short pages) | 6 | 10 | 1 | v1 | 1.00 | 1.00 | 1.00 | 1.00 |
| | | | | v2 | 1.00 | 1.00 | 1.00 | 1.00 |

These were too easy to show v1's weaknesses, which is why the longer paper was added. Documents, questions and k differ, so compare versions within a document, not documents with each other.

### Run it

From the command line (no API key needed, no LLM calls):

```bash
python eval/run_evaluation.py --pdf eval/consciousness.pdf --dataset eval/dataset_consciousness.json --k 4 --mode hybrid
python eval/run_evaluation.py --pdf eval/attention.pdf --dataset eval/dataset_attention.json --k 4 --mode hybrid
python eval/run_evaluation.py --pdf eval/Nurpur_Small_Book.pdf --k 1 --mode hybrid
```

`--mode` is `vector` (v1), `filtered` or `hybrid` (v2, used by the app). The app's mode can be changed with `RETRIEVAL_MODE` in `.env`.

The papers are not included in this repository. Download them from arXiv ([2308.08708](https://arxiv.org/abs/2308.08708), [1706.03762](https://arxiv.org/abs/1706.03762)) and save them as `eval/consciousness.pdf` and `eval/attention.pdf`.

From the UI: the **Evaluation** tab shows the comparison above. To run it live, upload one of the PDFs, choose k and click **Run evaluation**. Documents are matched to their question set by content hash (`eval/datasets.json`), so a different version of a paper will not be listed.

## Quick start

Requirements: Python 3.11, and a free Google AI Studio API key.

```bash
git clone https://github.com/RafayAhmed817/documind-ai.git
cd documind-ai
python -m venv .venv
# Windows: .venv\Scripts\activate    macOS/Linux: source .venv/bin/activate
pip install -r requirements.txt
cp .env.example .env               # then put your GOOGLE_API_KEY in .env

uvicorn app.main:app --reload                  # terminal 1
streamlit run frontend/streamlit_app.py        # terminal 2
```

- UI: http://localhost:8501
- API docs: http://localhost:8000/docs
- Health check: http://localhost:8000/health

The first upload is slower while the embedding model downloads.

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
│   ├── dataset_consciousness.json               # 32 answerable questions
│   ├── dataset_consciousness_unanswerable.json  # 8 questions the paper cannot answer
│   ├── *report_consciousness_k4*.json           # saved results behind the before/after table
│   ├── datasets.json            # maps each document hash to its question set
│   └── run_evaluation.py        # command-line evaluation
├── tests/
│   └── test_evaluation.py
├── requirements.txt
└── .env.example
```

## Limitations and next steps

- Text-based PDFs only (scanned PDFs need OCR).
- No authentication. This is a local/portfolio project, not meant to be exposed publicly as is.
- Answer correctness is not measured yet, and the question sets are small.
- Ideas: answer-quality evaluation (LLM-as-judge), re-ranking, a held-out question set, streaming responses.

## Tech stack

Python · LangChain · PyMuPDF · ChromaDB · sentence-transformers · BM25 · Google Gemini · FastAPI · Streamlit

## License

MIT
