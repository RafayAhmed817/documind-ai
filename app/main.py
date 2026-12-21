import json
from functools import lru_cache
from pathlib import Path

from fastapi import FastAPI, File, HTTPException, Query, UploadFile
from pydantic import BaseModel, Field

from app.config import get_settings
from app.evaluation import evaluate_retrieval, random_baseline
from app.rag import RAGService

EVAL_DIR = Path(__file__).resolve().parents[1] / "eval"

app = FastAPI(title="DocuChat AI", version="1.0.0")


@lru_cache
def get_rag() -> RAGService:
    return RAGService()


class QuestionRequest(BaseModel):
    question: str = Field(min_length=1, max_length=2000)
    document_id: str = Field(min_length=64, max_length=64)
    k: int = Field(default=4, ge=1, le=10)


@app.get("/health")
def health():
    return {"status": "ok"}


@app.post("/documents")
async def upload_document(file: UploadFile = File(...)):
    if not file.filename or not file.filename.lower().endswith(".pdf"):
        raise HTTPException(status_code=400, detail="Only PDF files are supported")

    limit = get_settings().max_upload_mb * 1024 * 1024
    data = await file.read(limit + 1)
    if len(data) > limit:
        raise HTTPException(status_code=413, detail="PDF exceeds upload limit")

    try:
        return get_rag().ingest(data, file.filename)
    except ValueError as exc:
        raise HTTPException(status_code=422, detail=str(exc)) from exc


@app.post("/ask")
def ask(request: QuestionRequest):
    try:
        return get_rag().ask(request.question, request.document_id, request.k)
    except RuntimeError as exc:
        raise HTTPException(status_code=503, detail=str(exc)) from exc


def load_eval_json(filename: str):
    return json.loads((EVAL_DIR / filename).read_text(encoding="utf-8"))


@app.get("/evaluation/documents")
def evaluation_documents():
    rag = get_rag()
    return [
        {"document_id": doc_id, "name": entry["name"]}
        for doc_id, entry in load_eval_json("datasets.json").items()
        if rag.store.get(where={"doc_id": doc_id}, limit=1)["ids"]
    ]


@app.post("/evaluate/{document_id}")
def evaluate(document_id: str, k: int = Query(default=4, ge=1, le=10)):
    entry = load_eval_json("datasets.json").get(document_id)
    if entry is None:
        raise HTTPException(status_code=404, detail="No evaluation dataset for this document")

    rag = get_rag()
    stored = rag.store.get(where={"doc_id": document_id})
    pages = [meta["page"] for meta in stored["metadatas"]]
    if not pages:
        raise HTTPException(status_code=404, detail="Upload this document first")

    dataset = load_eval_json(entry["file"])
    k = min(k, len(pages))
    report = evaluate_retrieval(rag, document_id, dataset, k=k)
    report["random_baseline"] = random_baseline(pages, dataset, k=k)
    report["total_chunks"] = len(pages)
    return report
