"""Evaluate retrieval from the command line and save a JSON report."""
import argparse
import json
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
EVAL_DIR = PROJECT_ROOT / "eval"
sys.path.insert(0, str(PROJECT_ROOT))

from app.config import get_settings  # noqa: E402
from app.evaluation import evaluate_retrieval, random_baseline  # noqa: E402
from app.rag import RAGService  # noqa: E402


def main():
    parser = argparse.ArgumentParser(description="Evaluate retrieval quality")
    parser.add_argument("--pdf", default=str(EVAL_DIR / "Nurpur_Small_Book.pdf"),
                        help="PDF the dataset was written for")
    parser.add_argument("--dataset", default=str(EVAL_DIR / "dataset.json"))
    parser.add_argument("--k", type=int, default=4, help="chunks retrieved per question")
    parser.add_argument("--mode", default="hybrid", choices=["vector", "filtered", "hybrid"])
    args = parser.parse_args()

    dataset = json.loads(Path(args.dataset).read_text(encoding="utf-8"))
    rag = RAGService(get_settings().model_copy(update={"retrieval_mode": args.mode}))
    pdf_path = Path(args.pdf)
    document_id = rag.ingest(pdf_path.read_bytes(), pdf_path.name)["document_id"]

    report = evaluate_retrieval(rag, document_id, dataset, k=args.k)

    stored = rag.store.get(where={"doc_id": document_id})
    all_pages = [meta["page"] for meta in stored["metadatas"]]
    report["random_baseline"] = random_baseline(all_pages, dataset, k=args.k)
    report["total_chunks"] = len(all_pages)

    for r in report["results"]:
        flag = "OK  " if r["hit"] else "MISS"
        print(f"{flag} P={r['precision']:.2f} R={r['recall']:.2f}  "
              f"expected={r['expected_pages']} got={r['retrieved_pages']}  {r['question']}")

    base = report["random_baseline"]
    print(f"\nMode: {args.mode}   chunks: {len(all_pages)}   k={args.k}")
    print(f"{'metric':<14}{'RAG':>8}{'random':>9}")
    for label, key in [("precision@k", "precision_at_k"), ("recall@k", "recall_at_k"),
                       ("hit rate", "hit_rate"), ("MRR", "mrr")]:
        print(f"{label:<14}{report[key]:>8.2f}{base[key]:>9.2f}")

    out = EVAL_DIR / f"report_{pdf_path.stem}_k{args.k}_{args.mode}.json"
    out.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print("\nReport saved:", out)


if __name__ == "__main__":
    main()
