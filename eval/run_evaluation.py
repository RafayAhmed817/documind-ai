import argparse
import json
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT))
from app.config import get_settings
from app.rag import RAGService
from app.evaluation import evaluate_retrieval, random_baseline


def main():
    parser = argparse.ArgumentParser(description="Evaluate retrieval quality")
    parser.add_argument("--pdf", default=str(PROJECT_ROOT / "eval" / "Nurpur_Small_Book.pdf"),
                        help="PDF the dataset was written for")
    parser.add_argument("--k", type=int, default=4)
    parser.add_argument("--dataset", default=str(PROJECT_ROOT / "eval" / "dataset.json"))
    parser.add_argument("--mode", default="vector", choices=["vector", "filtered", "hybrid"])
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
    print(f"\nChunks in document: {len(all_pages)}   k={args.k}")
    print(f"{'metric':<14}{'RAG':>8}{'random':>9}")
    print(f"{'precision@k':<14}{report['precision_at_k']:>8.2f}{base['precision_at_k']:>9.2f}")
    print(f"{'recall@k':<14}{report['recall_at_k']:>8.2f}{base['recall_at_k']:>9.2f}")
    print(f"{'hit rate':<14}{report['hit_rate']:>8.2f}")
    print(f"{'MRR':<14}{report['mrr']:>8.2f}")

    print(f"Mode: {args.mode}   bibliography chunks found: {len(rag.reference_chunks(document_id))}")
    suffix = "" if args.mode == "vector" else f"_{args.mode}"
    out = PROJECT_ROOT / "eval" / f"report_{pdf_path.stem}_k{args.k}{suffix}.json"
    out.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print("\nReport saved:", out)


if __name__ == "__main__":
    main()
