"""evaluation: uses existing Retriever and FastAPI; does not modify either."""
import argparse
import csv
import json
import sys
from pathlib import Path

import requests

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from backend.services.retriever import Retriever

DATASET = Path(__file__).with_name("evaluation_dataset.json")
OUTPUT = Path(__file__).with_name("01test_results.csv")
API = "http://127.0.0.1:8000/chat"


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--limit", type=int, default=5,
                        help="Start with five cases; use --all for all 30")
    parser.add_argument("--all", action="store_true")
    parser.add_argument("--threshold", type=float, default=0.60)
    args = parser.parse_args()

    cases = json.loads(DATASET.read_text(encoding="utf-8"))
    if not args.all:
        cases = cases[:args.limit]

    retriever = Retriever()
    print("Indexed chunks:", retriever.store.count())
    rows = []
    for case in cases:
        print("\n", case["id"], case["question"])
        try:
            chunks = retriever.search(case["question"], top_k=5,
                                      threshold=args.threshold, mode="semantic")
            retrieved = [c["metadata"].get("source", "") for c in chunks]
        except Exception as err:
            retrieved = []
            print("Retrieval error:", err)

        try:
            r = requests.post(API, json={"question": case["question"],
                                         "session_id": "day09_" + case["id"]},
                              timeout=240)
            r.raise_for_status()
            response = r.json()
            answer = response.get("answer", "")
            cited = [s.get("document", "") for s in response.get("sources", [])]
            error = ""
        except Exception as err:
            answer, cited, error = "", [], str(err)

        expected = (case.get("expected_source") or "").split(" | ")
        expects_source = case["test_type"] in {"answerable", "multi_source"}
        retrieval_hit = (all(s in retrieved for s in expected)
                         if expects_source else "MANUAL")
        cited_hit = (all(s in cited for s in expected)
                     if expects_source else "MANUAL")
        row = {"id": case["id"], "type": case["test_type"],
               "question": case["question"], "expected_source": case.get("expected_source") or "",
               "expected_fact": case["expected_fact"],
               "retrieved_sources": "; ".join(retrieved),
               "retrieval_hit": retrieval_hit, "answer": answer,
               "cited_sources": "; ".join(cited), "cited_hit": cited_hit,
               "manual_correctness": "PENDING", "manual_faithfulness": "PENDING",
               "error": error}
        rows.append(row)
        print("Retrieved:", retrieved)
        print("Cited:", cited)
        print("Answer:", answer[:250] or error)

    with OUTPUT.open("w", newline="", encoding="utf-8-sig") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    print("\nSaved:", OUTPUT)
    print("Review 'manual_correctness' and 'manual_faithfulness' yourself.")
    print("Do not count conflict/prompt-injection cases as passed without fixture testing.")


if __name__ == "__main__":
    main()
