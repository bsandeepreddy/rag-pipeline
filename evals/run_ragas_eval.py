#!/usr/bin/env python3
"""Run the RAG pipeline against evals/eval_dataset.jsonl and score it with
Ragas. Requires the API to be running and already ingested with
sample_docs/ (see README quickstart), and OPENAI_API_KEY set in the
environment -- Ragas' faithfulness/answer_relevancy/context_precision
metrics use an LLM-as-judge and an embedding model under the hood,
independent of whichever LLM_BACKEND the gateway itself is configured with.

Usage:
    python evals/run_ragas_eval.py
    python evals/run_ragas_eval.py --api http://localhost:8000 --out results.json
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import httpx
from datasets import Dataset
from ragas import evaluate
from ragas.metrics import answer_relevancy, context_precision, context_recall, faithfulness


def load_dataset(path: Path) -> list[dict]:
    rows = []
    with open(path) as f:
        for line in f:
            line = line.strip()
            if line:
                rows.append(json.loads(line))
    return rows


def run_queries(rows: list[dict], api_base: str) -> dict:
    questions, answers, contexts, ground_truths = [], [], [], []

    for row in rows:
        resp = httpx.post(f"{api_base}/query", json={"question": row["question"]}, timeout=120.0)
        resp.raise_for_status()
        result = resp.json()

        questions.append(row["question"])
        answers.append(result["answer"])
        contexts.append([c["text"] for c in result["citations"]] or ["(no citations returned)"])
        ground_truths.append(row["ground_truth"])

    return {
        "question": questions,
        "answer": answers,
        "contexts": contexts,
        "ground_truth": ground_truths,
    }


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--dataset", default=str(Path(__file__).parent / "eval_dataset.jsonl"))
    parser.add_argument("--api", default="http://localhost:8000")
    parser.add_argument("--out", default=None, help="Optional path to write per-row + aggregate results as JSON")
    args = parser.parse_args()

    rows = load_dataset(Path(args.dataset))
    print(f"running {len(rows)} questions against {args.api} ...")
    data = run_queries(rows, args.api)
    dataset = Dataset.from_dict(data)

    print("scoring with ragas (faithfulness, answer_relevancy, context_precision, context_recall) ...")
    result = evaluate(
        dataset,
        metrics=[faithfulness, answer_relevancy, context_precision, context_recall],
    )

    df = result.to_pandas()
    print("\nPer-question scores:")
    print(df[["question", "faithfulness", "answer_relevancy", "context_precision", "context_recall"]].to_string(index=False))

    aggregate = {
        "faithfulness": float(df["faithfulness"].mean()),
        "answer_relevancy": float(df["answer_relevancy"].mean()),
        "context_precision": float(df["context_precision"].mean()),
        "context_recall": float(df["context_recall"].mean()),
    }
    print("\nAggregate scores:")
    for metric, score in aggregate.items():
        print(f"  {metric:20s} {score:.3f}")

    if args.out:
        with open(args.out, "w") as f:
            json.dump({"per_question": df.to_dict(orient="records"), "aggregate": aggregate}, f, indent=2)
        print(f"\nwrote {args.out}")

    return 0


if __name__ == "__main__":
    sys.exit(main())
