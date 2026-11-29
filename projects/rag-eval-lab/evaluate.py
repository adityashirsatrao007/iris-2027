"""Small deterministic RAG evaluation baseline.

It is intentionally dependency-free so evaluation can run in CI before an LLM
or vector database is introduced.
"""
from __future__ import annotations

import argparse
import json
import re
from pathlib import Path

TOKEN = re.compile(r"[a-z0-9]+")


def words(text: str) -> set[str]:
    return set(TOKEN.findall(text.lower()))


def score(item: dict) -> dict[str, float]:
    question_terms = words(item["question"])
    answer_terms = words(item["answer"])
    contexts = item["contexts"]
    retrieved_terms = [words(context) for context in contexts]
    relevant = [bool(question_terms & terms) for terms in retrieved_terms]
    context_terms = set().union(*retrieved_terms)
    recall = len(answer_terms & context_terms) / max(1, len(answer_terms))
    precision = sum(relevant) / max(1, len(relevant))
    grounded = (
        len(answer_terms & set().union(*retrieved_terms)) / max(1, len(answer_terms))
    )
    return {
        "context_recall": round(recall, 4),
        "context_precision": round(precision, 4),
        "answer_groundedness": round(grounded, 4),
    }


def evaluate(path: Path) -> dict[str, float]:
    rows = [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line]
    if not rows:
        raise ValueError("dataset must contain at least one JSONL row")
    metrics = [score(row) for row in rows]
    return {
        key: round(sum(row[key] for row in metrics) / len(metrics), 4)
        for key in metrics[0]
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--dataset", type=Path, required=True)
    args = parser.parse_args()
    print(json.dumps(evaluate(args.dataset), indent=2))


if __name__ == "__main__":
    main()
