import importlib.util
from pathlib import Path

MODULE = Path(__file__).parents[1] / "projects" / "rag-eval-lab" / "evaluate.py"
spec = importlib.util.spec_from_file_location("rag_eval", MODULE)
rag_eval = importlib.util.module_from_spec(spec)
spec.loader.exec_module(rag_eval)


def test_rag_baseline_scores_grounded_answer():
    result = rag_eval.score(
        {
            "question": "What does IRIS measure?",
            "answer": "restoration provenance errors",
            "contexts": ["IRIS measures restoration-induced provenance errors."],
        }
    )
    assert result["context_recall"] == 1.0
    assert result["answer_groundedness"] == 1.0


def test_rag_dataset_evaluates():
    path = MODULE.parent / "examples" / "qa.jsonl"
    result = rag_eval.evaluate(path)
    assert set(result) == {
        "context_recall",
        "context_precision",
        "answer_groundedness",
    }
