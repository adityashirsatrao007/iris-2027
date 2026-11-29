# RAG Eval Lab

An offline, vendor-neutral baseline for evaluating retrieval before adding an
LLM. It uses a transparent token retriever and reports context recall,
context precision, and answer groundedness. This makes regressions testable on
CPU and keeps the dataset contract visible.

```powershell
python projects/rag-eval-lab/evaluate.py `
  --dataset projects/rag-eval-lab/examples/qa.jsonl
```

The JSONL contract is one object per line:
`{"question": "...", "answer": "...", "contexts": ["..."]}`.
The baseline is intentionally not a claim about production answer quality:
replace retrieval and answer generation, then keep this evaluation boundary.
