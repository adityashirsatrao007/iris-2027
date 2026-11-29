# Contributing

1. Create a focused branch and explain the research or engineering question.
2. Add or update a test for behavior changes.
3. Do not commit datasets, credentials, model weights, generated results, or
   user uploads. Record download URLs, revisions, and licenses instead.
4. Run `pytest -q` and `ruff check .` before opening a pull request.

For experiment changes, update the protocol and report limitations rather than
silently replacing the published numbers.
