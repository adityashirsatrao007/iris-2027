# MCP Provenance Server

A minimal, read-only MCP tool that returns safe image metadata and a SHA-256
fingerprint. It does **not** upload images, call a model, or execute arbitrary
paths. The `--root` boundary and explicit consent-oriented description are part
of the design.

Install the optional dependency and run:

```powershell
pip install "mcp>=1.0"
python server.py --root .\data
```

This is an interoperability MVP, not a detector. A future model tool must add
authentication, audit logs, rate limits, and human approval before analyzing
private content.
