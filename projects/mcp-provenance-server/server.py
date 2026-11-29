"""Read-only MCP image metadata tool with an explicit filesystem boundary."""
from __future__ import annotations

import argparse
import hashlib
from pathlib import Path


def resolve_within_root(root: Path, relative_path: str) -> Path:
    """Resolve a user-supplied path without escaping the configured root."""
    root = root.resolve()
    candidate = (root / relative_path).resolve()
    if candidate != root and root not in candidate.parents:
        raise ValueError("path is outside the configured root")
    return candidate


def create_server(root: Path):
    try:
        from mcp.server.fastmcp import FastMCP
    except ImportError as exc:  # pragma: no cover - optional dependency
        raise SystemExit(
            'Install the optional dependency first: pip install "mcp>=1.0"'
        ) from exc

    root = root.resolve()
    server = FastMCP("iris-provenance")

    @server.tool()
    def inspect_image(relative_path: str) -> dict:
        """Read metadata only; never upload or modify a file."""
        candidate = resolve_within_root(root, relative_path)
        if not candidate.is_file():
            raise FileNotFoundError(relative_path)
        data = candidate.read_bytes()
        return {
            "name": candidate.name,
            "relative_path": candidate.relative_to(root).as_posix(),
            "bytes": len(data),
            "sha256": hashlib.sha256(data).hexdigest(),
            "consent_note": "metadata only; file contents were not sent to a model",
        }

    return server


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--root", type=Path, required=True)
    args = parser.parse_args()
    create_server(args.root).run()
