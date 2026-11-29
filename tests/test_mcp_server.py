import importlib.util
from pathlib import Path

import pytest

MODULE = Path(__file__).parents[1] / "projects" / "mcp-provenance-server" / "server.py"
spec = importlib.util.spec_from_file_location("mcp_server", MODULE)
mcp_server = importlib.util.module_from_spec(spec)
spec.loader.exec_module(mcp_server)


def test_resolves_path_inside_root(tmp_path):
    target = tmp_path / "image.jpg"
    target.write_bytes(b"example")
    assert mcp_server.resolve_within_root(tmp_path, "image.jpg") == target.resolve()


def test_rejects_parent_directory_escape(tmp_path):
    with pytest.raises(ValueError, match="outside the configured root"):
        mcp_server.resolve_within_root(tmp_path, "../outside.jpg")
