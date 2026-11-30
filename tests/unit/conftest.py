"""Shared fixtures for pparse unit tests.

Fixtures are generated in-test with the standard library so the suite needs
neither torch nor the (git-ignored) model files under tests/data/models.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path
from typing import Any, Callable

import pytest

from pparse_fixtures import YOLO_DIR, pytorch_zip_bytes, safetensors_bytes


def _breakpoint_fails(*args: Any, **kwargs: Any) -> None:
    raise AssertionError("parser reached a breakpoint() (unexpected path)")


@pytest.fixture(autouse=True)
def no_breakpoints(monkeypatch: pytest.MonkeyPatch) -> None:
    """Parsers call breakpoint() on unexpected input; make that a test failure."""
    monkeypatch.setattr(sys, "breakpointhook", _breakpoint_fails)


# ----- fixtures -----


@pytest.fixture
def json_path(tmp_path: Path) -> Path:
    path = tmp_path / "doc.json"
    path.write_text(json.dumps({"a": 1, "b": [True, None, 2.5], "c": {"d": "e"}}))
    return path


@pytest.fixture
def pt_path(tmp_path: Path) -> Path:
    path = tmp_path / "model.pt"
    path.write_bytes(pytorch_zip_bytes())
    return path


@pytest.fixture
def safetensors_index_dir(tmp_path: Path) -> Path:
    """A sharded safetensors model: index + two shard files."""
    (tmp_path / "model-00001.safetensors").write_bytes(safetensors_bytes({"a": (2,), "b": (3,)}))
    (tmp_path / "model-00002.safetensors").write_bytes(safetensors_bytes({"c": (2, 2)}))
    index = {
        "metadata": {"total_size": 36},
        "weight_map": {
            "a": "model-00001.safetensors",
            "b": "model-00001.safetensors",
            "c": "model-00002.safetensors",
        },
    }
    (tmp_path / "model.safetensors.index.json").write_text(json.dumps(index))
    return tmp_path


@pytest.fixture
def yolo() -> Callable[[str], Path]:
    """Return a yolo model path, skipping the test when the (git-ignored) file is absent."""

    def get(name: str) -> Path:
        path = YOLO_DIR / name
        if not path.exists():
            pytest.skip(f"{path} not available")
        return path

    return get
