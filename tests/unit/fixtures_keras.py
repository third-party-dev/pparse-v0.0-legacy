"""Keras test data: the files of ``tests/data/keras`` and ``oracle.json`` (what h5py reads from them).

Written by ``tests/labs/keras/gen.py`` (Keras 3.16.0); nothing here needs Keras or h5py.
"""

from __future__ import annotations

import json
from functools import lru_cache
from pathlib import Path
from typing import Any, Dict

DATA = Path(__file__).parent.parent / "data" / "keras"
NATIVE = ["seq.keras", "func.keras", "bf16.keras", "int8.keras"]
LEGACY = ["seq-legacy.h5", "func-legacy.h5"]
WEIGHTS = ["seq.weights.h5", "func.weights.h5", "shard_00000.weights.h5"]
ALL = NATIVE + LEGACY + WEIGHTS + ["shard.weights.json"]


@lru_cache(maxsize=None)
def sample(name: str) -> bytes:
    return (DATA / name).read_bytes()


def oracle() -> Dict[str, Any]:
    path = DATA / "oracle.json"
    return json.loads(path.read_text()) if path.exists() else {}
