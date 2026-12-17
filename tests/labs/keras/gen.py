#!/usr/bin/env python3
"""Write the Keras fixtures of ``tests/data/keras`` and ``oracle.json`` (lab only: needs keras, h5py, a CPU backend).

    python -m venv v && v/bin/pip install keras h5py numpy optree ml-dtypes scipy jax
    KERAS_BACKEND=jax v/bin/python tests/labs/keras/gen.py tests/data/keras

Keras 3.16.0, jax CPU backend (no GPU wheels). The oracle is what h5py reads from each file: per dataset path,
dtype, shape and sha256 of the bytes. pparse never imports any of this; ``tests/unit/test_keras_parser.py`` compares
against the JSON and skips the comparison when it is absent. Existing fixtures are not rewritten.
"""

from __future__ import annotations

import hashlib
import io
import json
import sys
import zipfile
from pathlib import Path


def build(out: Path) -> None:
    import keras
    import numpy as np

    keras.utils.set_random_seed(0)
    m = keras.Sequential(
        [keras.layers.Input((8,)), keras.layers.Dense(4, activation="relu", name="d1"), keras.layers.Dense(2, name="d2")],
        name="seq",
    )
    m.compile(optimizer="adam", loss="mse")
    m.fit(np.zeros((4, 8)), np.zeros((4, 2)), verbose=0)
    m.save(out / "seq.keras")
    m.save_weights(out / "seq.weights.h5")
    m.save(out / "seq-legacy.h5")
    a, b = keras.Input((6, 6, 1), name="img"), keras.Input((3,), name="vec")
    inner = keras.Sequential([keras.layers.Dense(3, name="inner_dense")], name="inner")
    x = keras.layers.Conv2D(2, 3, name="conv")(a)
    x = keras.layers.BatchNormalization(name="bn")(x)
    x = keras.layers.Flatten()(x)
    z = keras.layers.Concatenate(name="cat")([x, inner(b)])
    f = keras.Model([a, b], keras.layers.Dense(2, name="out")(z), name="func")
    f.save(out / "func.keras")
    f.save_weights(out / "func.weights.h5")
    f.save(out / "func-legacy.h5")
    keras.Sequential([keras.layers.Input((8,)), keras.layers.Dense(4, dtype="bfloat16", name="bf")], name="bf16").save(out / "bf16.keras")
    q = keras.Sequential([keras.layers.Input((8,)), keras.layers.Dense(4, name="q")], name="q8")
    q.quantize("int8")
    q.save(out / "int8.keras")
    s = keras.Sequential([keras.layers.Input((8,)), keras.layers.Dense(4, name="d1"), keras.layers.Dense(2, name="d2")], name="seq")
    s.save_weights(out / "shard.weights.json", max_shard_size=0.0000003)


def oracle_of(path: Path) -> dict:
    import h5py

    if path.suffix == ".json":
        return {"json": json.loads(path.read_text())}
    raw = path.read_bytes()
    if path.suffix == ".keras":
        archive = zipfile.ZipFile(path)
        raw = archive.read("model.weights.h5")
    out = {}
    with h5py.File(io.BytesIO(raw)) as handle:
        def visit(name: str, item) -> None:
            if isinstance(item, h5py.Dataset):
                out["/" + name] = {
                    "dtype": str(item.dtype), "shape": list(item.shape),
                    "sha256": hashlib.sha256(item[()].tobytes() if item.dtype.kind != "V" else bytes(item[()].tobytes())).hexdigest(),
                    "attrs": {k: str(v) for k, v in item.attrs.items()},
                }
        handle.visititems(visit)
    return out


def main() -> None:
    out = Path(sys.argv[1])
    out.mkdir(parents=True, exist_ok=True)
    if not (out / "seq.keras").exists():
        build(out)
    oracle = {path.name: oracle_of(path) for path in sorted(out.iterdir()) if path.suffix in (".keras", ".h5", ".json") and path.name != "oracle.json"}
    (out / "oracle.json").write_text(json.dumps(oracle, indent=1, sort_keys=True) + "\n")


if __name__ == "__main__":
    main()
