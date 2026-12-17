#!/usr/bin/env python3
"""Write ``<name>.oracle.json`` for TFLite samples from ``flatc --json`` (lab tool, never imported by pparse).

    python3 oracle.py SCHEMA.fbs OUTDIR NAME=PATH [NAME=PATH ...]

The oracle holds derived facts only (tensor names, types, shapes, buffer sizes and sha256, operators,
graph inputs/outputs, metadata names), never sample bytes. ``tests/unit/test_tflite_parser.py`` compares
pparse with it and skips a sample whose oracle or file is absent.
"""

from __future__ import annotations

import hashlib
import json
import subprocess
import sys
import tempfile
from pathlib import Path


def summarize(model: dict) -> dict:
    buffers = model.get("buffers", [])
    codes = []
    for code in model.get("operator_codes", []):
        # flatc prints enum names; the op is the larger code, as TFLite does (the byte field saturates at 127).
        codes.append({"deprecated": code.get("deprecated_builtin_code"), "builtin": code.get("builtin_code"), "custom": code.get("custom_code")})
    out = {
        "version": model.get("version"),
        "description": model.get("description"),
        "n_buffers": len(buffers),
        "metadata": [m["name"] for m in model.get("metadata", [])],
        "operator_codes": codes,
        "signatures": [
            {
                "key": s.get("signature_key"),
                "subgraph": s.get("subgraph_index", 0),
                "inputs": {m["name"]: m.get("tensor_index", 0) for m in s.get("inputs", [])},
                "outputs": {m["name"]: m.get("tensor_index", 0) for m in s.get("outputs", [])},
            }
            for s in model.get("signature_defs", [])
        ],
        "subgraphs": [],
    }
    for sg in model.get("subgraphs", []):
        tensors = []
        for t in sg.get("tensors", []):
            b = t.get("buffer", 0)
            data = buffers[b].get("data") if b < len(buffers) else None
            tensors.append(
                {
                    "name": t.get("name"),
                    "type": t.get("type", "FLOAT32"),
                    "shape": t.get("shape", []),
                    "buffer": b,
                    "nbytes": len(data) if data else 0,
                    "sha256": hashlib.sha256(bytes(data)).hexdigest() if data else None,
                    "quantization": t.get("quantization"),
                }
            )
        ops = [
            {
                "opcode_index": o.get("opcode_index", 0),
                "inputs": o.get("inputs", []),
                "outputs": o.get("outputs", []),
                "options_type": o.get("builtin_options_type"),
            }
            for o in sg.get("operators", [])
        ]
        out["subgraphs"].append(
            {"name": sg.get("name"), "inputs": sg.get("inputs", []), "outputs": sg.get("outputs", []), "tensors": tensors, "operators": ops}
        )
    return out


def main() -> None:
    schema, outdir, *samples = sys.argv[1:]
    for item in samples:
        name, path = item.split("=", 1)
        with tempfile.TemporaryDirectory() as tmp:
            subprocess.run(["flatc", "--json", "--strict-json", "--raw-binary", "-o", tmp, schema, "--", path], check=True)
            dumped = next(Path(tmp).glob("*.json"))
            model = json.loads(dumped.read_text())
        digest = hashlib.sha256(Path(path).read_bytes()).hexdigest()
        result = {"name": name, "size": Path(path).stat().st_size, "sha256": digest, **summarize(model)}
        Path(outdir, f"{name}.oracle.json").write_text(json.dumps(result, indent=1, sort_keys=True) + "\n")


if __name__ == "__main__":
    main()
