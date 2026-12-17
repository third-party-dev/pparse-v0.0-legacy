#!/usr/bin/env python3
"""Write samples/oracle.json: GGUFReader's view of every lab sample (needs gguf-py: pip install gguf numpy).

Oracle only; never imported by pparse or the unit tests (they read the JSON, and skip when it is absent).
Per file: endian, alignment, kv count, tensors (name, ggml type name, shape, data_offset, n_bytes).
GGUFReader sizes Q8_1 blocks at gguf-py's stale 40 bytes (ggml: 36), so for Q8_1 the entry carries ggml's size
in ``n_bytes`` and gguf-py's in ``gguf_py_n_bytes``.

    python oracle.py [SAMPLES_DIR]          # default: ./samples
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

from gguf import GGUFReader

BLOCK = {"Q8_1": (32, 36)}  # ggml-common.h: sizeof(block_q8_1)


def entry(path: Path) -> dict:
    reader = GGUFReader(str(path))
    alignment = 32
    for key, field in reader.fields.items():
        if key == "general.alignment":
            alignment = int(field.parts[field.data[0]][0])
    tensors = []
    for t in reader.tensors:
        name = t.tensor_type.name
        n_bytes = int(t.n_bytes)
        item = dict(name=t.name, type=name, shape=[int(x) for x in t.shape], data_offset=int(t.data_offset), n_bytes=n_bytes)
        if name in BLOCK:
            elems, size = BLOCK[name]
            item["gguf_py_n_bytes"] = n_bytes
            item["n_bytes"] = int(t.n_elements) // elems * size
        tensors.append(item)
    return dict(
        endian=">" if reader.endianess.name == "BIG" else "<", alignment=alignment, kv_count=len(reader.fields), tensors=tensors
    )


def main() -> None:
    folder = Path(sys.argv[1] if len(sys.argv) > 1 else "samples")
    out = {p.name: entry(p) for p in sorted(folder.glob("*.gguf"))}
    (folder / "oracle.json").write_text(json.dumps(out, indent=1, sort_keys=True) + "\n")
    print(f"{len(out)} files -> {folder / 'oracle.json'}")


if __name__ == "__main__":
    main()
