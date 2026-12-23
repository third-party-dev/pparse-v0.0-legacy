"""Write the synthetic IMGDNN IR pair used by the unit tests (no vendor tool involved).

    python3 tests/labs/imgdnn/generate.py        # from the package root; writes tests/data/imgdnn/

tiny.json   = header "IMGDNN001007\\n" + a hand-written NNVM graph JSON (data + p0 -> elemwise_add)
tiny.params = header "IMGDNN001007\\n" + tests/data/tvm/legacy.params (TVM 0.15 parameter list, tensor p0 F32 2x3)

Neither file has been loaded by the vendor library: see FORMAT-imgdnn.md and the yannt-1pb child task.
"""

import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
OUT = ROOT / "tests" / "data" / "imgdnn"
HEADER = b"IMGDNN001007\n"

GRAPH = {
    "nodes": [
        {"op": "null", "name": "data", "inputs": []},
        {"op": "null", "name": "p0", "inputs": []},
        {"op": "elemwise_add", "name": "add0", "inputs": [[0, 0, 0], [1, 0, 0]]},
    ],
    "arg_nodes": [0, 1],
    "node_row_ptr": [0, 1, 2, 3],
    "heads": [[2, 0, 0]],
    "attrs": {"shape": ["list_shape", [[2, 3], [2, 3], [2, 3]]], "dtype": ["list_int", [0, 0, 0]]},
}


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "tiny.json").write_bytes(HEADER + json.dumps(GRAPH, indent=2).encode() + b"\n")
    (OUT / "tiny.params").write_bytes(HEADER + (ROOT / "tests" / "data" / "tvm" / "legacy.params").read_bytes())


if __name__ == "__main__":
    main()
