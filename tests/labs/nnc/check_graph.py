"""Graph consistency of ENNC FlatBuffers, read with flatc and ennc.fbs (lab oracle, never imported by pparse).

Usage: python -I check_graph.py [--json] FILE.nnc...     (needs flatc on PATH)
Each check is the evidence for one inferred field of ennc.fbs, see docs/formats/FORMAT-nnc.md.
"""
import json
import math
import os
import struct
import subprocess
import sys
import tempfile

SCHEMA = os.path.join(os.path.dirname(os.path.abspath(__file__)), "ennc.fbs")
WIDTH = {"UINT8": 1, "INT8": 1, "FLOAT16": 2, "INT32": 4, "FLOAT32": 4}
NONE = 0xFFFFFFFF


def decode(data):
    if data[:4] == b"NNC3":
        base, size = struct.unpack_from("<I", data, 8)[0], struct.unpack_from("<Q", data, 0x10)[0]
        data = data[base : base + size]
    with tempfile.TemporaryDirectory() as tmp:
        with open(os.path.join(tmp, "m.bin"), "wb") as out:
            out.write(data)
        subprocess.run(["flatc", "--json", "--strict-json", "--defaults-json", "-o", tmp, SCHEMA, "--",
                        os.path.join(tmp, "m.bin")], check=True)
        with open(os.path.join(tmp, "m.json")) as src:
            return json.load(src)


def check(m):
    (g,) = m["subgraphs"]
    tensors, ops, out = g["tensors"], g["operators"], {}
    producer, consumers = {}, {}
    for i, op in enumerate(ops):
        for t in op["outputs"]:
            producer[t] = i
        for t in op["inputs"]:
            consumers.setdefault(t, []).append(i)
    plain = [i for i, t in enumerate(tensors) if not t["buffer"]]
    const = [i for i, t in enumerate(tensors) if t["buffer"]]
    out["producer"] = all(t["producer"] == producer.get(i, NONE) for i, t in enumerate(tensors))
    out["consumers"] = all(tensors[i].get("consumers", []) == consumers.get(i, []) for i in plain)
    out["constants_list_no_consumers"] = not any(tensors[i].get("consumers") for i in const)
    out["constants_have_no_producer"] = not any(i in producer for i in const)
    io = g["inputs"] + g["outputs"]
    bind = {i: tensors[i]["binding"] for i in plain}
    if any(bind.values()):
        out["binding_io"] = all(v >> 24 == (io.index(i) + 1 if i in io else 0) for i, v in bind.items())
        out["binding_order"] = sorted(v & 0xFF for v in bind.values()) == list(range(1, len(bind) + 1))
        out["binding_middle_zero"] = not any(v & 0xFFFF00 for v in bind.values())
        out["constants_have_no_binding"] = not any(tensors[i]["binding"] for i in const)
    out["buffer_length"] = all(
        (len(b.get("data", [])) or b["size"]) == math.prod(t["shape"]) * WIDTH[t["type"]]
        for t, b in ((tensors[i], m["buffers"][tensors[i]["buffer"]]) for i in const))
    out["cast_types"] = all(
        (op["builtin_options"]["in_data_type"], op["builtin_options"]["out_data_type"])
        == (tensors[op["inputs"][0]]["type"], tensors[op["outputs"][0]]["type"])
        for op in ops if op["builtin_options_type"] == "CastOptions")
    return out


def summary(m):
    (g,) = m["subgraphs"]
    ref = lambda i: [g["tensors"][i]["name"], g["tensors"][i]["type"], g["tensors"][i]["shape"]]
    return {"version": m["version"], "graph": g["name"], "tensors": len(g["tensors"]),
            "ops": [m["operator_codes"][o["opcode_index"]]["builtin_code"] for o in g["operators"]],
            "inputs": [ref(i) for i in g["inputs"]], "outputs": [ref(i) for i in g["outputs"]],
            "constants": [ref(i) for i, t in enumerate(g["tensors"]) if t["buffer"]]}


if __name__ == "__main__":
    as_json, files, result = sys.argv[1] == "--json", [a for a in sys.argv[1:] if a != "--json"], {}
    for fn in files:
        with open(fn, "rb") as src:
            model = decode(src.read())
        result[os.path.basename(fn)] = summary(model)
        failed = [k for k, v in check(model).items() if not v]
        print(os.path.basename(fn), model["version"], "failed:", failed or "none", file=sys.stderr)
    if as_json:
        print(json.dumps(result, indent=1))
