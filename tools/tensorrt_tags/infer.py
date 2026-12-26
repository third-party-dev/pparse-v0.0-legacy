"""The inferred method (no GPU): tags named from the ONNX nodes their layers came from.

    python3 infer.py --out CANDIDATE.json PLAN... [--onnx MODEL.onnx]...

A layer of a 0xF0 plan cites its ONNX nodes (``origins``). The operator of a node is the one the source ONNX gives it (``--onnx``), else the last
part of its name when that is an ONNX operator (``/model.0/conv/Conv`` is ``Conv``). A layer's **anchor** is its one non-pointwise operator (a
fused Conv + Sigmoid + Mul is a convolution); a layer of pointwise operators only has none. A tag is named when it was seen at least
``--least`` times (2) and every one of its layers has the same anchor; anything else is listed as unsettled with what was seen, and stays raw
in the index. Plans of different versions give one candidate table each."""

import argparse
import collections
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import common  # noqa: E402

#: The layer type of TensorRT that an ONNX anchor becomes. Only those that are one layer type whatever the parameters.
LAYER = {"Conv": "Convolution", "ConvTranspose": "Deconvolution", "MatMul": "MatrixMultiply", "Gemm": "MatrixMultiply", "Softmax": "Softmax",
         "Concat": "Concatenation", "Resize": "Resize", "Gather": "Gather", "TopK": "TopK", "Slice": "Slice", "MaxPool": "Pooling",
         "AveragePool": "Pooling", "GlobalAveragePool": "Pooling", "Transpose": "Shuffle", "Reshape": "Shuffle", "Flatten": "Shuffle",
         "LayerNormalization": "Normalization", "ReduceMean": "Reduce", "ReduceSum": "Reduce", "ReduceMax": "Reduce", "Einsum": "Einsum"}
POINTWISE = {"Relu", "Sigmoid", "Tanh", "Mul", "Add", "Sub", "Div", "Pow", "Sqrt", "Exp", "Log", "Erf", "Clip", "LeakyRelu", "HardSigmoid",
             "HardSwish", "Neg", "Abs", "Min", "Max", "Cast", "Identity", "Elu", "Selu", "Softplus", "Gelu", "Where", "Equal", "Less", "Greater", "Not"}


def onnx_ops(paths):
    ops = {}
    for p in paths:
        try:
            g = common.graph(p)["result"]["graphs"][0]
        except common.NoGraph as e:
            common.fail("%s: %s" % (p, e))
        for n in g["nodes"]:
            if n["kind"] == "operator" and n["name"]:
                ops[n["name"]] = n["op"]
    return ops


def anchor(origins, ops):
    """The layer type a layer's origins say, 'pointwise', or None when they do not say one thing."""
    kinds = []
    for o in origins:
        op = ops.get(o) or o.rstrip("/").rsplit("/", 1)[-1].split("_")[0]
        if op in POINTWISE:
            continue
        if op not in LAYER:
            return None
        kinds.append(LAYER[op])
    if not origins:
        return None
    if not kinds:
        return "pointwise"
    return kinds[0] if len(set(kinds)) == 1 else None


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    p.add_argument("plans", nargs="+")
    p.add_argument("--onnx", action="append", default=[])
    p.add_argument("--least", type=int, default=2)
    p.add_argument("--out", required=True)
    o = p.parse_args(argv)
    ops = onnx_ops(o.onnx)
    seen = collections.defaultdict(lambda: collections.defaultdict(list))  # version -> tag -> [(plan, layer, anchor)]
    for plan in o.plans:
        key = common.version(plan)
        try:
            found, whole = common.layers(plan)
        except common.NoGraph as e:
            common.fail("%s: %s" % (plan, e))
        if not whole:
            common.fail("%s: the walk does not reach the trailer: the format changed, open a parser issue before going on" % plan)
        for name, t, origins in found:
            seen[key][t].append((os.path.basename(plan), name, anchor(origins, ops)))
    out = []
    for (producer, revision), tags in sorted(seen.items(), key=str):
        table, unsettled = {}, {}
        for t, rows in sorted(tags.items()):
            anchors = {a for *_, a in rows}
            evidence = ["%s: layer %s" % (plan, name) for plan, name, _ in rows[:5]]
            if len(anchors) == 1 and None not in anchors and "pointwise" not in anchors and len(rows) >= o.least:
                table[common.tag(t)] = {"layer": anchors.pop(), "method": "inferred", "observations": len(rows), "evidence": evidence}
            else:
                unsettled[common.tag(t)] = {"seen": sorted(map(str, anchors)), "observations": len(rows), "evidence": evidence}
        out.append({"producer": producer, "revision": revision, "arch": None, "plans": sorted({r[0] for rows in tags.values() for r in rows}), "tags": table, "unsettled": unsettled})
    common.save(o.out, {"format": 1, "method": "inferred", "candidates": out})
    for c in out:
        print("%s rev %s: %d tags named, %d unsettled" % (c["producer"], c["revision"], len(c["tags"]), len(c["unsettled"])))


if __name__ == "__main__":
    main()
