"""Oracle: tiny OpenVINO IR pairs and what the framework reads back. Lab-only (numpy, openvino CPU)."""

import hashlib
import json
import sys
from pathlib import Path

import numpy as np
import openvino as ov
import openvino.opset13 as ops

out = Path(sys.argv[1])
out.mkdir(parents=True, exist_ok=True)


def mlp():
    x = ops.parameter([-1, 3], np.float32, name="x")
    w = ops.constant(np.arange(6, dtype=np.float32).reshape(3, 2), name="w")
    low = ops.constant(ov.Tensor(np.array([0x21, 0x43, 0x05], np.uint8), ov.Shape([5]), ov.Type.i4), name="nibbles")
    bits = ops.constant(ov.Tensor(np.array([0xB2, 0x80], np.uint8), ov.Shape([9]), ov.Type.u1), name="bits")
    half = ops.constant(np.arange(4, dtype=np.float16), name="half")
    text = ops.constant(ov.Tensor(np.array(["ab", "", "cde"])), name="strings")
    y = ops.relu(ops.matmul(x, w, False, False, name="mm"), name="act")
    results = [y] + [ops.convert(c, "f32", name=c.friendly_name + "_f32") for c in (low, bits, half)] + [text]
    return ov.Model([ops.result(r, name=f"out{i}") for i, r in enumerate(results)], [x], "mlp")


def branch():
    cond = ops.parameter([], bool, name="cond")
    x = ops.parameter([3], np.float32, name="x")

    def body(value):
        a = ops.parameter([3], np.float32, name="a")
        shift = ops.constant(np.full(3, value, np.float32), name=f"shift{value}")
        return ov.Model([ops.result(ops.add(a, shift), name="r")], [a], f"body{value}"), a

    node = ops.if_op(cond.output(0))
    (then_body, a1), (else_body, a2) = body(1), body(2)
    node.set_then_body(then_body)
    node.set_else_body(else_body)
    node.set_input(x.output(0), a1, a2)
    node.set_output(then_body.results[0], else_body.results[0])
    return ov.Model([ops.result(node.output(0), name="y")], [cond, x], "branch")


for name, model in (("mlp", mlp()), ("branch", branch())):
    path = out / f"{name}.xml"
    ov.save_model(model, path, compress_to_fp16=False)
    back = ov.Core().read_model(path)
    constants = {}
    nodes = []

    def walk(function):
        for op in function.get_ordered_ops():
            nodes.append([op.get_type_name(), op.get_friendly_name()])
            if op.get_type_name() == "Constant":
                entry = dict(type=op.get_element_type().get_type_name(), shape=list(op.shape))
                if entry["type"] != "string":
                    entry["sha256"] = hashlib.sha256(bytes(np.ascontiguousarray(op.data).tobytes())).hexdigest()
                constants[op.get_friendly_name()] = entry
            if op.get_type_name() == "If":
                for index in range(2):
                    walk(op.get_function(index))

    walk(back)
    (out / f"{name}.oracle.json").write_text(json.dumps(dict(openvino=ov.__version__, nodes=nodes, constants=constants)))
