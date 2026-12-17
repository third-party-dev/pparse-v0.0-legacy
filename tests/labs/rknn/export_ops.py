"""Isolate graph and CNA changes in the Toolkit2 2.3.2 laboratory."""

import argparse
import math
from pathlib import Path

import numpy as np
from onnx import TensorProto, checker, helper, numpy_helper, save
from rknn.api import RKNN


def add_operator(nodes, initializers, variant, shape):
    """Build isolated pooling, concat and split variants over the Conv result."""
    family, _, setting = variant.partition("_")
    inputs = ["conv"]
    names = ["result"]
    if family in ("avg", "max"):
        op = "AveragePool" if family == "avg" else "MaxPool"
        attrs = {
            "kernel_shape": [3, 2] if setting == "kernel" else [2, 3],
            "pads": [1, 0, 1, 0] if setting == "pad" else [0, 1, 0, 1],
            "strides": [1, 2] if setting == "stride" else [2, 1],
        }
        if setting == "include":
            attrs["count_include_pad"] = 1
        if setting == "ceil":
            attrs["ceil_mode"] = 1
        if setting == "dilate":
            attrs["dilations"] = [2, 1]
        round_down_or_up = math.ceil if attrs.get("ceil_mode") else math.floor
        for i, dilation in enumerate(attrs.get("dilations", [1, 1])):
            kernel = 1 + (attrs["kernel_shape"][i] - 1) * dilation
            padded = shape[i + 2] + attrs["pads"][i] + attrs["pads"][i + 2]
            shape[i + 2] = round_down_or_up((padded - kernel) / attrs["strides"][i]) + 1
        shapes = [shape]
    else:
        axis_text, _, unequal = setting.partition("_")
        axis = int(axis_text)
        attrs = {"axis": axis}
        if family == "concat":
            op = "Concat"
            nodes.append(helper.make_node("Relu", ["conv"], ["other"], name="other"))
            inputs.append("other")
            shape[axis] *= 2
            shapes = [shape]
        else:
            op = "Split"
            first = shape[axis] // 2 - bool(unequal)
            sizes = [first, shape[axis] - first]
            initializers.append(numpy_helper.from_array(np.array(sizes, dtype=np.int64), "split_sizes"))
            inputs.append("split_sizes")
            names = ["first", "second"]
            shapes = [shape.copy(), shape.copy()]
            for output_shape, size in zip(shapes, sizes):
                output_shape[axis] = size
    nodes.append(helper.make_node(op, inputs, names, name="op_probe", **attrs))
    return [
        helper.make_tensor_value_info(name, TensorProto.FLOAT, output_shape)
        for name, output_shape in zip(names, shapes)
    ]


def export(target, variant, output):
    output = output.resolve()
    output.mkdir(parents=True, exist_ok=True)
    h, w = 16, 20
    kh = 1 if variant in ("pointwise", "kernel_w") else 3
    kw = 1 if variant in ("pointwise", "kernel_h") else 3
    stride = [1, 2] if variant == "stride_w" else [2, 1] if variant == "stride_h" else [1, 1]
    dilation = [1, 2] if variant == "dilation_w" else [2, 1] if variant == "dilation_h" else [1, 1]
    pad = [((kh - 1) // 2) * dilation[0], ((kw - 1) // 2) * dilation[1]] * 2
    if variant == "shift":
        pad = [0, 0, 2, 2]
    if variant == "valid":
        pad = [0, 0, 0, 0]
    if variant == "shift_w":
        pad = [1, 0, 1, 2]
    if variant == "shift_h":
        pad = [0, 1, 2, 1]
    out_h = (h + pad[0] + pad[2] - dilation[0] * (kh - 1) - 1) // stride[0] + 1
    out_w = (w + pad[1] + pad[3] - dilation[1] * (kw - 1) - 1) // stride[1] + 1
    weights = np.random.default_rng(57).integers(-32, 33, (8, 3, 3, 3)).astype(np.float32) / 64
    hs, ws = (3 - kh) // 2, (3 - kw) // 2
    weights = weights[:, :, hs : hs + kh, ws : ws + kw].copy()
    nodes = [
        helper.make_node(
            "Conv",
            ["x", "weights"],
            ["conv"],
            name="conv_probe",
            pads=pad,
            strides=stride,
            dilations=dilation,
        )
    ]
    conv = helper.make_tensor_value_info("conv", TensorProto.FLOAT, [1, 8, out_h, out_w])
    outputs = [conv]
    if variant in ("transpose", "transpose_swap", "tap"):
        perm = [0, 3, 2, 1] if variant == "transpose_swap" else [0, 2, 3, 1]
        nodes.append(helper.make_node("Transpose", ["conv"], ["hwc"], name="transpose_probe", perm=perm))
        shape = [1, 8, out_h, out_w]
        outputs = [helper.make_tensor_value_info("hwc", TensorProto.FLOAT, [shape[axis] for axis in perm])]
        if variant == "tap":
            outputs.insert(0, conv)
    initializers = [numpy_helper.from_array(weights, "weights")]
    if variant.startswith("softmax"):
        axis = 1 if variant in ("softmax_c", "softmax_reshape") else 3
        nodes.append(helper.make_node("Softmax", ["conv"], ["softmax"], name="softmax_probe", axis=axis))
        outputs = [helper.make_tensor_value_info("softmax", TensorProto.FLOAT, [1, 8, out_h, out_w])]
    if variant in ("reshape", "reshape_flat", "softmax_reshape"):
        source = "softmax" if variant == "softmax_reshape" else "conv"
        shape = [1, 8 * out_h * out_w] if variant != "reshape" else [1, 8, out_h * out_w]
        initializers.append(numpy_helper.from_array(np.asarray(shape, dtype=np.int64), "new_shape"))
        nodes.append(helper.make_node("Reshape", [source, "new_shape"], ["reshaped"], name="reshape_probe"))
        outputs = [helper.make_tensor_value_info("reshaped", TensorProto.FLOAT, shape)]
    if variant.startswith(("avg_", "max_", "concat_", "split_")):
        outputs = add_operator(nodes, initializers, variant, [1, 8, out_h, out_w])
    graph = helper.make_graph(
        nodes,
        "attributes",
        [helper.make_tensor_value_info("x", TensorProto.FLOAT, [1, 3, h, w])],
        outputs,
        initializers,
    )
    model = helper.make_model(graph, ir_version=8, opset_imports=[helper.make_opsetid("", 13)])
    checker.check_model(model)
    save(model, output / "probe.onnx")
    np.save(output / "calib.npy", np.random.default_rng(547).random((1, 3, h, w), dtype=np.float32))
    (output / "dataset.txt").write_text(str(output / "calib.npy") + "\n")
    api = RKNN()
    try:
        if api.config(target_platform=target, optimization_level=0) != 0:
            raise RuntimeError("config")
        if api.load_onnx(model=str(output / "probe.onnx")) != 0:
            raise RuntimeError("load")
        if api.build(do_quantization=True, dataset=str(output / "dataset.txt")) != 0:
            raise RuntimeError("build")
        if api.export_rknn(str(output / "probe.rknn")) != 0:
            raise RuntimeError("export")
    finally:
        api.release()


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("target")
    parser.add_argument("variant")
    parser.add_argument("output", type=Path)
    options = parser.parse_args()
    export(options.target, options.variant, options.output)
