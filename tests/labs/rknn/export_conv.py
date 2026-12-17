import argparse
import sys
from pathlib import Path

import numpy as np
from onnx import TensorProto, checker, helper, numpy_helper, save
from rknn.api import RKNN


def export(target, variant, output):
    # A separate output directory also scopes Toolkit2's generated logs.
    output.mkdir(parents=True, exist_ok=True)
    h = 16
    weights = ((np.arange(216) % 23) - 11).astype(np.float32).reshape(8, 3, 3, 3) / 16
    if variant == "weight":
        weights[3, 1, 1, 1] += 1 / 8  # preserve the channel extrema
    stride = 2 if variant == "stride" else 1
    nodes = [
        helper.make_node("Conv", ["x", "w"], ["y"], name="probe_conv", pads=[1, 1, 1, 1], strides=[stride, stride])
    ]
    dynamic = variant == "dynamic"
    dims = ["h", "w"] if dynamic else [h, h]
    out_dims = dims if dynamic else [h // stride, h // stride]
    graph = helper.make_graph(
        nodes,
        "probe",
        [helper.make_tensor_value_info("x", TensorProto.FLOAT, [1, 3, *dims])],
        [helper.make_tensor_value_info("y", TensorProto.FLOAT, [1, 8, *out_dims])],
        [numpy_helper.from_array(weights, "w")],
    )
    model = helper.make_model(graph, ir_version=8, opset_imports=[helper.make_opsetid("", 13)])
    checker.check_model(model)
    save(model, output / "probe.onnx")
    calib = np.random.default_rng(547).uniform(0, 1, (1, 3, h, h)).astype(np.float32)
    np.save(output / "calib.npy", calib)
    (output / "dataset.txt").write_text(str(output / "calib.npy") + "\n")
    api = RKNN()
    try:
        options = {"target_platform": target, "optimization_level": 0}
        if dynamic:
            options["dynamic_input"] = [[[1, 3, 16, 16]], [[1, 3, 24, 24]], [[1, 3, 32, 32]]]
        for label, result in (
            ("config", lambda: api.config(**options)),
            ("load", lambda: api.load_onnx(model=str(output / "probe.onnx"))),
            ("build", lambda: api.build(do_quantization=not dynamic, dataset=str(output / "dataset.txt"))),
            ("export", lambda: api.export_rknn(str(output / "probe.rknn"))),
        ):
            status = result()
            if status != 0:
                sys.exit(f"{label} failed with {status}")
    finally:
        api.release()


if __name__ == "__main__":
    cli = argparse.ArgumentParser()
    cli.add_argument("target")
    cli.add_argument("variant", choices=("base", "repeat", "weight", "stride", "dynamic"))
    cli.add_argument("output", type=Path)
    args = cli.parse_args()
    export(args.target, args.variant, args.output.resolve())
