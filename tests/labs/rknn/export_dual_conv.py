import argparse
from pathlib import Path

import numpy as np
from onnx import TensorProto, checker, helper, numpy_helper, save
from rknn.api import RKNN


def export(target, variant, output, shapes):
    output = output.resolve()
    output.mkdir(parents=True, exist_ok=True)
    dims = [1, 8, "h", "w"] if len(shapes) > 1 else [1, 8, shapes[0], shapes[0]]
    weights = [
        np.random.default_rng(seed).integers(-32, 33, (8, 8, 3, 3)).astype(np.float32) / 64 for seed in (547, 912)
    ]
    if variant in ("a", "b"):
        weights[variant == "b"][3, 4, 1, 1] += 1 / 8
    graph = helper.make_graph(
        [
            helper.make_node("Conv", ["x", "a"], ["middle"], name="probe_a", pads=[1, 1, 1, 1]),
            helper.make_node("Conv", ["middle", "b"], ["y"], name="probe_b", pads=[1, 1, 1, 1]),
        ],
        "dual",
        [helper.make_tensor_value_info("x", TensorProto.FLOAT, dims)],
        [helper.make_tensor_value_info("y", TensorProto.FLOAT, dims)],
        [numpy_helper.from_array(weight, name) for name, weight in zip(("a", "b"), weights)],
    )
    model = helper.make_model(graph, ir_version=8, opset_imports=[helper.make_opsetid("", 13)])
    checker.check_model(model)
    save(model, output / "probe.onnx")

    api = RKNN()
    try:
        config = {"target_platform": target, "optimization_level": 0}
        if len(shapes) > 1:
            config["dynamic_input"] = [[[1, 8, size, size]] for size in shapes]
        for action in (
            lambda: api.config(**config),
            lambda: api.load_onnx(model=str(output / "probe.onnx")),
            lambda: api.build(do_quantization=False),
            lambda: api.export_rknn(str(output / "probe.rknn")),
        ):
            if action() != 0:
                raise RuntimeError("Toolkit2 export failed")
    finally:
        api.release()


if __name__ == "__main__":
    cli = argparse.ArgumentParser()
    cli.add_argument("target")
    cli.add_argument("variant", choices=("base", "a", "b"))
    cli.add_argument("output", type=Path)
    cli.add_argument("shapes", type=int, nargs="+")
    args = cli.parse_args()
    export(args.target, args.variant, args.output, args.shapes)
