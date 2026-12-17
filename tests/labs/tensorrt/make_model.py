"""Write the deterministic ONNX input for a controlled TensorRT fixture build."""

import argparse
from pathlib import Path

import onnx
from onnx import TensorProto, helper


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()

    shape = [1, 4]
    weights = helper.make_tensor("weights", TensorProto.FLOAT, [4, 4], range(1, 17))
    matmul = helper.make_node("MatMul", ["input", "weights"], ["output"], name="fixture_matmul")
    graph = helper.make_graph(
        [matmul],
        "tensorrt_fixture",
        [helper.make_tensor_value_info("input", TensorProto.FLOAT, shape)],
        [helper.make_tensor_value_info("output", TensorProto.FLOAT, shape)],
        [weights],
    )
    model = helper.make_model(
        graph, ir_version=8, opset_imports=[helper.make_opsetid("", 13)],
        producer_name="pparse-tensorrt-lab",
    )
    onnx.checker.check_model(model)
    onnx.save_model(model, args.output)


if __name__ == "__main__":
    main()
