"""Exporter samples and the Graphviz oracle. Lab-only (torch CPU, onnx, pydot, the ``dot`` binary).

``python make_samples.py tests/data/dot net_drawer.py``
"""

import importlib.util
import json
import subprocess
import sys
from pathlib import Path

import onnx
import torch
from onnx import TensorProto, helper
from torch.fx.passes.graph_drawer import FxGraphDrawer

out = Path(sys.argv[1])
# onnx dropped tools/net_drawer.py after 1.16; pass a copy of the v1.16.0 file as the second argument.
spec = importlib.util.spec_from_file_location("net_drawer", sys.argv[2])
net_drawer = importlib.util.module_from_spec(spec)
spec.loader.exec_module(net_drawer)
GetOpNodeProducer, GetPydotGraph = net_drawer.GetOpNodeProducer, net_drawer.GetPydotGraph

info = helper.make_tensor_value_info
graph = helper.make_graph(
    [helper.make_node("MatMul", ["x", "w"], ["h"], name="mm"), helper.make_node("Relu", ["h"], ["y"])],
    "g",
    [info("x", TensorProto.FLOAT, [1, 3]), info("w", TensorProto.FLOAT, [3, 2])],
    [info("y", TensorProto.FLOAT, [1, 2])],
)
model = helper.make_model(graph)
drawn = GetPydotGraph(model.graph, name="g", rankdir="LR", node_producer=GetOpNodeProducer("", shape="box", style="filled"))
(out / "onnx.dot").write_text(drawn.to_string())


class Net(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.linear = torch.nn.Linear(3, 2)

    def forward(self, x):
        return torch.relu(self.linear(x))


torch.manual_seed(0)
traced = torch.fx.symbolic_trace(Net())
(out / "fx.dot").write_text(FxGraphDrawer(traced, "net").get_dot_graph().to_string())

for path in sorted(out.glob("*.dot")) + sorted(out.glob("*.gv")):
    found = json.loads(subprocess.run(["dot", "-Tjson0", str(path)], capture_output=True, check=True, text=True).stdout)
    objects = found.get("objects", [])
    groups = found.get("_subgraph_cnt", 0)
    names = {item["_gvid"]: item["name"] for item in objects}
    oracle = dict(
        name=found["name"],
        directed=found["directed"],
        nodes=sorted(item["name"] for item in objects[groups:]),
        edges=sorted([names[e["tail"]], names[e["head"]]] for e in found.get("edges", [])),
        subgraphs=sorted(item["name"] for item in objects[:groups] if not item["name"].startswith("%")),
    )
    path.with_name(path.name + ".oracle.json").write_text(json.dumps(oracle))
