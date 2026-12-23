"""Xilinx Vitis AI xmodel layout. Source: docs/formats/FORMAT-xmodel.md (File map)."""

from layout import Layout, P

d = Layout(
    "xmodel",
    "Vitis AI model (.xmodel)",
    "One protobuf Graph message: a name, the operator nodes in order, a tree of subgraphs (one per device), graph settings, and operator definitions.",
    facts=["No signature: protobuf from byte 0", "Nodes in topological order", "Compiled code inside subgraph settings"],
)
f = d.file("model.xmodel", [
    P(1.6, "meta", "name"),
    P(7, "meta", "op nodes", "type, inputs, attributes"),
    P(3, "code", "subgraph tree", "per device"),
    P(2, "meta", "graph settings"),
    P(2.4, "meta", "op definitions"),
])
d.zoom(f, 1, "One op node", [
    P(2, "meta", "name"),
    P(2, "meta", "type", "conv2d-fix"),
    P(2.4, "meta", "inputs", "producer names"),
    P(5, "data", "attributes", "settings, constant weights"),
])
d.closing("Weights are attributes of const operators; the DPU subgraph carries the compiled code.")
d.save()
