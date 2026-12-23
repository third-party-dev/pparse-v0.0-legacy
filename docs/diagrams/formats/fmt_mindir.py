"""MindSpore MindIR layout. Source: docs/formats/FORMAT-mindir.md (File map, Structures)."""

from layout import Layout, P

d = Layout(
    "mindir",
    "MindSpore model (.mindir)",
    "One protobuf message, very like ONNX: version and producer fields, a graph of nodes, and parameters holding the weights.",
    facts=["No signature: protobuf from byte 0", "No header or footer", "Weights inline or in external files"],
)
f = d.file("model.mindir", [
    P(1.8, "header", "ir_version"),
    P(2.4, "meta", "producer", "name, version"),
    P(9, "meta", "graph", "nodes and parameters"),
    P(2, "meta", "functions"),
    P(2, "meta", "primitives"),
])
g = d.zoom(f, 2, "The graph", [
    P(4, "meta", "nodes", "op type, inputs, outputs"),
    P(6, "data", "parameters", "weights"),
    P(2.4, "meta", "inputs, outputs"),
])
d.zoom(g, 1, "One parameter", [
    P(2, "meta", "dims"),
    P(2, "meta", "data type"),
    P(2, "meta", "name"),
    P(5, "data", "raw data", "values"),
    P(3, "index", "external data", "or a file location"),
])
d.save()
