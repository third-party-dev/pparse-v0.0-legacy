"""MindSpore Lite layout. Source: docs/formats/FORMAT-mslite.md (Structures)."""

from layout import Layout, P

d = Layout(
    "mslite",
    "MindSpore Lite model (.ms)",
    "A FlatBuffer with root table MetaGraph: nodes, and a list of all tensors in which constant tensors carry their bytes inline.",
    facts=["FlatBuffer, identifier MSL0 or similar", "Little-endian", "Weights inline in tensors", "Outline from the schema"],
)
f = d.file("model.ms", [
    P(1.6, "index", "root offset"),
    P(1.4, "magic", "MSL0"),
    P(2.4, "meta", "name, version"),
    P(4, "meta", "nodes", "operator, inputs, outputs"),
    P(7, "data", "all tensors", "shape, type, data"),
    P(2, "meta", "subgraphs"),
], ruler=["0", "4", "8", None, None, None, None])
d.zoom(f, 4, "One tensor", [
    P(2, "meta", "data type"),
    P(2, "meta", "dims"),
    P(2, "meta", "format", "NHWC, ..."),
    P(5, "data", "data", "bytes, if constant"),
    P(3, "meta", "quant params", "scale, zero point"),
])
d.closing("Nodes refer to tensors by their position in the all-tensors list.")
d.save()
