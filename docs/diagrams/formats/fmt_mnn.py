"""Alibaba MNN layout. Source: docs/formats/FORMAT-mnn.md (File map, Structures)."""

from layout import Layout, P

d = Layout(
    "mnn",
    "MNN model (.mnn)",
    "A FlatBuffer with root table Net: tensor names, a list of operators holding their weights, and extra info at the end.",
    facts=["No identifier: the root offset is first", "Little-endian", "Weights live inside operators", "Extra info is a FlatBuffer inside"],
)
f = d.file("model.mnn", [
    P(1.6, "index", "root offset"),
    P(2, "meta", "Net table", "12 fields"),
    P(1.6, "meta", "uuid"),
    P(2.4, "meta", "tensor names"),
    P(9, "data", "operators", "type, parameters, weights"),
    P(2, "nested", "extra info"),
    P(2.2, "meta", "bizCode", "metadata JSON"),
], ruler=["0", "0x4", "0x44", "0x70", "0x2338", None, None, None])
d.zoom(f, 4, "One operator", [
    P(2, "meta", "name"),
    P(2, "meta", "type", "Convolution"),
    P(2.6, "meta", "inputs, outputs", "tensor numbers"),
    P(6, "data", "parameters", "settings and weights"),
])
d.closing("Ruler offsets come from one sample's first bytes; the order of the tables after them is chosen by the writer.")
d.save()
