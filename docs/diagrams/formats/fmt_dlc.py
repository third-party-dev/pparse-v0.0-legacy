"""Qualcomm SNPE DLC layout. Source: docs/formats/FORMAT-dlc.md (File map, Structures)."""

from layout import Layout, P

d = Layout(
    "dlc",
    "Qualcomm SNPE / QNN container (.dlc)",
    "A zip (ZIP64) of three members: a text metadata file, the network as a FlatBuffer, and the parameters as a FlatBuffer.",
    facts=["A zip archive (starts with PK)", "Members: dlc.metadata, model, model.params", "FlatBuffers inside", "Layout from one sample's head and tail"],
)
f = d.file("model.dlc", [
    P(1, "index", "entry"),
    P(2.4, "meta", "dlc.metadata", "key=value text"),
    P(1, "index", "entry"),
    P(4, "meta", "model", "graph: nodes, tensors"),
    P(1, "index", "entry"),
    P(6, "data", "model.params", "weights"),
    P(2.2, "index", "zip directory", "ZIP64"),
])
d.zoom(f, 3, "The model member", [
    P(2, "header", "header", "8 bytes"),
    P(1.6, "magic", "NETD"),
    P(4, "meta", "graph", "name, nodes"),
    P(4, "meta", "tensors", "shape, type, quantization"),
])
d.zoom(f, 5, "The parameters member", [
    P(2, "header", "header"),
    P(3, "index", "per-graph lists", "tensor name"),
    P(6, "data", "tensor bytes"),
])
d.closing("A node names its input and output tensors; the parameters member supplies the bytes for tensors that are constants.")
d.save()
