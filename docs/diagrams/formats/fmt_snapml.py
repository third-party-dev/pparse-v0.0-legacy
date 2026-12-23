"""Snap Lens Studio SnapML layout. Source: docs/formats/FORMAT-snapml.md (File map, Structures)."""

from layout import Layout, P

d = Layout(
    "snapml",
    "SnapML model (.dnn)",
    "One protobuf message: version and input settings, then one entry per node, each with its layer settings and weights.",
    facts=["No signature: protobuf from byte 0", "Field names from Netron", "Weights inline in layers"],
)
f = d.file("model.dnn", [
    P(1.6, "header", "version"),
    P(2.4, "meta", "input", "shape, name"),
    P(4, "meta", "node"),
    P(4, "meta", "node"),
    P(2, "more", "more nodes"),
    P(2.4, "meta", "inputs, outputs"),
])
n = d.zoom(f, 2, "One node", [
    P(5, "meta", "layer", "name, type, settings, weights"),
    P(2.4, "meta", "input names"),
    P(2.4, "meta", "output names"),
])
d.zoom(n, 0, "One weight tensor in a layer", [
    P(3, "meta", "dims", "up to 4"),
    P(7, "data", "data", "float values"),
])
d.closing("In the samples, weights are 99% of the bytes; everything else is structure.")
d.save()
