"""oneDNN graph dump layout. Source: docs/formats/FORMAT-onednn.md (File map, Structures)."""

from layout import Layout, P

d = Layout(
    "onednn",
    "oneDNN graph dump (.json)",
    "A single JSON document: a few settings, the graph's input and output ports, then the list of operations.",
    facts=["Plain JSON", "No weights", "Tensors connect ops by id"],
)
f = d.file("graph.json", [
    P(2, "meta", "version"),
    P(2.4, "meta", "engine_kind", "cpu or gpu"),
    P(2.4, "meta", "fpmath_mode"),
    P(2.6, "meta", "ports", "input, output ids"),
    P(7, "meta", "graph", "list of ops"),
])
d.zoom(f, 4, "One op", [
    P(1.4, "meta", "id"),
    P(2, "meta", "name"),
    P(2, "meta", "kind", "AvgPool"),
    P(2.4, "meta", "attrs", "type, value"),
    P(4, "meta", "inputs, outputs", "tensor id, type, shape"),
])
d.closing("Two ops are connected when one's output and the other's input carry the same tensor id.")
d.save()
