"""Microsoft CNTK layout. Source: docs/formats/FORMAT-cntk.md (File map, Structures)."""

from layout import Layout, P

d = Layout(
    "cntk",
    "CNTK model (.model, .dnn)",
    "Version 2 is a protobuf Dictionary, optionally wrapped with a length and followed by raw tensor values. Version 1 is a sequence of tagged blocks.",
    facts=["v2: protobuf Dictionary", "v2 'ktnc' variant: weights after the protobuf", "v1: UTF-16 text markers like BCN", "Outline from the source code"],
)
f = d.file("model.cntk (v2, ktnc variant)", [
    P(1.6, "magic", "magic", "u32"),
    P(1.6, "header", "length", "u32"),
    P(6, "meta", "Dictionary", "functions, variables"),
    P(6, "data", "tensor values", "in the order they are named"),
], ruler=["0", "4", "8", None, None])
d.file("model.dnn (v1)", [
    P(1.4, "magic", "BCN"),
    P(2, "header", "version"),
    P(2, "header", "node count"),
    P(5, "meta", "node list", "precision, op, name, values"),
    P(3, "meta", "relations", "inputs per node"),
    P(2, "meta", "roots", "outputs, criteria"),
], note="the older layout")
d.closing("Version 1 matrices are a small header (rows, columns, element size) followed by the values.")
d.save()
