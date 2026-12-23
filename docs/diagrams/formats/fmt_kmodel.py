"""Kendryte kmodel layout. Source: docs/formats/FORMAT-kmodel.md (File map)."""

from layout import Layout, P

d = Layout(
    "kmodel",
    "Kendryte K210/K510 model (.kmodel)",
    "A fixed header, then tables of inputs, outputs and layer headers, then the layer bodies. The exact tables change with the version (3 to 7).",
    facts=["Version number in the header", "Little-endian", "Layer headers give type and body size", "Outline from the source code"],
)
d.file("model.kmodel (version 3)", [
    P(2, "header", "header", "28 bytes"),
    P(2.4, "index", "outputs", "8 bytes each"),
    P(3, "index", "layer headers", "type, body size"),
    P(4, "data", "layer body"),
    P(4, "data", "layer body"),
    P(2, "more", "more bodies"),
])
f = d.file("model.kmodel (version 5)", [
    P(2, "header", "model header"),
    P(2.4, "header", "module header"),
    P(2.4, "index", "memory pools"),
    P(4, "code", "functions", "header, inputs, body"),
    P(4, "data", "sections", "constants, text"),
    P(2, "more", "more modules"),
], note="later versions: modules")
d.closing("In version 3, each layer body starts where the sizes of the bodies before it add up to.")
d.save()
