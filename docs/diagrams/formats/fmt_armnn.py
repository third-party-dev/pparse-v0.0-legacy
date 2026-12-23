"""Arm NN serialized model layout. Source: docs/formats/FORMAT-armnn.md (File map, Structures)."""

from layout import Layout, P

d = Layout(
    "armnn",
    "Arm NN model (.armnn)",
    "A FlatBuffer: a pointer to the root table, the 4 letters ARMN, then tables reached by offsets.",
    facts=["Identifier ARMN at byte 4", "Little-endian", "Found by following offsets", "Outline from the schema, not yet seen on a sample"],
)
f = d.file("model.armnn", [
    P(1.6, "index", "root offset", "4 bytes"),
    P(1.4, "magic", "ARMN", "4 bytes"),
    P(10, "meta", "graph tables", "layers, inputs, outputs, versions"),
], ruler=["0", "4", "8", None])
g = d.zoom(f, 2, "The serialized graph", [
    P(5, "meta", "layers", "one table per layer"),
    P(2, "meta", "input ids"),
    P(2, "meta", "output ids"),
    P(2.6, "meta", "feature versions"),
])
d.zoom(g, 0, "One layer", [
    P(2.4, "meta", "layer kind", "1 of 73"),
    P(2, "meta", "name"),
    P(3, "index", "input slots", "source layer, slot"),
    P(3, "meta", "output slots", "shape, type, scale"),
    P(3.4, "data", "constant tensors", "weights inline"),
])
d.closing("Each input slot names the layer and output it is connected to, which gives the graph's edges.")
d.save()
