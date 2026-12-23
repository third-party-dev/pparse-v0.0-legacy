"""Kalray KaNN layout. Source: docs/formats/FORMAT-kann.md (File map, Structures)."""

from layout import Layout, P

d = Layout(
    "kann",
    "Kalray KaNN model",
    "A FlatBuffer with the identifier KaNN: graphs of nodes and arcs, where every attribute and parameter is a typed Data value.",
    facts=["Identifier KaNN at byte 4", "Little-endian", "Found by following offsets", "Outline from the schema"],
)
f = d.file("model.kann", [
    P(1.6, "index", "root offset"),
    P(1.4, "magic", "KaNN"),
    P(10, "meta", "graph tables", "arcs, nodes, inputs, outputs"),
], ruler=["0", "4", "8", None])
d.zoom(f, 2, "One node", [
    P(2, "meta", "name, type"),
    P(2.6, "meta", "inputs, outputs", "names"),
    P(2.4, "meta", "attributes"),
    P(3, "data", "params", "shape, value, scale"),
])
d.closing("Parameters carry their quantization scale and zero point next to the values.")
d.save()
