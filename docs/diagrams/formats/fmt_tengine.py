"""OPEN AI LAB Tengine layout. Source: docs/formats/FORMAT-tengine.md (File map, Structures)."""

from layout import Layout, P

d = Layout(
    "tengine",
    "Tengine model (.tmfile)",
    "A tiny header pointing to the root; every other part (subgraphs, nodes, tensors, buffers, strings) is a C struct found by its offset.",
    facts=["No signature: starts with a version", "Little-endian", "Every reference is a 4-byte offset", "Outline from the source code"],
)
f = d.file("model.tmfile", [
    P(1.8, "header", "header", "version, root"),
    P(2, "meta", "model", "root"),
    P(3, "meta", "subgraph", "lists of offsets"),
    P(3, "meta", "nodes, operators"),
    P(3, "meta", "tensors"),
    P(4, "data", "buffers", "weights"),
    P(2, "meta", "strings"),
])
d.link(f, 0, f, 1, "root")
d.link(f, 1, f, 2, "")
d.zoom(f, 4, "One tensor", [
    P(1.6, "header", "id"),
    P(2, "index", "buffer id"),
    P(2, "index", "dims", "offset"),
    P(2, "index", "name", "offset"),
    P(2.4, "index", "quantization", "offset"),
    P(2.4, "header", "layout, type"),
])
d.closing("Offsets count from the start of the file; the writer orders parts as shown, but a reader only follows offsets.")
d.save()
