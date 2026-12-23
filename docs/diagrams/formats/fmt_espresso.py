"""Apple Espresso layout. Source: docs/formats/FORMAT-espresso.md (File map, Structures)."""

from layout import Layout, P

d = Layout(
    "espresso",
    "Apple Espresso model (.espresso.net, .shape, .weights)",
    "Three files: the network and the shapes are JSON text; the weights file is a count, a table of blob sizes, then the blobs back to back.",
    facts=["Found inside compiled Core ML models", ".net and .shape are JSON", ".weights is little-endian", "Layers refer to blobs by number"],
)
d.file("model.espresso.net", [
    P(2, "meta", "storage", "weights file"),
    P(1.6, "meta", "format version"),
    P(7, "meta", "layers", "type, name, top, bottom, blob ids"),
    P(2, "meta", "properties"),
], note="JSON text")
f = d.file("model.espresso.weights", [
    P(1.6, "header", "count N", "8 bytes"),
    P(3, "index", "blob table", "N × (key, size)"),
    P(3, "data", "blob 1"),
    P(3, "data", "blob 2"),
    P(2, "more", "more blobs"),
], ruler=["0", "8", "8 + 16N", None, None, None])
d.zoom(f, 1, "One row of the blob table (16 bytes)", [
    P(5, "index", "key", "blob number, 8 bytes"),
    P(5, "index", "size", "bytes, 8 bytes"),
])
d.closing("Blobs follow in table order with no gaps, so each blob's position is the sum of the sizes before it.")
d.save()
