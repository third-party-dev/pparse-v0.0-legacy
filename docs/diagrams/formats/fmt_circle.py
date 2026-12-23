"""Samsung ONE Circle layout. Source: docs/formats/FORMAT-circle.md (File map, Structures)."""

from layout import Layout, P

d = Layout(
    "circle",
    "Circle model (.circle)",
    "A FlatBuffer close to TensorFlow Lite: a root pointer, the 4 letters CIR0, then tables and buffers in any order, often with small zero gaps.",
    facts=["Identifier CIR0 at byte 4", "Little-endian", "Found by following offsets", "Large buffers may sit after the FlatBuffer"],
)
f = d.file("model.circle", [
    P(1.6, "index", "root offset", "4 bytes"),
    P(1.4, "magic", "CIR0", "4 bytes"),
    P(0.8, "pad", "pad"),
    P(3, "meta", "tables", "model, buffers"),
    P(1.6, "data", "buffer", "bias"),
    P(0.8, "pad", "pad"),
    P(1.6, "data", "buffer", "weights"),
    P(4, "meta", "tables, strings", "subgraphs, tensors, ops"),
    P(2.6, "data", "external buffers", "optional"),
], ruler=["0", "4", "8", None, None, None, None, None, None, None])
d.zoom(f, 3, "The model table", [
    P(1.6, "meta", "version"),
    P(2.4, "meta", "operator codes"),
    P(3, "meta", "subgraphs", "tensors, operators"),
    P(3, "index", "buffers", "inline, or offset + length"),
    P(2.4, "meta", "signatures, metadata"),
])
d.closing("The order of tables and buffers is chosen by the writer; pparse reaches each one through its offset and names the gaps as padding.")
d.save()
