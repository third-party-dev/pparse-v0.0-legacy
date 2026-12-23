"""FlatBuffers layout. Source: FlatBuffers internals; pparse lazy/flatbuffers (no FORMAT doc)."""

from layout import Layout, P

d = Layout(
    "flatbuffers",
    "FlatBuffers buffer (TFLite, Circle, MNN, ...)",
    "Read without unpacking: the first 4 bytes point to the root table, and every table finds its fields through a small vtable of offsets.",
    facts=["Root offset at byte 0", "Optional 4-letter identifier at byte 4", "Little-endian", "A schema gives field meanings"],
)
f = d.file("model.bin", [
    P(1.6, "index", "root offset"),
    P(1.6, "magic", "identifier"),
    P(2, "index", "vtable"),
    P(3, "meta", "root table"),
    P(2.4, "meta", "strings"),
    P(4, "data", "vectors", "e.g. weights"),
    P(2, "more", "more tables"),
], ruler=["0", "4", "8", None, None, None, None, None])
d.link(f, 0, f, 3, "")
d.link(f, 3, f, 2, "")
d.zoom(f, 2, "A vtable", [
    P(2, "header", "vtable size", "2 bytes"),
    P(2, "header", "table size", "2 bytes"),
    P(2, "index", "field 0", "offset"),
    P(2, "index", "field 1", "offset"),
    P(2, "more", "more fields"),
])
d.closing("A field offset of 0 means 'not stored': the schema's default value applies.")
d.save()
