"""FlexBuffers layout. Source: docs/formats/FORMAT-flexbuffers.md (File map, Structures)."""

from layout import Layout, P

d = Layout(
    "flexbuffers",
    "FlexBuffers value (schema-less FlatBuffers)",
    "Read from the end: the last bytes say where the root value is. Children are written before their parents, and parents point backwards to them.",
    facts=["No signature", "Little-endian", "Root described by the last 2+ bytes", "Often found inside TFLite custom options"],
)
f = d.file('{"a": 1, "b": [1, 2, 3], "s": "hi"}', [
    P(1.4, "meta", "key a"),
    P(1.4, "meta", "key b"),
    P(3, "data", "[1, 2, 3]", "size, items, types"),
    P(1.4, "meta", "key s"),
    P(2, "data", '"hi"', "size, bytes"),
    P(2.4, "index", "keys list", "3 offsets"),
    P(3.6, "index", "map", "values and types"),
    P(2.2, "header", "root", "offset, type, width"),
], ruler=["0", "2", "4", "11", "13", "17", "21", "30", "33"])
d.link(f, 7, f, 6, "")
d.link(f, 6, f, 2, "points back")
d.closing("The ruler shows every byte of this 33-byte example. pparse starts at the last byte and follows the offsets backwards.")
d.save()
