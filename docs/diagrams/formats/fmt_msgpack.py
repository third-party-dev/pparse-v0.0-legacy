"""MessagePack layout. Source: docs/formats/FORMAT-msgpack.md (File map, Structures)."""

from layout import Layout, P

d = Layout(
    "msgpack",
    "MessagePack (.msgpack)",
    "Usually one value. The first byte of every value says its type, and often its size; maps and arrays are followed by their items.",
    facts=["No signature, no index", "Big-endian lengths", "Every byte belongs to one value", "Extensions carry custom types"],
)
f = d.file("data.msgpack", [
    P(1.4, "header", "83", "map of 3"),
    P(2.4, "meta", "key", "a9 'embedding'"),
    P(5, "data", "value", "c6 + 4-byte length + bytes"),
    P(2.4, "meta", "key"),
    P(2.4, "meta", "value"),
    P(2, "more", "one more pair"),
])
d.zoom(f, 2, "A value with a length", [
    P(1.6, "header", "type byte", "c6 = bin 32"),
    P(2, "header", "length", "4 bytes"),
    P(7, "data", "bytes"),
])
d.closing("Small numbers and short strings fit in the type byte itself; larger ones add a 1-, 2-, 4- or 8-byte length.")
d.save()
