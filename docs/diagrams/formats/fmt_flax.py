"""Flax msgpack checkpoint layout. Source: docs/formats/FORMAT-flax.md (File map, Structures)."""

from layout import Layout, P

d = Layout(
    "flax",
    "Flax checkpoint (flax_model.msgpack)",
    "One MessagePack value: nested maps of names, with each array stored as an extension holding its shape, type and raw bytes.",
    facts=["No signature: MessagePack from byte 0", "No index: walked from the start", "Lengths are big-endian", "Array bytes are little-endian"],
)
f = d.file("flax_model.msgpack", [
    P(1.6, "meta", "map", "3 entries"),
    P(2, "meta", "key", "embeddings"),
    P(1.6, "meta", "map"),
    P(2.4, "meta", "key", "word_embeddings"),
    P(7, "data", "array", "extension type 1"),
    P(2, "more", "more keys"),
], ruler=["0", "1", "12", "13", "40", None, None])
d.zoom(f, 4, "One array (an extension of type 1)", [
    P(1.8, "header", "ext header", "6 bytes"),
    P(2.4, "meta", "shape", "[30522, 128]"),
    P(2, "meta", "dtype", "'float32'"),
    P(1.6, "header", "bin length"),
    P(7, "data", "raw values", "C order"),
])
d.closing("Every value states its own length, so pparse can step over a large array without reading it. Ruler offsets come from a tiny BERT sample.")
d.save()
