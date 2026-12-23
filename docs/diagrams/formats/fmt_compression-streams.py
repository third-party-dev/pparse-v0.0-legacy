"""Bare compression streams layout. Source: docs/formats/FORMAT-compression-streams.md."""

from layout import Layout, P

d = Layout(
    "compression-streams",
    "Bare compression streams (.z, .lzma, .lz4)",
    "Three wrappers around compressed bytes: a few header bytes, the compressed data, and sometimes a checksum at the end.",
    facts=["zlib: 2-byte header, no magic", "lzma-alone: 13-byte header, no magic", "lz4 frame: magic 04 22 4D 18"],
)
d.file("data.z (zlib)", [
    P(1.4, "header", "CMF, FLG", "2 bytes"),
    P(10, "compressed", "deflate data"),
    P(1.6, "header", "Adler-32", "4 bytes"),
])
d.file("data.lzma (lzma-alone)", [
    P(1.6, "header", "properties", "1 byte"),
    P(1.8, "header", "dictionary", "4 bytes"),
    P(2, "header", "size", "8 bytes, or unknown"),
    P(9, "compressed", "LZMA data"),
], ruler=["0", "1", "5", "13", None])
f = d.file("data.lz4 (lz4 frame)", [
    P(1.6, "magic", "04 22 4D 18"),
    P(2, "header", "descriptor", "flags, sizes"),
    P(3, "compressed", "block"),
    P(3, "compressed", "block"),
    P(1.6, "more", "more blocks"),
    P(1.3, "pad", "end", "0000"),
    P(1.6, "header", "checksum", "optional"),
])
d.zoom(f, 2, "One lz4 block", [
    P(2, "header", "size", "4 bytes"),
    P(8, "compressed", "compressed bytes", "or stored as-is"),
])
d.closing("pparse decodes the data on demand and keeps bookmarks, so a part in the middle can be read without decoding everything again.")
d.save()
