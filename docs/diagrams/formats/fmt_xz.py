"""xz layout. Source: .xz file format spec; pparse lazy/xz (no FORMAT doc)."""

from layout import Layout, P

d = Layout(
    "xz",
    "xz file (.xz)",
    "A 12-byte stream header, compressed blocks, an index listing each block's size, and a 12-byte footer that ends with YZ.",
    facts=["Starts with FD 37 7A 58 5A 00", "Ends with YZ", "Index allows jumping to a block", "Usually LZMA2 inside"],
)
f = d.file("data.xz", [
    P(2.4, "header", "stream header", "magic, flags, CRC"),
    P(4, "compressed", "block"),
    P(4, "compressed", "block"),
    P(1.6, "more", "more blocks"),
    P(2.4, "index", "index", "block sizes"),
    P(2.4, "header", "stream footer", "CRC, size, YZ"),
], ruler=["0", "12", None, None, None, None, "end"])
d.link(f, 5, f, 4, "backward size")
d.closing("Reading the footer first gives the index; the index gives every block's position. Old .lzma files are handled with the bare streams.")
d.save()
