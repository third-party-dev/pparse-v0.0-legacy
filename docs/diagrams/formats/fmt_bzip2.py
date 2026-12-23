"""bzip2 layout. Source: bzip2 file format; pparse lazy/bzip2 (no FORMAT doc)."""

from layout import Layout, P

d = Layout(
    "bzip2",
    "bzip2 file (.bz2)",
    "BZh and a block-size digit, then compressed blocks that each start with a 48-bit marker, then an end marker and a checksum.",
    facts=["Starts with BZh1 to BZh9", "Block markers are bit-aligned", "Blocks of up to 900 kB each"],
)
d.file("data.bz2", [
    P(1.4, "magic", "BZh9"),
    P(4, "compressed", "block", "314159265359"),
    P(4, "compressed", "block"),
    P(2, "more", "more blocks"),
    P(2.4, "header", "end", "177245385090 + CRC"),
], ruler=["0", "4", None, None, None, None])
d.closing("Markers are not on byte boundaries, so a block is found by scanning bits; each block can be decoded on its own.")
d.save()
