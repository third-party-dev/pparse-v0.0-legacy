"""7-Zip layout. Source: 7z format documentation; pparse lazy/sevenzip (no FORMAT doc)."""

from layout import Layout, P

d = Layout(
    "sevenzip",
    "7-Zip archive (.7z)",
    "A 32-byte signature header that points to the end, the packed (compressed) streams, then the header describing files and streams.",
    facts=["Starts with 37 7A BC AF 27 1C", "Little-endian", "The directory is at the end", "The header itself may be compressed"],
)
f = d.file("archive.7z", [
    P(1.6, "magic", "7z\\xbc\\xaf'\\x1c"),
    P(1, "header", "version"),
    P(1.4, "header", "CRC"),
    P(2.4, "index", "next header", "offset, size, CRC"),
    P(8, "compressed", "packed streams", "file contents"),
    P(3, "index", "header", "files, streams, folders"),
], ruler=["0", "6", "8", "12", "32", None, None])
d.link(f, 3, f, 5, "offset from byte 32")
d.closing("Small files are often packed together into one stream, so reading one file may decode the files before it.")
d.save()
