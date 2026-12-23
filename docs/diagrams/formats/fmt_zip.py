"""ZIP layout. Source: PKWARE APPNOTE; pparse lazy/zip (no FORMAT doc)."""

from layout import Layout, P

d = Layout(
    "zip",
    "ZIP archive (.zip, and many model formats)",
    "Each member is a local header followed by its data. At the end, a central directory lists every member again with its offset, then a short end record.",
    facts=["Starts with PK\\3\\4", "Little-endian", "Read from the end: the end record points to the directory", "ZIP64 for files over 4 GB"],
)
f = d.file("archive.zip", [
    P(2, "header", "local header", "PK\\3\\4, name"),
    P(4, "compressed", "data", "stored or deflated"),
    P(2, "header", "local header"),
    P(4, "compressed", "data"),
    P(1.6, "more", "more members"),
    P(3, "index", "central directory", "one entry per member"),
    P(1.8, "header", "end record", "PK\\5\\6"),
])
d.link(f, 6, f, 5, "")
d.link(f, 5, f, 0, "offset")
d.zoom(f, 0, "A local header (30 bytes + name + extra)", [
    P(1.6, "magic", "PK\\3\\4"),
    P(2, "header", "version, flags"),
    P(1.6, "header", "method", "0 or 8"),
    P(1.6, "header", "time, date"),
    P(1.6, "header", "CRC-32"),
    P(2.4, "header", "sizes", "packed, unpacked"),
    P(2.4, "meta", "name, extra"),
], ruler=["0", "4", "8", "10", "14", "18", "26", None])
d.closing("pparse uses the directory when it has the end of the file, and walks the local headers from the front when it does not.")
d.save()
