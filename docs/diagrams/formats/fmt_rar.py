"""RAR layout. Source: RAR 5.0 archive format; pparse lazy/rar (no FORMAT doc)."""

from layout import Layout, P

d = Layout(
    "rar",
    "RAR archive (.rar)",
    "An 8-byte signature, then blocks: the archive header, a file header followed by its data for each member, and an end-of-archive block.",
    facts=["Signature Rar!\\x1a\\x07\\x01\\x00 (RAR 5)", "Each block: CRC, size, type, flags", "Data is compressed with RAR's own method"],
)
f = d.file("archive.rar", [
    P(2, "magic", "Rar!", "8 bytes"),
    P(2.4, "header", "main header", "archive flags"),
    P(2.4, "header", "file header", "name, sizes"),
    P(4, "compressed", "file data"),
    P(2.4, "header", "file header"),
    P(3, "compressed", "file data"),
    P(1.6, "more", "more files"),
    P(1.6, "header", "end block"),
])
d.zoom(f, 2, "A block header", [
    P(1.6, "header", "CRC-32"),
    P(1.8, "header", "header size", "varint"),
    P(1.6, "header", "type", "2 = file"),
    P(1.6, "header", "flags"),
    P(2, "header", "data size", "varint"),
    P(3, "meta", "fields", "name, time, attributes"),
])
d.closing("pparse lists members from the headers; the compressed data is kept as raw bytes.")
d.save()
