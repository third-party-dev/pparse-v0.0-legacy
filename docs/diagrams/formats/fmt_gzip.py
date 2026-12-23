"""gzip layout. Source: RFC 1952; pparse lazy/gzip (no FORMAT doc)."""

from layout import Layout, P

d = Layout(
    "gzip",
    "gzip file (.gz)",
    "A 10-byte header with optional extras such as the original name, the deflate-compressed data, then a CRC-32 and the original size.",
    facts=["Starts with 1F 8B", "Little-endian", "Several members may follow each other", "Size is modulo 4 GB"],
)
f = d.file("model.pt.gz", [
    P(1.2, "magic", "1F 8B"),
    P(2.4, "header", "method, flags", "time, OS"),
    P(2.4, "meta", "name", "optional"),
    P(10, "compressed", "deflate data", "decoded on demand"),
    P(1.6, "header", "CRC-32"),
    P(1.6, "header", "size"),
], ruler=["0", "2", "10", None, None, "-8", "-4", "end"])
d.closing("pparse decodes the data lazily, with bookmarks, and then opens what it holds (here a PyTorch file) with the matching parser.")
d.save()
