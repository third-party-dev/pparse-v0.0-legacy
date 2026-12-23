"""tar layout. Source: POSIX ustar; pparse lazy/tar (no FORMAT doc)."""

from layout import Layout, P

d = Layout(
    "tar",
    "tar archive (.tar)",
    "512-byte blocks: a header block for each member, then its data rounded up to whole blocks. Two empty blocks end the archive.",
    facts=["ustar at byte 257 of each header", "Sizes written as octal text", "Everything in 512-byte blocks", "No index"],
)
f = d.file("weights.tar", [
    P(2, "header", "header", "512 bytes"),
    P(4, "data", "member data"),
    P(1, "pad", "pad", "to 512"),
    P(2, "header", "header"),
    P(3, "data", "member data"),
    P(1, "pad", "pad"),
    P(1.6, "more", "more members"),
    P(2, "pad", "end", "2 zero blocks"),
])
d.zoom(f, 0, "A header block", [
    P(3, "meta", "name", "100 bytes"),
    P(2, "header", "mode, owner"),
    P(1.6, "header", "size", "octal"),
    P(1.6, "header", "time"),
    P(1.4, "header", "checksum"),
    P(1, "header", "type"),
    P(2, "meta", "link name"),
    P(1.4, "magic", "ustar"),
    P(2.6, "meta", "owner names, prefix"),
], ruler=["0", "100", "124", "136", "148", "156", None, "257", "263", "512"])
d.closing("The next header starts after the data rounded up to 512 bytes, so the archive can be walked from the front.")
d.save()
