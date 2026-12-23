"""TensorFlow sorted-string table layout. Source: docs/formats/FORMAT-tf-table.md (File map, Structures)."""

from layout import Layout, P

d = Layout(
    "tf-table",
    "TensorFlow / LevelDB sorted-string table (.index)",
    "Blocks of sorted key-value entries, an index block that says where each data block is, and a 48-byte footer at the very end.",
    facts=["Read from the end: footer last", "Footer ends with a magic number", "Each block: entries, codec byte, CRC32C", "Keys share prefixes with the previous key"],
)
f = d.file("variables.index", [
    P(4, "data", "data block", "sorted entries"),
    P(4, "data", "data block"),
    P(2, "index", "filter", "optional"),
    P(2, "index", "metaindex"),
    P(2.4, "index", "index", "last key → block"),
    P(2.6, "header", "footer", "48 bytes"),
])
d.link(f, 5, f, 4, "")
d.link(f, 4, f, 0, "offset, length")
d.zoom(f, 0, "One data block", [
    P(3, "meta", "entry", "shared, new, value length"),
    P(3, "meta", "entry"),
    P(1.6, "more", "more"),
    P(2.4, "index", "restart points"),
    P(1.4, "header", "codec"),
    P(1.4, "header", "CRC"),
])
d.closing("TensorFlow checkpoints use this table as variables.index: the key is a variable's name and the value says where its bytes are.")
d.save()
