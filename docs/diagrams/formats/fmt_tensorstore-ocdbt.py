"""TensorStore OCDBT layout. Source: docs/formats/FORMAT-tensorstore-ocdbt.md (File map, Structures)."""

from layout import Layout, P

d = Layout(
    "tensorstore-ocdbt",
    "TensorStore OCDBT database (Orbax checkpoints)",
    "A key-value store in files: a manifest points to the latest version's root, whose B+tree nodes point to the values in data files.",
    facts=["Each file part: magic, length, body, CRC32C", "Body may be Zstandard-compressed", "Columns of numbers use varints", "Values inline or in data files"],
)
d.file("manifest.ocdbt", [
    P(2.2, "header", "envelope header", "14 bytes"),
    P(2.4, "meta", "config", "UUID, settings"),
    P(3, "index", "file table"),
    P(3, "index", "versions", "root file, offset, length"),
    P(1.4, "header", "CRC"),
], ruler=["0", "14", "38", None, "130", "134"])
f = d.file("d/<data file>", [
    P(4, "data", "values", "stored indirectly"),
    P(2.2, "header", "envelope header"),
    P(4, "index", "B+tree node", "keys, value places"),
    P(1.4, "header", "CRC"),
], ruler=["0", "64", "78", "151", "155"])
d.zoom(f, 2, "A B+tree leaf (stored as columns)", [
    P(2.4, "index", "key lengths", "shared prefix + suffix"),
    P(2.4, "meta", "key bytes"),
    P(2, "index", "value kinds", "inline or indirect"),
    P(2.6, "index", "file id, offset", "for indirect values"),
    P(2, "data", "inline bytes"),
])
d.closing("Ruler offsets come from a small raw specimen. Keys are rebuilt from the previous key's prefix plus a new suffix.")
d.save()
