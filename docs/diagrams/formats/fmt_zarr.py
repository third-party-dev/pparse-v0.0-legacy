"""Zarr layout. Source: docs/formats/FORMAT-zarr.md (File map, Structures)."""

from layout import Layout, P

d = Layout(
    "zarr",
    "Zarr array store (folder or zip)",
    "A store of named values: a JSON description of the array, then one value per chunk of the array, named by the chunk's position.",
    facts=["Keys map to values (files)", "Metadata is JSON", "Chunks may be compressed", "Versions 1, 2 and 3"],
)
d.file("weights.zarr/ (version 3)", [
    P(3, "meta", "zarr.json", "shape, chunks, type, codecs"),
    P(3, "compressed", "c/0/0", "chunk (0, 0)"),
    P(3, "compressed", "c/0/1", "chunk (0, 1)"),
    P(3, "compressed", "c/1/0"),
    P(2, "more", "more chunks"),
], note="store contents")
f = d.file("c/0/0 (a sharded chunk)", [
    P(3, "data", "inner chunk"),
    P(3, "data", "inner chunk"),
    P(2, "more", "more"),
    P(3, "index", "shard index", "offset, size each"),
])
d.closing("Chunk (i, j) covers rows from i × chunk height and columns from j × chunk width; missing chunks take the fill value.")
d.save()
