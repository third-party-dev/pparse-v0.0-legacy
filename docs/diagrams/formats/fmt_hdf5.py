"""HDF5 layout. Source: docs/formats/FORMAT-hdf5.md (File map, Structures)."""

from layout import Layout, P

d = Layout(
    "hdf5",
    "HDF5 file (.h5, .hdf5)",
    "A superblock near the start points to the root group; everything else is found by following addresses, in no fixed order.",
    facts=["Signature \\x89HDF\\r\\n\\x1a\\n", "Little-endian", "8-byte addresses in practice", "Gaps of free space are normal"],
)
f = d.file("weights.h5", [
    P(1.6, "opaque", "user block", "optional"),
    P(2.2, "header", "superblock", "root address"),
    P(2.4, "meta", "root group", "object header"),
    P(1.8, "index", "B-tree, heap", "names"),
    P(3, "data", "dataset values"),
    P(1, "pad", "gap"),
    P(2.2, "meta", "object header", "a dataset"),
    P(3, "data", "dataset values"),
    P(1.6, "more", "more objects"),
])
d.link(f, 1, f, 2, "address")
d.link(f, 2, f, 3, "")
d.zoom(f, 6, "An object header is a list of messages", [
    P(2, "meta", "dataspace", "shape"),
    P(2, "meta", "datatype", "e.g. float32"),
    P(2.4, "index", "data layout", "address, size"),
    P(2.2, "meta", "filters", "e.g. gzip"),
    P(2, "meta", "attributes"),
])
d.closing("A group lists its children by name; each child's object header says where its values are and how they are stored.")
d.save()
