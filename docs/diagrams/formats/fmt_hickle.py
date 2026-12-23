"""hickle layout. Source: docs/formats/FORMAT-hickle.md."""

from layout import Layout, P

d = Layout(
    "hickle",
    "hickle file (.hkl)",
    "An HDF5 file written by the Python hickle library: groups and datasets mirror the Python objects, with attributes recording their types.",
    facts=["An HDF5 file (\\x89HDF signature)", "Python types stored as attributes", "Arrays stored as datasets"],
)
f = d.file("data.hkl", [
    P(2.2, "header", "superblock"),
    P(2.4, "meta", "root group", "hickle version"),
    P(2, "index", "B-trees, heaps", "names"),
    P(3, "meta", "data_0", "group: a dict"),
    P(3, "data", "dataset", "a NumPy array"),
    P(2, "more", "more objects"),
])
d.zoom(f, 3, "One object, as hickle writes it", [
    P(3, "meta", "type attribute", "e.g. dict, list, ndarray"),
    P(3, "meta", "base_type", "how to rebuild it"),
    P(5, "data", "children or values"),
])
d.closing("pparse reads the file with its HDF5 parser; the hickle attributes say which Python object each group stands for.")
d.save()
