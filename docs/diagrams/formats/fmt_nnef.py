"""Khronos NNEF layout. Source: docs/formats/FORMAT-nnef.md (File map, Structures)."""

from layout import Layout, P

d = Layout(
    "nnef",
    "NNEF model (graph.nnef + one .dat per tensor)",
    "A folder: the graph is a text file, and every weight tensor is its own small binary file with a 128-byte header.",
    facts=["A folder of files", ".dat starts with 4E EF", "Little-endian", "graph.nnef is text"],
)
d.file("model/", [
    P(4, "meta", "graph.nnef", "operations, as text"),
    P(2.6, "meta", "graph.quant", "optional"),
    P(3, "data", "conv1/filter.dat"),
    P(3, "data", "conv1/bias.dat"),
    P(2, "more", "more tensors"),
], note="folder contents")
f = d.file("conv1/filter.dat", [
    P(1.2, "magic", "4E EF"),
    P(1.2, "header", "version"),
    P(1.6, "header", "data length"),
    P(1.2, "header", "rank"),
    P(2.4, "header", "extents", "8 × 4 bytes"),
    P(1.8, "header", "bits, type"),
    P(2.4, "pad", "reserved", "zeros"),
    P(6, "data", "values"),
], ruler=["0", "2", "4", "8", "12", "44", "52", "128", None])
d.closing("The graph names each variable with a label, and the label is the path of its .dat file.")
d.save()
