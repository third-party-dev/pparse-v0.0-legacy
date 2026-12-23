"""Apache TVM layout. Source: docs/formats/FORMAT-tvm.md (Structures)."""

from layout import Layout, P

d = Layout(
    "tvm",
    "Apache TVM compiled model (graph JSON + params + library)",
    "Three parts: a JSON graph, a params file with the weights, and a compiled library. The params file: a magic number, the names, then one array per name.",
    facts=["Params magic F7E58D4F05049CB7", "Little-endian", "Names come before the arrays", "Library is a native .so"],
)
f = d.file("model.params", [
    P(2, "magic", "magic", "8 bytes"),
    P(1.4, "pad", "reserved"),
    P(3, "meta", "names", "count, then strings"),
    P(1.4, "header", "count"),
    P(3, "data", "array 1"),
    P(3, "data", "array 2"),
    P(2, "more", "more arrays"),
], ruler=["0", "8", "16", None, None, None, None, None])
d.zoom(f, 4, "One array record", [
    P(2, "magic", "magic", "8 bytes"),
    P(1.4, "pad", "reserved"),
    P(2, "header", "device", "CPU"),
    P(1.4, "header", "ndim"),
    P(2, "header", "type", "code, bits, lanes"),
    P(1.6, "header", "shape"),
    P(1.6, "header", "size"),
    P(4, "data", "values"),
])
d.closing("The first name belongs to the first array. Layout from the TVM source code; not yet checked against a sample.")
d.save()
