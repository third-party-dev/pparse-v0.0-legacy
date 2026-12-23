"""Apache MXNet layout. Source: docs/formats/FORMAT-mxnet.md (File map, Structures)."""

from layout import Layout, P

d = Layout(
    "mxnet",
    "MXNet model (-symbol.json + .params)",
    "The graph is a JSON file of nodes; the .params file is a header, one record per array, then the list of array names.",
    facts=[".params starts with 0x112", "Little-endian", "Names are stored after the arrays", "Names start with arg: or aux:"],
)
d.file("model-symbol.json", [
    P(7, "meta", "nodes", "op, name, inputs"),
    P(2.4, "meta", "arg_nodes"),
    P(2.4, "meta", "heads", "outputs"),
], note="JSON text")
f = d.file("model-0000.params", [
    P(1.6, "magic", "0x112", "8 bytes"),
    P(1.2, "pad", "0", "8 bytes"),
    P(1.6, "header", "count N", "8 bytes"),
    P(3, "data", "array 1"),
    P(3, "data", "array 2"),
    P(2, "more", "more arrays"),
    P(3, "meta", "names", "count, then N names"),
], ruler=["0", "8", "16", "24", "812", None, None, None])
d.zoom(f, 3, "One array record (older layout)", [
    P(1.6, "header", "ndim", "4 bytes"),
    P(2, "header", "dims", "4 bytes each"),
    P(2.4, "header", "device", "type, id"),
    P(1.6, "header", "dtype"),
    P(5, "data", "values", "dims × item size"),
], ruler=["24", "28", "32", "40", "44", "812"])
d.closing("The arrays come before the names: the first name belongs to the first array. Ruler offsets come from a SqueezeNet sample.")
d.save()
