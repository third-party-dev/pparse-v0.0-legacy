"""NVIDIA UFF layout. Source: docs/formats/FORMAT-uff.md (File map, Structures)."""

from layout import Layout, P

d = Layout(
    "uff",
    "NVIDIA UFF model (.uff)",
    "One protobuf message: versions, descriptors of the operation sets used, the graphs (nodes with fields), and named blobs of referenced data.",
    facts=["No signature: protobuf from byte 0", "Nodes refer to data by name", "Deprecated by NVIDIA"],
)
f = d.file("model.uff", [
    P(1.6, "header", "versions"),
    P(2.6, "meta", "descriptors", "op sets"),
    P(5, "meta", "graphs", "nodes"),
    P(6, "data", "referenced data", "named blobs"),
])
d.zoom(f, 2, "One node", [
    P(1.6, "meta", "id"),
    P(2.4, "meta", "inputs"),
    P(2.4, "meta", "operation", "Conv, ..."),
    P(4, "meta", "fields", "key → value or ref"),
])
d.link(f, 2, f, 3, "ref by name")
d.save()
