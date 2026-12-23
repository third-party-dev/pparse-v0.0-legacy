"""BigDL model layout. Source: docs/formats/FORMAT-bigdl.md (File map, Structures)."""

from layout import Layout, P

d = Layout(
    "bigdl",
    "BigDL model (.model, .bigdl)",
    "One protobuf message: the sub-modules come first, then the module type and settings, with one large entry holding all weights.",
    facts=["No signature: protobuf from byte 0", "Weights in attr[\"global_storage\"]", "No padding anywhere", "Each module names its neighbors"],
)
f = d.file("lenet.model", [
    P(3, "meta", "sub-modules", "12 layers"),
    P(1.4, "meta", "type", "StaticGraph"),
    P(1.6, "meta", "settings", "16 entries"),
    P(10, "data", "global_storage", "all weights, 95% of the file"),
    P(2.4, "meta", "version, id", "0.5.0"),
], ruler=["0", "3,432", "3,474", "4,231", "91,815", "91,850"])
d.zoom(f, 0, "One sub-module", [
    P(2, "meta", "name"),
    P(2.4, "meta", "module type", "e.g. Linear"),
    P(2.6, "meta", "pre / next", "neighbor names"),
    P(3, "meta", "settings", "sizes, init method"),
    P(3, "index", "weight, bias", "tensor ids"),
])
d.closing("Offsets on the ruler are from the bigdl_lenet sample (91,850 bytes). Tensors refer to storages in global_storage by id.")
d.save()
