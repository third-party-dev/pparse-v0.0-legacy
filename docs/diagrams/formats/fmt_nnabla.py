"""Sony NNabla layout. Source: docs/formats/FORMAT-nnabla.md (NNP file map, NNB structures)."""

from layout import Layout, P

d = Layout(
    "nnabla",
    "Neural Network Libraries model (.nnp, .nnb)",
    "An .nnp is a zip with a version, the network as protobuf text and the parameters as binary protobuf. An .nnb is a compact binary for small devices.",
    facts=[".nnp: a zip archive", "network.nntxt is protobuf text", ".nnb: native-endian, index then data"],
)
d.file("lenet.nnp", [
    P(1, "index", "entry"),
    P(1.4, "header", "version", "0.1"),
    P(1, "index", "entry"),
    P(4, "meta", "network.nntxt", "layers, as text"),
    P(1, "index", "entry"),
    P(7, "data", "parameter.protobuf", "weights"),
    P(2, "index", "zip directory"),
], ruler=["0", "45", "49", "92", "5,609", "5,657", "86,680", "86,886"])
f = d.file("model.nnb", [
    P(2, "header", "version", "API level"),
    P(3.4, "index", "five tables", "count + index each"),
    P(2, "header", "sizes"),
    P(3, "index", "offsets", "4 bytes each"),
    P(6, "data", "data area", "records, shapes, constants"),
], ruler=["0", "8", "48", "56", None, None], note="for small devices")
d.closing("NNP ruler offsets come from Sony's public LeNet sample. In .nnb, every table entry is a number in the offsets list.")
d.save()
