"""OpenVINO IR layout. Source: docs/formats/FORMAT-openvino.md (File map, Structures)."""

from layout import Layout, P

d = Layout(
    "openvino",
    "OpenVINO IR (.xml + .bin)",
    "The .xml lists layers and the edges between them; constant layers give an offset and size into the .bin, which is just the weights back to back.",
    facts=[".xml is the index", ".bin has no header", "Constants aligned to their element size", "Compiled blobs also exist"],
)
x = d.file("model.xml", [
    P(1.6, "header", "<net>", "name, version"),
    P(3, "meta", "<layer> Parameter", "input"),
    P(3, "index", "<layer> Const", "offset, size"),
    P(3, "meta", "<layer> Convolution"),
    P(2, "more", "more layers"),
    P(2.4, "meta", "<edges>", "from, to"),
], note="text")
b = d.file("model.bin", [
    P(4, "data", "const 1"),
    P(0.8, "pad", "pad"),
    P(5, "data", "const 2"),
    P(3, "data", "const 3"),
    P(2, "more", "more"),
], note="weights only")
d.link(x, 2, b, 2, "offset, size")
d.closing("The .bin cannot be read alone: the Const layers in the .xml give each weight's type, shape, offset and size.")
d.save()
