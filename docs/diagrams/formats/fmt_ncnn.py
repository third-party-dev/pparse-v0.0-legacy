"""Tencent ncnn layout. Source: docs/formats/FORMAT-ncnn.md (File map, Structures)."""

from layout import Layout, P

d = Layout(
    "ncnn",
    "ncnn model (.param + .bin)",
    "The .param file lists layers (as text or binary); the .bin file holds the weights of each layer that has any, in the same order, with no index.",
    facts=[".param starts with 7767517", "Binary fields are little-endian", "Weights in layer order", "Layer settings decide weight sizes"],
)
d.file("model.param", [
    P(1.6, "magic", "7767517"),
    P(2.4, "header", "counts", "layers, blobs"),
    P(4, "meta", "layer line", "type, name, in, out, settings"),
    P(4, "meta", "layer line"),
    P(2, "more", "more layers"),
], note="text, one layer per line")
f = d.file("model.bin", [
    P(4, "data", "conv1 weights"),
    P(1.6, "data", "bias"),
    P(4, "data", "conv2 weights"),
    P(1.6, "data", "bias"),
    P(2, "more", "more layers"),
], note="weights only")
d.zoom(f, 0, "One weight buffer", [
    P(2.4, "header", "type tag", "4 bytes, some layers"),
    P(8, "data", "values", "float32, float16 or int8"),
])
d.closing("Without the .param file the .bin is a stream of numbers; each layer's settings say how many values it takes.")
d.save()
