"""Darknet layout. Source: docs/formats/FORMAT-darknet.md (File map, Structures)."""

from layout import Layout, P

d = Layout(
    "darknet",
    "Darknet model (.cfg + .weights)",
    "A text .cfg lists the layers; the .weights file is a short header followed by every layer's numbers, in .cfg order, with no gaps.",
    facts=["No signature", "Little-endian float32", "Layer sizes come from the .cfg", "No footer"],
)
d.file("yolov3.cfg", [
    P(3, "meta", "[net]", "input size, batch"),
    P(3, "meta", "[convolutional]", "filters, size"),
    P(3, "meta", "[convolutional]"),
    P(2, "more", "more sections"),
    P(2.6, "meta", "[yolo]", "anchors"),
], note="text: one section per layer")
f = d.file("yolov3.weights", [
    P(2, "header", "version", "3 × 4 bytes"),
    P(1.6, "header", "seen", "4 or 8 bytes"),
    P(4, "data", "layer 1"),
    P(4, "data", "layer 2"),
    P(2, "more", "more layers"),
], ruler=["0", "12", "16 or 20", None, None, None])
d.zoom(f, 2, "One convolutional layer with batch normalization", [
    P(2, "data", "biases", "filters"),
    P(2, "data", "scales", "filters"),
    P(2, "data", "means", "filters"),
    P(2, "data", "variances", "filters"),
    P(6, "data", "weights", "filters × channels × size²"),
])
d.closing("Without the .cfg, the .weights file is just numbers: the layer list tells where one layer ends and the next begins.")
d.save()
