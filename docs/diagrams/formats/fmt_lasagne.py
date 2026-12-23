"""Lasagne / nolearn layout. Source: docs/formats/FORMAT-lasagne.md."""

from layout import Layout, P

d = Layout(
    "lasagne",
    "Lasagne / nolearn network (.pkl)",
    "A Python pickle of a nolearn NeuralNet object: the layer list, each layer's settings, and NumPy arrays for the weights.",
    facts=["A pickle stream", "Weights are NumPy arrays inside", "Read without running the pickle"],
)
f = d.file("net.pkl", [
    P(1.2, "header", "PROTO"),
    P(3, "meta", "NeuralNet", "class reference"),
    P(3, "meta", "layers", "names and classes"),
    P(3, "meta", "layers_", "built layers"),
    P(4, "data", "arrays", "W, b per layer"),
    P(1, "header", "STOP"),
])
d.zoom(f, 3, "One built layer", [
    P(2, "meta", "name", "conv1"),
    P(2.4, "meta", "class", "Conv2DLayer"),
    P(3, "meta", "settings", "filters, size, ..."),
    P(4, "data", "W, b", "NumPy arrays"),
])
d.closing("pparse reads the pickle with its own pickle parser, so nothing in the file is executed.")
d.save()
