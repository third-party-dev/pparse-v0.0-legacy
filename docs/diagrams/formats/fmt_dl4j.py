"""Deeplearning4j model layout. Source: docs/formats/FORMAT-dl4j.md (File map, Structures)."""

from layout import Layout, P

d = Layout(
    "dl4j",
    "Deeplearning4j model (.zip)",
    "A zip with the network configuration as JSON, all parameters as one flat array, and optionally the optimizer's state.",
    facts=["A zip archive (starts with PK)", "Arrays are big-endian", "Parameters are one long vector", "Layer order in the JSON cuts the vector"],
)
f = d.file("model.zip", [
    P(1, "index", "entry"),
    P(3.6, "meta", "configuration.json", "layers, settings"),
    P(1, "index", "entry"),
    P(5, "data", "coefficients.bin", "all parameters"),
    P(1, "index", "entry"),
    P(3.4, "data", "updaterState.bin", "optional"),
    P(1.6, "meta", "normalizer.bin", "optional"),
    P(1.8, "index", "zip directory"),
])
c = d.zoom(f, 3, "Inside coefficients.bin: an ND4J array", [
    P(2.4, "header", "shape header", "mode, count, type"),
    P(2.4, "meta", "shape info", "rank, shape, order"),
    P(2.4, "header", "data header", "mode, count, type"),
    P(6, "data", "values", "big-endian floats"),
])
d.zoom(c, 3, "The values, cut by the configuration", [
    P(3, "data", "layer 0 W"),
    P(1, "data", "b"),
    P(3, "data", "layer 1 W"),
    P(1, "data", "b"),
    P(2.4, "data", "BN gamma, beta, ..."),
    P(2, "more", "more layers"),
])
d.closing("The JSON gives each layer's sizes; pparse uses them to cut the single parameter vector into named weights.")
d.save()
