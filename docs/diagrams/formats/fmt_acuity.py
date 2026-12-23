"""VeriSilicon Acuity model layout. Source: docs/formats/FORMAT-acuity.md (File map, Structures)."""

from layout import Layout, P

d = Layout(
    "acuity",
    "Acuity network description (.json)",
    "A plain JSON text file describing the network; the weights live in a companion .data file.",
    facts=["Plain JSON text", "Top keys: MetaData, Layers", "Weights in a separate .data file", "Optional .quantize file"],
)
f = d.file("model.json", [
    P(3, "meta", "MetaData", "name, Acuity version, platform"),
    P(9, "meta", "Layers", "one entry per layer"),
    P(2, "meta", "quantize_info", "optional"),
])
d.zoom(f, 1, "One layer entry, e.g. \"conv1_1\"", [
    P(2, "meta", "name"),
    P(2.4, "meta", "op", "convolution, relu, ..."),
    P(2.4, "meta", "inputs", "producer names"),
    P(2, "meta", "outputs"),
    P(3.4, "meta", "parameters", "kernel size, stride, ..."),
])
d.file("model.data", [P(10, "opaque", "weights", "layout not documented")], note="companion file")
d.closing("Layers name their inputs, so the graph can be rebuilt from the JSON alone; the .data layout is still unknown.")
d.save()
