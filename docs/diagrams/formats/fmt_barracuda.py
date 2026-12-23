"""Unity Barracuda layout. Source: docs/formats/FORMAT-barracuda.md (File map, Structures)."""

from layout import Layout, P

d = Layout(
    "barracuda",
    "Unity Barracuda model (.nn)",
    "A version number, lists of inputs, outputs and layers, then one block of weights for all layers, then an optional trailer.",
    facts=["No signature: starts with an 8-byte version", "Little-endian", "Weight positions counted in elements",
           "Weights start where the layer list ends"],
)
f = d.file("model.nn", [
    P(1.4, "header", "version", "8 bytes"),
    P(1.8, "meta", "inputs", "name, shape"),
    P(1.4, "meta", "outputs"),
    P(1.4, "meta", "memories"),
    P(4, "meta", "layers", "settings + tensor list"),
    P(1, "pad", "pad", "to 16"),
    P(6, "data", "weights", "all layers, in order"),
    P(2.2, "meta", "trailer", "producer, notes"),
], ruler=["0", "8", None, None, None, None, None, None, None])
d.zoom(f, 4, "One layer record", [
    P(2, "meta", "name"),
    P(1.6, "meta", "type"),
    P(3, "meta", "settings", "pads, strides, axis, ..."),
    P(2.2, "meta", "inputs", "layer names"),
    P(4, "index", "tensors", "name, shape, offset, length"),
])
d.link(f, 4, f, 6, "offset × item size")
d.closing("A tensor's offset and length count elements; pparse multiplies by the item size to find its bytes in the weights block.")
d.save()
