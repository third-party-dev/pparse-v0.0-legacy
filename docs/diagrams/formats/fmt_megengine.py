"""MegEngine layout. Source: docs/formats/FORMAT-megengine.md (File map, Structures)."""

from layout import Layout, P

d = Layout(
    "megengine",
    "MegEngine model (.mge)",
    "Version 2: a size, then a FlatBuffer with the identifier mgv2 holding operators, tensors and their data. Optional test data may follow.",
    facts=["Identifier mgv2 (version 2)", "Little-endian", "Weights inside the operators", "Optional test inputs at the end"],
)
f = d.file("model.mge", [
    P(2.2, "header", "mgbtest0", "optional"),
    P(1.6, "header", "size N", "4 bytes"),
    P(8, "meta", "FlatBuffer model", "identifier mgv2"),
    P(2.6, "opaque", "test data", "optional"),
])
d.zoom(f, 2, "The model", [
    P(1.6, "meta", "versions"),
    P(4, "meta", "operators", "type, inputs, outputs, tensors"),
    P(2.4, "meta", "middle tensors"),
    P(2.4, "meta", "outputs"),
    P(2.4, "meta", "metadata", "user info"),
])
d.closing("Weights are tensors attached to operators (for example a convolution's filter), stored inline as bytes.")
d.save()
