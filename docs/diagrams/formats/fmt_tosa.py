"""TOSA flatbuffer layout. Source: docs/formats/FORMAT-tosa.md (File map, Structures)."""

from layout import Layout, P

d = Layout(
    "tosa",
    "TOSA graph (.tosa)",
    "A FlatBuffer rooted at TosaGraph: a version, then regions of basic blocks, each with operators and tensors; constant tensors hold their bytes.",
    facts=["FlatBuffer with identifier at byte 4", "Little-endian", "Tensor data aligned to 8", "A JSON form also exists"],
)
f = d.file("model.tosa", [
    P(1.6, "index", "root offset"),
    P(1.4, "magic", "identifier"),
    P(1.6, "meta", "version"),
    P(9, "meta", "regions", "blocks: operators, tensors"),
], ruler=["0", "4", "8", None, None])
b = d.zoom(f, 3, "One basic block", [
    P(1.6, "meta", "name"),
    P(4, "meta", "operators", "op, attribute, in, out"),
    P(5, "data", "tensors", "name, shape, type, data"),
    P(2.4, "meta", "inputs, outputs"),
])
d.closing("Operators connect by tensor name; a tensor with data is a constant such as a weight.")
d.save()
