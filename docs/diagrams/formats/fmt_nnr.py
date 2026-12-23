"""MPEG NNR layout. Source: docs/formats/FORMAT-nnr.md (File map, Structures)."""

from layout import Layout, P

d = Layout(
    "nnr",
    "MPEG compressed neural network (NNR, ISO/IEC 15938-17)",
    "A sequence of units, back to back. The first units describe the stream and the model; then one data unit per compressed tensor.",
    facts=["No signature", "Read bit by bit, most significant first", "Each unit starts with its size", "Tensors are entropy-coded"],
)
f = d.file("model.nnr", [
    P(2, "header", "STR", "start unit"),
    P(2.4, "meta", "MPS", "model settings"),
    P(2, "meta", "LPS, TPL", "optional"),
    P(4, "compressed", "NDU", "tensor 1"),
    P(4, "compressed", "NDU", "tensor 2"),
    P(2, "more", "more units"),
])
d.zoom(f, 3, "One unit", [
    P(1.6, "header", "size flag", "1 bit"),
    P(2.4, "header", "size", "15 or 31 bits"),
    P(1.6, "header", "type", "6 bits"),
    P(2, "header", "flags"),
    P(6, "compressed", "payload", "header, then coded values"),
])
d.closing("A unit's size lets a reader skip it without decoding; decoding a tensor needs the settings from the units before it.")
d.save()
