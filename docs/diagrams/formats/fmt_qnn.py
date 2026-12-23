"""Qualcomm QNN converter output layout. Source: docs/formats/FORMAT-qnn.md (File map, Structures)."""

from layout import Layout, P

d = Layout(
    "qnn",
    "Qualcomm QNN converter output (_net.json + .bin)",
    "The graph is a JSON file of tensors and nodes; the weights .bin is a tar archive with one raw file per tensor.",
    facts=[".bin is a tar archive", "One member per weight tensor", "Types and shapes are in the JSON", "Context binaries are undocumented"],
)
d.file("model_net.json", [
    P(3, "meta", "converter info", "command, paths"),
    P(2, "meta", "op types"),
    P(4, "meta", "tensors", "id, type, shape, quantization"),
    P(4, "meta", "nodes", "op, inputs, outputs"),
], note="JSON text")
d.file("model.bin", [
    P(1.6, "header", "tar header", "512 bytes"),
    P(4, "data", "conv1_weight.raw", "float32"),
    P(1.6, "header", "tar header"),
    P(3, "data", "conv1_bias.raw"),
    P(2, "more", "more tensors"),
    P(2, "pad", "end blocks", "zeros"),
], ruler=["0", "0x200", "0x9500", None, None, None, None], note="a tar archive")
d.closing("Each member is named after its tensor; the JSON gives the type and shape needed to read its raw bytes.")
d.save()
