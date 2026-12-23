"""Espressif ESP-DL layout. Source: docs/formats/FORMAT-espdl.md (File map, Structures)."""

from layout import Layout, P

d = Layout(
    "espdl",
    "ESP-DL model (.espdl)",
    "A 16-byte header (EDL2, an encryption flag, a length) followed by the model as a FlatBuffer; packages (PDL3) bundle several models.",
    facts=["Signature EDL2 or PDL3", "Little-endian", "Model may be AES-encrypted", "FlatBuffer close to ONNX"],
)
f = d.file("model.espdl", [
    P(1.4, "magic", "EDL2"),
    P(1.6, "header", "encrypted", "0 or 1"),
    P(1.6, "header", "length"),
    P(1.4, "pad", "reserved"),
    P(9, "meta", "model", "FlatBuffer (or ciphertext)"),
    P(1.2, "pad", "pad"),
], ruler=["0", "4", "8", "12", "16", None, None])
d.zoom(f, 4, "The model (shaped like ONNX)", [
    P(2.4, "meta", "versions", "IR, opset"),
    P(2.4, "meta", "producer"),
    P(5, "meta", "graph", "nodes, inputs, outputs"),
    P(4, "data", "initializers", "weights"),
])
d.closing("Layout from the ESP-DL source code; not yet checked against a sample file.")
d.save()
