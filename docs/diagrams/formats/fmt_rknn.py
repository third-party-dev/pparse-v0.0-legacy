"""Rockchip RKNN layout. Source: docs/formats/FORMAT-rknn.md (File map, Structures)."""

from layout import Layout, P

d = Layout(
    "rknn",
    "Rockchip NPU model (.rknn)",
    "A small header with a payload size, the payload (a FlatBuffer with the compiled model, or raw constants in old files), then a JSON description.",
    facts=["Signature RKNN", "Little-endian", "JSON trailer: inputs, outputs, settings", "Header extension is not padding"],
)
f = d.file("model.rknn", [
    P(1.4, "magic", "RKNN"),
    P(1.2, "opaque", "unknown"),
    P(1.4, "header", "version"),
    P(1.6, "header", "size D"),
    P(2, "opaque", "extension"),
    P(8, "meta", "payload", "FlatBuffer: model, weights, code"),
    P(1.6, "header", "size J"),
    P(3, "meta", "JSON", "inputs, outputs, target"),
], ruler=["0", "4", "8", "16", "24", "H", "H+D", "H+D+8", None])
d.zoom(f, 5, "The payload FlatBuffer", [
    P(1.6, "index", "root offset"),
    P(1.4, "magic", "RKNN"),
    P(3, "meta", "model tables", "tensors, nodes"),
    P(4, "data", "constants", "weights"),
    P(3, "code", "NPU program"),
])
d.closing("H is the header size and D and J the payload and JSON sizes read from the file.")
d.save()
