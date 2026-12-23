"""Paddle Lite .nb layout. Source: docs/formats/FORMAT-paddle.md (P5), pparse lazy/paddle_lite."""

from layout import Layout, P

d = Layout(
    "paddle-lite",
    "Paddle Lite optimized model (.nb)",
    "A 26-byte header, the program as a FlatBuffer, then a parameters header and one record per weight tensor.",
    facts=["No signature: starts with meta_version", "Little-endian", "Program and parameters are FlatBuffers", "Older 'naive buffer' files kept as raw bytes"],
)
f = d.file("model.nb", [
    P(1.6, "header", "version", "2 bytes"),
    P(2.2, "header", "opt version", "16 bytes"),
    P(1.8, "header", "topo size", "8 bytes"),
    P(4, "meta", "program", "FlatBuffer"),
    P(2.2, "header", "params header", "count, max size"),
    P(3.4, "data", "param record"),
    P(3.4, "data", "param record"),
    P(1.6, "more", "more"),
], ruler=["0", "2", "18", "26", "26 + topo size", None, None, None, None])
d.zoom(f, 5, "One parameter record (meta_version 2)", [
    P(2, "header", "total size", "4 bytes"),
    P(2, "index", "FlatBuffer offset", "4 bytes"),
    P(7, "data", "ParamDesc", "name, type, dims, values"),
])
d.closing("pparse opens the program and each parameter description with its FlatBuffers parser.")
d.save()
