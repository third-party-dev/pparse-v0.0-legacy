"""Tencent TNN layout. Source: docs/formats/FORMAT-tnn.md (File map, Structures)."""

from layout import Layout, P

d = Layout(
    "tnn",
    "TNN model (.tnnproto + .tnnmodel)",
    "The .tnnproto text lists inputs, blobs and layers, one per line; the .tnnmodel binary holds the weights of layers that have any, each with a header.",
    facts=[".tnnproto is text", ".tnnmodel is little-endian", "Raw buffers start with FABC0002 or FABC0004"],
)
d.file("model.tnnproto", [
    P(2, "header", "line 1", "counts, magic"),
    P(2.4, "meta", "inputs", "names, shapes"),
    P(2.4, "meta", "blob names"),
    P(1.6, "meta", "outputs"),
    P(1.4, "header", "layers", "count"),
    P(4, "meta", "layer lines", "type, name, settings"),
], note="text")
f = d.file("model.tnnmodel", [
    P(1.6, "header", "header"),
    P(4, "data", "layer resource", "conv0"),
    P(4, "data", "layer resource", "conv1"),
    P(2, "more", "more layers"),
])
r = d.zoom(f, 1, "One convolution resource", [
    P(2, "meta", "type, name"),
    P(1.6, "header", "has bias"),
    P(5, "data", "raw filter"),
    P(2.4, "data", "raw bias"),
])
d.zoom(r, 2, "One raw buffer", [
    P(2, "magic", "magic", "FABC0004"),
    P(1.6, "header", "data type"),
    P(1.6, "header", "length"),
    P(2, "header", "dims", "version 2"),
    P(5, "data", "values"),
])
d.closing("The layer type decides which raw buffers follow its header, so the .tnnmodel is read in step with the layer list.")
d.save()
