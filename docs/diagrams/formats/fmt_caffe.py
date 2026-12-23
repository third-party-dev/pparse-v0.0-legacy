"""Caffe .caffemodel layout. Source: docs/formats/FORMAT-caffe.md (File map, Structures)."""

from layout import Layout, P

d = Layout(
    "caffe",
    "Caffe weights (.caffemodel) and network (.prototxt)",
    "A .caffemodel is one protobuf message, NetParameter: a name, then one entry per layer, each carrying its own weights.",
    facts=["No signature, no header or footer", "Protobuf (proto2)", "Weights are packed floats", "The .prototxt is the same message as text"],
)
f = d.file("model.caffemodel", [
    P(1.6, "meta", "name", "field 1"),
    P(1.6, "meta", "inputs", "fields 3, 8"),
    P(4, "meta", "layer 1", "field 100"),
    P(4, "meta", "layer 2", "field 100"),
    P(2, "more", "more layers"),
])
lay = d.zoom(f, 2, "One layer", [
    P(2, "meta", "name"),
    P(2, "meta", "type", "Convolution"),
    P(2.4, "meta", "bottom, top", "input, output names"),
    P(2.6, "meta", "parameters", "kernel, stride, ..."),
    P(5, "data", "blobs", "the weights"),
])
d.zoom(lay, 4, "One blob", [
    P(2.6, "meta", "shape", "e.g. 64 × 3 × 7 × 7"),
    P(7, "data", "data", "packed float32 values"),
])
d.closing("Older files use V1 layer entries (field 2) with numbered layer types; the idea is the same.")
d.save()
