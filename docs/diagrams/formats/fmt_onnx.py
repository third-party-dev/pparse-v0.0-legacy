"""ONNX layout. Source: docs/formats/FORMAT-onnx.md (File map, Structures)."""

from layout import Layout, P

d = Layout(
    "onnx",
    "ONNX model (.onnx)",
    "One protobuf message with no table of contents: numbered fields follow one another, and the graph field holds the nodes and the weights.",
    facts=["No signature: the first byte is a field tag", "Protobuf: each field is tag, length, value",
           "Weights inside, or in a separate file", "Field order is not fixed"],
)
f = d.file("model.onnx", [
    P(1.6, "header", "ir_version", "field 1"),
    P(1.8, "meta", "opset_import", "field 8"),
    P(2.2, "meta", "producer", "fields 2, 3"),
    P(9, "meta", "graph", "field 7"),
    P(2.2, "meta", "metadata_props", "field 14"),
])
g = d.zoom(f, 3, "Inside the graph", [
    P(3.4, "meta", "nodes", "operator, inputs, outputs"),
    P(1.6, "meta", "name"),
    P(6, "data", "initializers", "the weights"),
    P(2, "meta", "inputs, outputs", "names, types, shapes"),
    P(1.6, "meta", "value_info"),
])
d.zoom(g, 2, "Each initializer (one weight tensor)", [
    P(2, "meta", "dims", "shape"),
    P(2, "meta", "data_type", "e.g. 1 = float32"),
    P(2.4, "meta", "name"),
    P(5, "data", "raw_data", "values, little-endian"),
    P(3, "index", "external_data", "or: file, offset, length"),
])
d.closing("Every field begins with a small tag and a length, so pparse can skip a large weight without reading it.")
d.save()
