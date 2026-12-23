"""TensorFlow Lite layout. Source: docs/formats/FORMAT-tflite.md (File map, Structures)."""

from layout import Layout, P

d = Layout(
    "tflite",
    "TensorFlow Lite model (.tflite)",
    "A FlatBuffer: a pointer to the root table, the 4 letters TFL3, then tables and buffers reached by offsets. Large models put weights after it; some append a zip.",
    facts=["Identifier TFL3 at byte 4", "Little-endian", "Everything is found by following offsets", "No end marker"],
)
f = d.file("model.tflite", [
    P(1.6, "index", "root offset", "4 bytes"),
    P(1.4, "magic", "TFL3", "4 bytes"),
    P(6, "meta", "model tables", "subgraphs, tensors, ops"),
    P(5, "data", "buffers", "weights, 16-byte aligned"),
    P(3, "data", "external buffers", "optional"),
    P(2.6, "nested", "zip", "optional extras"),
], ruler=["0", "4", "8", None, None, None, None])
m = d.zoom(f, 2, "The model tables", [
    P(2.4, "meta", "operator codes", "CONV_2D, ADD, ..."),
    P(4, "meta", "subgraphs", "tensors, operators"),
    P(2.6, "index", "buffer list", "where each weight is"),
    P(2.2, "meta", "signatures", "named inputs, outputs"),
    P(2, "meta", "metadata"),
])
d.zoom(m, 1, "One tensor in a subgraph", [
    P(2, "meta", "name"),
    P(2, "meta", "shape"),
    P(2, "meta", "type", "FLOAT32, INT8, ..."),
    P(2.6, "index", "buffer number", "points to its weights"),
    P(3, "meta", "quantization", "scale, zero point"),
])
d.closing("The appended zip holds associated files such as label lists; pparse opens it as a zip inside the model.")
d.save()
