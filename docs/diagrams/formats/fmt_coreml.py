"""Core ML layout. Source: docs/formats/FORMAT-coreml.md (File map, Structures)."""

from layout import Layout, P

d = Layout(
    "coreml",
    "Core ML package (.mlpackage)",
    "A folder: a manifest, the model description as protobuf, and for ML programs a weight file of 64-byte aligned blobs.",
    facts=["A folder, not one file", "model.mlmodel is protobuf", "weight.bin: 64-byte header, aligned blobs", "Blobs referenced by byte offset"],
)
d.file("Model.mlpackage/", [
    P(3, "index", "Manifest.json", "package index"),
    P(5, "meta", "model.mlmodel", "inputs, outputs, program"),
    P(7, "nested", "weights/weight.bin", "ML programs only"),
], note="folder contents")
w = d.file("weight.bin", [
    P(2, "header", "storage header", "64 bytes"),
    P(2, "index", "blob info", "64 bytes"),
    P(4, "data", "blob data"),
    P(0.8, "pad", "pad"),
    P(2, "index", "blob info", "64 bytes"),
    P(4, "data", "blob data"),
    P(2, "more", "more blobs"),
], ruler=["0", "64", "128", None, None, None, None, None])
d.zoom(w, 1, "Blob info (64 bytes)", [
    P(2.4, "magic", "DEADBEEF", "sentinel"),
    P(2, "header", "data type", "Float16, Int8, ..."),
    P(2, "header", "size", "bytes"),
    P(2.4, "index", "offset", "where the data is"),
    P(3, "pad", "reserved"),
])
d.closing("A constant in the program names weight.bin and the offset of its blob info; the blob info then points to the values.")
d.save()
