"""Keras layout. Source: docs/formats/FORMAT-keras.md (File map, Structures)."""

from layout import Layout, P

d = Layout(
    "keras",
    "Keras model (.keras)",
    "A zip of three files: a short metadata file, the model's configuration as JSON, and the weights as an HDF5 file.",
    facts=["A zip archive (starts with PK)", "Members stored uncompressed", "Weights grouped by layer path",
           "Older .h5 files are a single HDF5 file"],
)
f = d.file("model.keras", [
    P(1, "index", "entry"),
    P(2.4, "meta", "metadata.json", "version, date"),
    P(1, "index", "entry"),
    P(4, "meta", "config.json", "layers and settings"),
    P(1, "index", "entry"),
    P(7, "nested", "model.weights.h5", "HDF5 file"),
    P(2, "index", "zip directory"),
], ruler=["0", "43", "107", "148", "2,870", "2,916", "21,324", "21,524"])
d.zoom(f, 5, "Inside model.weights.h5: one group per layer", [
    P(2.4, "header", "HDF5 superblock"),
    P(3, "meta", "layers/dense", "group"),
    P(3, "data", "vars/0", "kernel"),
    P(2, "data", "vars/1", "bias"),
    P(2, "more", "more layers"),
])
d.closing("Offsets on the ruler are from a 21,524-byte example model; pparse opens the weights member with its HDF5 parser.")
d.save()
