"""TensorFlow layouts. Source: docs/formats/FORMAT-tf.md (File map)."""

from layout import Layout, P

d = Layout(
    "tf",
    "TensorFlow SavedModel, checkpoints and frozen graphs",
    "A SavedModel is a folder: the graph as protobuf, and the variables as an index table plus data shards holding the tensors back to back.",
    facts=["saved_model.pb: protobuf", "variables.index: sorted table", "data shards: no header", "Frozen .pb: weights are Const nodes"],
)
d.file("saved_model/", [
    P(4, "meta", "saved_model.pb", "graphs, signatures"),
    P(2, "meta", "fingerprint.pb"),
    P(3, "index", "variables.index", "name → where"),
    P(5, "data", "variables.data-00000-of-00001"),
    P(2, "meta", "assets/"),
], note="folder contents")
f = d.file("variables.data-00000-of-00001", [
    P(4, "data", "dense/kernel"),
    P(2, "data", "dense/bias"),
    P(4, "data", "conv/kernel"),
    P(2, "more", "more tensors"),
])
d.zoom(f, 0, "What the index says about one tensor", [
    P(2, "meta", "dtype"),
    P(2, "meta", "shape"),
    P(2, "index", "shard id"),
    P(2, "index", "offset"),
    P(2, "index", "size"),
    P(2, "header", "CRC32C"),
])
d.closing("Older frozen graphs (.pb) are one GraphDef message: each weight is a Const node whose value holds the tensor bytes.")
d.save()
