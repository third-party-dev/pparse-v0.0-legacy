"""Write small TensorFlow models and what TensorFlow reads back from them:  python make_samples.py OUTPUT_DIR"""

import json
import os
import sys
from pathlib import Path

os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "3")
os.environ.setdefault("CUDA_VISIBLE_DEVICES", "")
import numpy as np
import tensorflow as tf
from google.protobuf import text_format
from tensorflow.core.framework import graph_pb2
from tensorflow.core.protobuf import meta_graph_pb2, saved_model_pb2

v1 = tf.compat.v1
OUT = Path(sys.argv[1])


def values(array):
    array = np.asarray(array)
    if array.dtype == object or array.dtype.kind == "S":
        return [item.decode() for item in array.reshape(-1)]
    return [str(item) for item in array.astype("f8" if array.dtype.kind in "fV" else array.dtype).reshape(-1)]


def constants(nodes, prefix=""):
    found = {}
    for node in nodes:
        if node.op == "Const":
            tensor = node.attr["value"].tensor
            array = tf.make_ndarray(tensor)
            found[prefix + node.name] = dict(dtype=tf.dtypes.as_dtype(tensor.dtype).name, shape=list(array.shape), values=values(array))
    return found


def describe(graph):
    found = dict(nodes=[[n.name, n.op, list(n.input)] for n in graph.node], constants=constants(graph.node), functions={})
    for function in graph.library.function:
        name = function.signature.name
        found["functions"][name] = [[n.name, n.op, list(n.input)] for n in function.node_def]
        found["constants"].update(constants(function.node_def, name + "/"))
    return found


def save(name, data):
    (OUT / f"{name}.oracle.json").write_text(json.dumps(data))


def frozen():
    graph = tf.Graph()
    with graph.as_default():
        x = v1.placeholder(tf.float32, [None, 4], "x")
        weights = tf.constant(np.arange(12, dtype="f4").reshape(4, 3) / 8, name="weights")
        bias = tf.constant(0.5, shape=[3], name="bias")  # stored once
        check = v1.assert_equal(tf.shape(x)[1], 4, name="check")
        with tf.control_dependencies([check]):
            y = tf.nn.relu(tf.matmul(x, weights) + bias, name="y")
        tf.constant(np.array([1.5, -2, 0], "f2"), name="half")
        tf.constant(np.array([1.5, -2], "f4"), name="bf16", dtype=tf.bfloat16)
        tf.constant([b"cat", b"dog\xff".decode("latin-1").encode()], name="labels")
        tf.constant(np.array([[1, -2], [3, 4]], "i8"), name="big")
        tf.constant([True, False], name="flags")
        tf.constant(np.array([1 + 2j], "c8"), name="complex")
        tf.constant(np.zeros([0, 2], "i4"), name="empty")
        parts = tf.split(y, 3, axis=1, name="parts")
        tf.identity(parts[2], name="last")
    definition = graph.as_graph_def()
    (OUT / "frozen.pb").write_bytes(definition.SerializeToString(deterministic=True))
    (OUT / "frozen.pbtxt").write_text(text_format.MessageToString(definition))
    save("frozen", describe(definition))


def meta():
    graph = tf.Graph()
    with graph.as_default():
        x = v1.placeholder(tf.float32, [None, 2], "x")
        w = v1.get_variable("layer/w", initializer=np.array([[1, 2], [3, 4]], "f4"), use_resource=False)
        step = v1.get_variable("step", initializer=np.int64(7), trainable=False, use_resource=False)
        tf.matmul(x, w, name="y")
        saver = v1.train.Saver([w, step])
        with v1.Session() as session:
            session.run(v1.global_variables_initializer())
            saver.save(session, str(OUT / "saver" / "model.ckpt"))
    message = meta_graph_pb2.MetaGraphDef()
    message.ParseFromString((OUT / "saver" / "model.ckpt.meta").read_bytes())
    data = describe(message.graph_def)
    data["variables"] = {"layer/w": values([[1, 2], [3, 4]]), "step": ["7"]}
    data["collections"] = sorted(message.collection_def)
    save("saver", data)


class Module(tf.Module):
    def __init__(self):
        super().__init__(name="tiny")
        self.w = tf.Variable(np.arange(6, dtype="f4").reshape(2, 3), name="kernel")
        self.offsets = [tf.Variable(np.arange(3, dtype="i4"), name="offset", trainable=False)]

    @tf.function(input_signature=[tf.TensorSpec([None, 2], tf.float32, "x"), tf.TensorSpec([], tf.bool, "flip")])
    def __call__(self, x, flip):
        y = tf.matmul(x, self.w)
        y = tf.cond(flip, lambda: -y, lambda: y + tf.cast(self.offsets[0], tf.float32))
        return {"scores": y}


def saved():
    module = Module()
    tf.saved_model.save(module, str(OUT / "saved"), signatures=module.__call__)
    message = saved_model_pb2.SavedModel()
    message.ParseFromString((OUT / "saved" / "saved_model.pb").read_bytes())
    (graph,) = message.meta_graphs
    data = describe(graph.graph_def)
    data["variables"] = {"kernel": values(module.w), "offset": values(module.offsets[0])}
    data["signatures"] = {
        name: dict(method=s.method_name, inputs={k: v.name for k, v in s.inputs.items()}, outputs={k: v.name for k, v in s.outputs.items()})
        for name, s in graph.signature_def.items()
    }
    data["tensorflow_version"] = graph.meta_info_def.tensorflow_version
    data["fingerprint"] = tf.saved_model.experimental.read_fingerprint(str(OUT / "saved")).saved_model_checksum
    save("saved", data)


def graph_def(path):
    message = graph_pb2.GraphDef()
    message.ParseFromString(Path(path).read_bytes())
    return message


if __name__ == "__main__":
    OUT.mkdir(parents=True, exist_ok=True)
    frozen()
    meta()
    saved()
