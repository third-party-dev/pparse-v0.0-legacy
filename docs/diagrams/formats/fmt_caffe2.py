"""Caffe2 layout. Source: docs/formats/FORMAT-caffe2.md (File map, Structures)."""

from layout import Layout, P

d = Layout(
    "caffe2",
    "Caffe2 model (predict_net.pb + init_net.pb)",
    "Two protobuf files: predict_net lists the operators of the network; init_net is a list of fill operators that create the weights.",
    facts=["No signature: protobuf from byte 0", "Blobs connected by name", "Weights are constants in init_net"],
)
d.file("predict_net.pb", [
    P(1, "meta", "name"),
    P(8, "meta", "operators", "Conv, Relu, ... in order"),
    P(3, "meta", "external inputs", "data and weight names"),
    P(2, "meta", "outputs"),
])
f = d.file("init_net.pb", [
    P(4, "data", "fill op", "conv1_w"),
    P(4, "data", "fill op", "conv1_b"),
    P(2, "more", "more fill ops"),
    P(3, "meta", "ConstantFill", "the input 'data'"),
], note="the weights")
d.zoom(f, 0, "One fill operator", [
    P(2.4, "meta", "output", "blob name"),
    P(2.6, "meta", "type", "GivenTensorFill"),
    P(2.4, "meta", "shape", "argument"),
    P(5, "data", "values", "argument: floats"),
])
d.closing("A weight is matched to the network by the blob name its fill operator writes.")
d.save()
