"""Models in protobuf, written as text here and encoded by protoc: python3 generators/messages.py [NAME...]"""

import os
import struct
import subprocess
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
OUT = os.path.join(HERE, "..")
SCHEMAS = os.path.join(HERE, "..", "..", "tools", "bundles", "schemas")


def encode(schema, message, text):
    folder, _, file = schema.partition(":")
    folder = os.path.join(SCHEMAS, folder)
    return subprocess.run(["protoc", "-I", folder, "--encode=" + message, file], input=text.encode(), capture_output=True, check=True).stdout


def numbers(name, count, start=0.25, step=0.5):
    return " ".join("%s: %r" % (name, start + step * i) for i in range(count))


def escaped(data):
    return "".join("\\%03o" % b for b in data)


# Every form of the text format, without a schema.
CONFIG = r"""# A text that no schema is known for.
model_config_list {
  config: <
    name: "resnet" '\x2d50'   # two parts
      "\u2615"
    base_path: '/models/resnet', model_platform: "tensorflow";
    versions: [1, 0x2A, 017, - 3]
    weights [ { key: "a" value: .5 }, < key: "b" value: -1.5e-3f > ]
    raw: "\377\000\t\"" none: [] nothing {}
    limits { low: -inf high: 1e40 big: 18446744073709551615 enabled: true mode: FAST }
  >
  [type.googleapis.com / serving # a comment in a name
    .Extra] { flag: false }
  [serving.ext]: ON
}"""

CAFFE = """name: "tiny"
input: "data"
input_shape { dim: 1 dim: 3 dim: 8 dim: 8 }
layer {
  name: "conv1" type: "Convolution" bottom: "data" top: "conv1"
  param { lr_mult: 1 } param { lr_mult: 2 }
  convolution_param { num_output: 2 kernel_size: 3 pad: 1 stride: 1 weight_filler { type: "xavier" } }%s
}
layer { name: "relu1" type: "ReLU" bottom: "conv1" top: "conv1" }
layer { name: "pool1" type: "Pooling" bottom: "conv1" top: "pool1" pooling_param { pool: MAX kernel_size: 2 stride: 2 } }
layer {
  name: "fc" type: "InnerProduct" bottom: "pool1" top: "fc"
  inner_product_param { num_output: 4 bias_term: false }%s
}
layer { name: "prob" type: "Softmax" bottom: "fc" top: "prob" }"""


def caffe():
    blob = lambda count, *dims: "\n  blobs { shape { %s } %s }" % (" ".join("dim: %d" % d for d in dims), numbers("data", count))  # noqa: E731
    yield "caffe.prototxt", (CAFFE % ("", "")).encode()
    yield "caffe.caffemodel", encode("caffe:caffe.proto", "caffe.NetParameter", CAFFE % (blob(54, 2, 3, 3, 3) + blob(2, 2), blob(128, 4, 32)))
    old = """name: "old" input: "data" input_shape { dim: 1 dim: 1 dim: 2 dim: 2 }
layers { bottom: "data" top: "ip" layer { name: "ip" type: "innerproduct" num_output: 2 blobs { num: 1 channels: 1 height: 2 width: 4 double_data: 0.5 double_data: -1 double_data: 2 double_data: 3 double_data: 4 double_data: 5 double_data: 6 double_data: 7 } } }
layers { bottom: "ip" top: "ip" name: "act" type: TANH }
layers { bottom: "ip" top: "out" name: "loss" type: SOFTMAX }"""
    yield "caffe-old.caffemodel", encode("caffe:caffe.proto", "caffe.NetParameter", old)


def caffe2():
    fill = lambda name, kind, shape, values: 'op { output: "%s" type: "%s" arg { name: "shape" %s } arg { name: "values" %s } }\n' % (name, kind, " ".join("ints: %d" % n for n in shape), values)  # noqa: E731
    init = 'name: "tiny_init"\n' + fill("w", "GivenTensorFill", (4, 3), numbers("floats", 12)) + fill("b", "GivenTensorFill", (4,), numbers("floats", 4))
    init += fill("steps", "GivenTensorInt64Fill", (2,), "ints: -1 ints: 5000000000")
    init += fill("q", "Int8GivenTensorFill", (3,), 's: "%s"' % escaped(struct.pack("3b", -1, 0, 127)))
    init += 'op { output: "seed" type: "ConstantFill" arg { name: "shape" ints: 2 } arg { name: "value" f: 0.5 } }\n'
    net = """name: "tiny"
op { input: "data" input: "w" input: "b" output: "h" name: "fc1" type: "FC" }
op { input: "h" output: "h" type: "Relu" }
op { input: "h" input: "seed" output: "s" type: "Mul" arg { name: "broadcast" i: 1 } }
op { input: "s" output: "prob" type: "Softmax" arg { name: "axis" i: 1 } device_option { device_type: 0 } }
external_input: "data" external_input: "w" external_input: "b" external_input: "seed"
external_output: "prob"
"""
    yield "caffe2/init_net.pb", encode("caffe2:caffe2.proto", "caffe2.NetDef", init)
    yield "caffe2/predict_net.pb", encode("caffe2:caffe2.proto", "caffe2.NetDef", net)
    yield "caffe2/predict_net.pbtxt", net.rstrip().encode()


# Every kind of node, and references.
XML = """<?xml version="1.0" encoding="UTF-8" standalone='yes'?>
<!-- before --><?style type="x"?>
<root xmlns:n="urn:n" a="1 > 0" b='"'>
  <n:item id="1">text<b/> more </n:item><empty/>
  <space> </space>
  <!-- inside --><![CDATA[<raw> & ]] ]]>
  <?target?>
</root>
<!-- after -->"""


def xml():
    yield "every.xml", XML.encode()


def config():
    yield "config.pbtxt", CONFIG.encode()


ALL = {"xml": xml, "config": config, "caffe": caffe, "caffe2": caffe2}


def main():
    for name in sys.argv[1:] or ALL:
        for path, data in ALL[name]():
            path = os.path.join(OUT, path)
            os.makedirs(os.path.dirname(path), exist_ok=True)
            with open(path, "wb") as f:
                f.write(data)


if __name__ == "__main__":
    main()
