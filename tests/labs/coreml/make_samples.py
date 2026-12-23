"""Tiny Core ML models written with Apple's generated protobuf classes (coremltools), and a MIL blob file.

Lab-only: ``python make_samples.py tests/data/coreml``. The blob layout follows ``MILBlob/Blob/StorageFormat.hpp``
and was checked against a public coremltools package (see docs/formats/FORMAT-coreml.md).
"""

import struct
import sys
from pathlib import Path

from coremltools.proto import MIL_pb2, Model_pb2

out = Path(sys.argv[1])


def feature(target, name, shape):
    item = target.add()
    item.name = name
    item.type.multiArrayType.shape.extend(shape)
    item.type.multiArrayType.dataType = 65568  # FLOAT32


def neural_network():
    model = Model_pb2.Model(specificationVersion=4)
    feature(model.description.input, "x", [3])
    feature(model.description.output, "y", [2])
    model.description.metadata.author = "pparse"
    model.description.metadata.userDefined["tool"] = "make_samples"
    layer = model.neuralNetwork.layers.add(name="fc", input=["x"], output=["h"])
    layer.innerProduct.inputChannels, layer.innerProduct.outputChannels = 3, 2
    layer.innerProduct.weights.floatValue.extend(range(6))
    layer.innerProduct.hasBias = True
    layer.innerProduct.bias.float16Value = struct.pack("<2e", 1, 2)
    layer = model.neuralNetwork.layers.add(name="relu", input=["h"], output=["y"])
    layer.activation.ReLU.SetInParent()
    return model


def blobs(entries):
    body = bytearray(struct.pack("<II", len(entries), 2) + bytes(56))
    offsets = []
    for dtype, data in entries:
        body += bytes(-len(body) % 64)
        offsets.append(len(body))
        body += struct.pack("<IIQQQ", 0xDEADBEEF, dtype, len(data), len(body) + 64, 0) + bytes(32) + data
    return bytes(body), offsets


def tensor_type(value_type, dtype, shape):
    value_type.tensorType.dataType = dtype
    value_type.tensorType.rank = len(shape)
    for size in shape:
        value_type.tensorType.dimensions.add().constant.size = size


def ml_program(offsets):
    model = Model_pb2.Model(specificationVersion=7)
    feature(model.description.input, "x", [1, 3])
    feature(model.description.output, "y", [1, 2])
    block = model.mlProgram.functions["main"].block_specializations["CoreML7"]
    model.mlProgram.version = 1
    for name, dtype, shape, offset in (("w", MIL_pb2.FLOAT32, [2, 3], offsets[0]), ("b", MIL_pb2.FLOAT16, [3], offsets[1])):
        op = block.operations.add(type="const")
        op.outputs.add(name=name)
        tensor_type(op.outputs[0].type, dtype, shape)
        tensor_type(op.attributes["val"].type, dtype, shape)
        op.attributes["val"].blobFileValue.fileName = "@model_path/weights/weight.bin"
        op.attributes["val"].blobFileValue.offset = offset
    op = block.operations.add(type="linear")
    for key, value in (("x", "x"), ("weight", "w")):
        op.inputs[key].arguments.add().name = value
    op.outputs.add(name="y")
    block.outputs.append("y")
    return model


out.mkdir(parents=True, exist_ok=True)
(out / "network.mlmodel").write_bytes(neural_network().SerializeToString(deterministic=True))
weights, offsets = blobs([(2, struct.pack("<6f", *range(6))), (1, struct.pack("<3e", 1, 2, 3))])
package = out / "program.mlpackage" / "Data" / "com.apple.CoreML"
(package / "weights").mkdir(parents=True, exist_ok=True)
(package / "weights" / "weight.bin").write_bytes(weights)
(package / "model.mlmodel").write_bytes(ml_program(offsets).SerializeToString(deterministic=True))
(out / "program.mlpackage" / "Manifest.json").write_text(
    '{"fileFormatVersion": "1.0.0", "itemInfoEntries": {"A": {"name": "model.mlmodel", "path": '
    '"com.apple.CoreML/model.mlmodel"}, "B": {"name": "weights", "path": "com.apple.CoreML/weights"}}, '
    '"rootModelIdentifier": "A"}\n'
)
