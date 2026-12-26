"""A small ONNX writer with the standard library only, for probe models (yannt-jtxy, and the probes of tools/tensorrt_tags): no onnx package,
no PyTorch, no TensorFlow. It writes the protobuf fields of ModelProto that probes need: opset, graph inputs and outputs with fixed shapes,
initializers as raw data, and nodes with int, ints and float attributes.

    model(nodes, inputs, outputs, initializers, opset=13) -> bytes
    node("Conv", ["x", "w"], ["y"], name="conv", kernel_shape=[3, 3], group=1)
    value("x", FLOAT, [1, 3, 8, 8]);  initializer("w", FLOAT16, [4, 3, 3, 3], raw_bytes)
"""

import struct

FLOAT, UINT8, INT8, INT32, INT64, FLOAT16 = 1, 2, 3, 6, 7, 10


def _varint(n):
    out = bytearray()
    n &= (1 << 64) - 1
    while True:
        b = n & 0x7F
        n >>= 7
        out.append(b | (0x80 if n else 0))
        if not n:
            return bytes(out)


def _key(field, wire):
    return _varint(field << 3 | wire)


def _int(field, n):
    return _key(field, 0) + _varint(n)


def _bytes(field, b):
    return _key(field, 2) + _varint(len(b)) + b


def _str(field, s):
    return _bytes(field, s.encode())


def _float(field, x):
    return _key(field, 5) + struct.pack("<f", x)


def attribute(name, v):
    # AttributeProto: name 1, f 2, i 3, floats 7, ints 8, type 20 (FLOAT 1, INT 2, FLOATS 6, INTS 7)
    if isinstance(v, float):
        return _str(1, name) + _float(2, v) + _int(20, 1)
    if isinstance(v, int):
        return _str(1, name) + _int(3, v) + _int(20, 2)
    if all(isinstance(x, int) for x in v):
        return _str(1, name) + b"".join(_int(8, x) for x in v) + _int(20, 7)
    return _str(1, name) + b"".join(_float(7, x) for x in v) + _int(20, 6)


def node(op_type, inputs, outputs, name="", **attributes):
    # NodeProto: input 1, output 2, name 3, op_type 4, attribute 5
    body = b"".join(_str(1, i) for i in inputs) + b"".join(_str(2, o) for o in outputs) + _str(3, name) + _str(4, op_type)
    return body + b"".join(_bytes(5, attribute(k, v)) for k, v in attributes.items())


def value(name, elem_type, shape):
    # ValueInfoProto: name 1, type 2; TypeProto.tensor_type 1; Tensor: elem_type 1, shape 2; TensorShapeProto.dim 1; Dimension.dim_value 1
    dims = b"".join(_bytes(1, _int(1, d)) for d in shape)
    return _str(1, name) + _bytes(2, _bytes(1, _int(1, elem_type) + _bytes(2, dims)))


def initializer(name, data_type, dims, raw):
    # TensorProto: dims 1, data_type 2, name 8, raw_data 9
    return b"".join(_int(1, d) for d in dims) + _int(2, data_type) + _str(8, name) + _bytes(9, raw)


def model(nodes, inputs, outputs, initializers=(), opset=13, name="probe", producer="ppnxt probes"):
    # GraphProto: node 1, name 2, initializer 5, input 11, output 12; ModelProto: ir_version 1, producer_name 2, graph 7, opset_import 8
    graph = b"".join(_bytes(1, n) for n in nodes) + _str(2, name) + b"".join(_bytes(5, t) for t in initializers)
    graph += b"".join(_bytes(11, v) for v in inputs) + b"".join(_bytes(12, v) for v in outputs)
    opset_import = _str(1, "") + _int(2, opset)
    return _int(1, 8) + _str(2, producer) + _bytes(7, graph) + _bytes(8, opset_import)
