"""Small format-valid XIR, Hailo and NNEF documents."""

import struct

from fixtures_paddle import varint
from fixtures_tar import tar_bytes


def field(number, value):
    if isinstance(value, int):
        return varint(number << 3) + varint(value)
    return varint(number << 3 | 2) + varint(len(value)) + value


def xmodel():
    def tensor(name):
        return field(1, name) + field(2, b"\x02") + field(5, 4) + field(6, 32)

    data = field(1, b"input") + field(2, b"data") + field(5, tensor(b"x"))
    attr = field(1, b"data") + field(2, field(12, field(1, bytes(8))))
    const = field(1, b"c") + field(2, b"const") + field(3, attr) + field(5, tensor(b"weight"))
    args = field(1, b"input") + field(2, b"input") + field(2, b"c")
    add = field(1, b"sum") + field(2, b"add") + field(4, args) + field(5, tensor(b"z"))
    subgraph = field(1, b"root") + field(3, b"input") + field(3, b"c") + field(3, b"sum")
    return field(1, b"model") + field(5, data) + field(5, const) + field(5, add) + field(10, subgraph)


def hef(version=2):
    proto = field(1, field(3, b"3.34.0")) + field(2, field(10, b"group"))
    common = struct.pack(">4sII", b"\x01HEF", version, len(proto))
    ccws = b"ccws payload" if version else b""
    additional = b"resources" if version == 3 else b""
    padding = bytes(4096 - 56 - len(proto)) if version == 3 else b""
    distinct = (
        struct.pack(">I16s", 0, bytes(16)),
        struct.pack(">IQI", 0, len(ccws), 0),
        struct.pack(">QQQQ", 0, len(ccws), 0, 0),
        struct.pack(">QQIQQQ", 0, len(ccws) + len(padding), len(padding), len(additional), 0, 0),
    )[version]
    return common + distinct + proto + padding + ccws + additional


HN = b'''{
  "name": "demo",
  "net_params": {"version": "1.0"},
  "layers": {"x": {"type": "input_layer", "input": [], "output": ["y"]},
             "y": {"type": "output_layer", "input": ["x"], "output": []}}
}
'''
MANIFEST = b'{"hn":"tiny.hn","state":"quantized_model","sdk_version":"5.3.0"}'


def har():
    return tar_bytes([{"path": "tiny.hn", "data": HN}, {"path": "tiny.metadata.json", "data": MANIFEST}], "ustar")


GRAPH = b"""# fixture
version 1.0;
graph demo(x) -> (y) {
    x = external<scalar>(shape = [2]);
    w = variable<scalar>(shape = [2], label='weights/w');
    y = add(x, w);
}
"""
QUANT = b'"w": zero_point_linear_quantize(zero_point = 2, scale = [0.25, 0.5]);\n'


def dat(payload=b"\x01\x02", legacy=False):
    return struct.pack("<4s12I76s", b"\x4e\xef\x01\x00", len(payload), 1, len(payload),
                       *([0] * 7), 8, 1, bytes(76)) + (bytes(4) if legacy else b"") + payload
