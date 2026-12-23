"""A tiny tm2 file in the order ``save_graph.cpp`` writes it: objects first, root table last, header at 0.

``python make_samples.py tests/data/tengine``
"""

import struct
import sys
from pathlib import Path


class Writer:
    def __init__(self):
        self.data = bytearray(12)

    def add(self, blob):
        offset = len(self.data)
        self.data += blob + bytes(-len(blob) % 4)
        return offset

    def words(self, *values):
        return self.add(struct.pack(f"<{len(values)}I", *(v & 0xFFFFFFFF for v in values)))

    def vector(self, *values):
        return self.words(len(values), *values)

    def string(self, text):
        data = text.encode() + b"\0"
        return self.words(len(data), self.add(data))

    def tensor(self, index, buffer, shape, name, kind, dtype, quant=None):
        scales = self.vector(self.add(struct.pack("<ifi", *quant))) if quant else 0
        return self.words(index, buffer, self.vector(*shape), self.string(name), scales, 0, kind, dtype)

    def node(self, index, name, op, inputs, outputs, params=None, op_version=1):
        block = self.add(params) if params else 0
        operator = self.words(op_version, op, block)
        return self.words(index, self.vector(*inputs), self.vector(*outputs), operator, self.string(name), 0, 0)


def build():
    w = Writer()
    weights = w.add(bytes(range(4)))
    bias = w.add(struct.pack("<2i", 5, -5))
    buffers = [w.words(4, weights), w.words(8, bias)]
    tensors = [
        w.tensor(0, 0xFFFFFFFF, (1, 2), "data", 3, 3, (1, 0.5, 8)),
        w.tensor(1, 0, (2, 2), "weight", 2, 3, (2, 0.25, 8)),
        w.tensor(2, 1, (2,), "bias", 2, 4),
        w.tensor(3, 0xFFFFFFFF, (1, 2), "fc", 1, 3),
        w.tensor(4, 0xFFFFFFFF, (1, 2), "out", 1, 0),
    ]
    nodes = [
        w.node(0, "data", 12, (), (0,)),
        w.node(1, "weight", 4, (), (1,)),
        w.node(2, "bias", 4, (), (2,)),
        w.node(3, "fc", 11, (0, 1, 2), (3,), struct.pack("<i", 2)),
        w.node(4, "relu", 20, (3,), (4,), struct.pack("<f", 0.1)),
    ]
    subgraph = w.words(
        0, 0, 0, w.vector(0), w.vector(4), w.vector(*nodes), w.vector(*tensors), w.vector(*buffers), w.string("g"), 0
    )
    root = w.words(3, 0, w.vector(subgraph), 0)
    w.data[:12] = struct.pack("<4HI", 2, 0, 0, 0, root)
    return bytes(w.data)


if __name__ == "__main__":
    (Path(sys.argv[1]) / "tiny.tmfile").write_bytes(build())
