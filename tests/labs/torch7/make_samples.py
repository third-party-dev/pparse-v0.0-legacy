"""Write Torch7 object files without Torch7, after ``File.lua`` and ``THDiskFile.c`` (docs/formats/FORMAT-torch.md).

``python make_samples.py tests/data/torch7``
"""

import struct
import sys
from pathlib import Path


class Obj:
    """A torch object: ``fields`` as one table, or ``body`` written by ``body(writer)``."""

    def __init__(self, name, fields=None, body=None, version=1):
        self.name, self.fields, self.body, self.version = name, fields, body, version


class Function:
    def __init__(self, code, upvalues):
        self.code, self.upvalues = code, upvalues


class Writer:
    def __init__(self, ascii=False, order="<", long_size=8):
        self.ascii, self.order, self.long_size = ascii, order, long_size
        self.out, self.memo = bytearray(), {}

    def scalars(self, code, values):
        if self.ascii:
            form = "%.9g" if code in "ef" else "%.17g" if code == "d" else "%d"
            self.out += (" ".join(form % v for v in values) + ("\n" if len(values) else "")).encode()
        else:
            code = {8: "q", 4: "i"}[self.long_size] if code == "l" else code
            self.out += struct.pack(f"{self.order}{len(values)}{code}", *values)

    def int(self, value):
        self.scalars("i", [value])

    def raw(self, data):
        self.out += data + (b"\n" if self.ascii and data else b"")

    def text(self, data):
        self.int(len(data))
        self.raw(data)

    def write(self, value):
        if value is None:
            self.int(0)
        elif isinstance(value, bool):
            self.int(5)
            self.int(int(value))
        elif isinstance(value, (int, float)):
            self.int(1)
            self.scalars("d", [value])
        elif isinstance(value, (str, bytes)):
            self.int(2)
            self.text(value.encode() if isinstance(value, str) else value)
        else:
            self.int(4 if isinstance(value, Obj) else 8 if isinstance(value, Function) else 3)
            if id(value) in self.memo:
                self.int(self.memo[id(value)])
                return
            self.memo[id(value)] = len(self.memo) + 1
            self.int(len(self.memo))
            if isinstance(value, Function):
                self.text(value.code)
                self.write(value.upvalues)
            elif isinstance(value, Obj):
                if value.version:
                    self.text(b"V %d" % value.version)
                self.text(value.name.encode())
                value.body(self) if value.body else self.write(value.fields)
            else:
                pairs = list(value.items()) if isinstance(value, (dict, Pairs)) else list(enumerate(value, 1))
                self.int(len(pairs))
                for key, item in pairs:
                    self.write(key)
                    self.write(item)


CODES = dict(Byte="B", Char="b", Short="h", Int="i", Long="l", Half="e", Float="f", Double="d")
CODES[""] = "f"  # torch.CudaTensor


def storage(kind, values):
    def body(writer):
        writer.scalars("l", [len(values)])
        code = CODES[kind.replace("Cuda", "")]
        writer.raw(bytes(values)) if code in "Bb" else writer.scalars(code, values)

    return Obj(f"torch.{kind}Storage", body=body)


def tensor(kind, shape, store=None, strides=None, offset=0):
    if strides is None:
        strides, step = [], 1
        for dim in reversed(shape):
            strides.insert(0, step)
            step *= dim

    def body(writer):
        writer.int(len(shape))
        writer.scalars("l", shape)
        writer.scalars("l", strides)
        writer.scalars("l", [offset + 1])
        writer.write(store)

    return Obj(f"torch.{kind}Tensor", body=body)


def ramp(count, start=0.0):
    return [start + i * 0.5 for i in range(count)]


def model():
    """Two linear layers over one shared storage, a branch, and most value types."""
    flat = storage("Float", ramp(20))
    layers = [
        Obj("nn.Linear", {"weight": tensor("Float", [2, 3], flat), "bias": tensor("Float", [2], flat, offset=6),
                          "gradWeight": tensor("Float", [2, 3], storage("Float", ramp(6))), "output": tensor("Float", [])}),
        Obj("nn.ConcatTable", {"modules": [Obj("nn.Tanh", {}), Obj("cudnn.ReLU", {"inplace": True})]}),
        Obj("nn.CAddTable", {}),
        Obj("nn.Linear", {"weight": tensor("Float", [2, 3], flat, strides=[1, 2], offset=8), "_type": "torch.FloatTensor"}),
        Obj("nn.View", {"size": storage("Long", [-1, 6]), "numElements": 6}, version=2),
    ]
    extra = {
        1: "text \u00e9", 2: b"\xff\x00raw", "": "", "pi": 3.25, "no": False, "big": 1e300,
        "byte": tensor("Byte", [4], storage("Byte", [0, 10, 200, 255])), "none": storage("Double", []),
        "half": tensor("Half", [3], storage("Half", ramp(3))), "ints": tensor("CudaInt", [2], storage("CudaInt", [-7, 7])),
        "cuda": tensor("Cuda", [2], storage("Cuda", [1.5, -2.5])),
        "double": tensor("Double", [2, 1], storage("Double", [0.1, float("inf")])),
        "vec": Obj("tds.Vec", body=lambda w: (w.scalars("l", [2]), w.write("a"), w.write(2))),
        "hash": Obj("tds.Hash", body=lambda w: (w.scalars("l", [1]), w.write("k"), w.write(True))),
        "old": Obj("my.Old", {"a": 1}, version=0),
        "call": Function(b"\x1bLJ\x02\n not real bytecode", [{"name": "x", "id": 1, "value": 5}]),
    }  # fmt: skip
    root = Obj("nn.Sequential", {"modules": layers, "train": False, "extra": extra})
    extra["root"] = root  # a cycle
    return root


def gmodel():
    """nngraph: input -> split in two -> Linear(a), Tanh(b) -> CSubTable(a, b), fed in reverse order."""
    datas = [{"mapindex": {}, "name": name} for name in ("in", "s1", "s2", "fc", "tanh", "sub", "out")]
    start, s1, s2, fc, tanh, sub, out = datas
    modules = [Obj("nn.Linear", {"weight": tensor("Float", [1, 2], storage("Float", ramp(2)))}), Obj("nn.Tanh", {}), Obj("nn.CSubTable", {})]
    s1["selectindex"], s2["selectindex"] = 1, 2
    fc["module"], tanh["module"], sub["module"] = modules

    def feeds(child, *parents):
        pairs = [(i, p) for i, p in enumerate(parents, 1)] + [(p, i) for i, p in enumerate(parents, 1)]
        child["mapindex"] = Pairs(pairs)

    feeds(s1, start), feeds(s2, start), feeds(fc, s1), feeds(tanh, s2), feeds(sub, fc, tanh), feeds(out, sub)
    nodes = [Obj("nngraph.Node", {"data": data, "id": i}) for i, data in enumerate(datas, 1)]
    for parent, children in ((0, (1, 2)), (1, (3,)), (2, (4,)), (3, (5,)), (4, (5,)), (5, (6,)), (6, ())):
        nodes[parent].fields["children"] = [nodes[child] for child in children]
    order = [nodes[i] for i in (0, 2, 4, 1, 3, 5, 6)]
    return Obj("nn.gModule", {"nInputs": 2, "innode": nodes[0], "outnode": Obj("nngraph.Node", {"data": out, "children": [nodes[5]]}),
                              "forwardnodes": order, "modules": modules})


class Pairs:
    """A table given as pairs, for keys that are tables."""

    def __init__(self, pairs):
        self.pairs = pairs

    def items(self):
        return self.pairs


def dump(value, **options):
    writer = Writer(**options)
    writer.write(value)
    return bytes(writer.out)


if __name__ == "__main__":
    target = Path(sys.argv[1])
    target.mkdir(parents=True, exist_ok=True)
    (target / "tiny.t7").write_bytes(dump(model()))
    (target / "tiny_ascii.t7").write_bytes(dump(model(), ascii=True))
    (target / "gmodule.t7").write_bytes(dump(gmodel()))
