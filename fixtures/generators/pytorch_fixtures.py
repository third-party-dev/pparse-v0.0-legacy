"""Writes the pytorch fixtures without torch: python3 generators/pytorch_fixtures.py  (standard library; deterministic).
torch-sd.pt: a state_dict (OrderedDict of tensors: float32, float16, int64, bool, two views of one storage with
an offset and a stride) and a training-checkpoint style dict around it;
torch-module.pt: a pickled module tree (BUILD with _parameters, _buffers, _modules, a parameter wrapped in
_rebuild_parameter);
torch-v3.pt: _rebuild_tensor_v3 over an UntypedStorage (float8_e4m3fn, uint16) next to a float32 tensor.
The layout is torch's: the pickle persistent ids are ('storage', <storage class>, key, location, numel), members
are stored (not compressed) under '<archive>/', protocol 2."""
import collections
import os
import pickle
import struct
import sys
import types
import zipfile

HERE = os.path.dirname(os.path.abspath(__file__))
OUT = os.path.join(HERE, "..")


def module(name):
    m = types.ModuleType(name)
    sys.modules[name] = m
    return m


torch = module("torch")
utils = module("torch._utils")
nn = module("torch.nn")
modules = module("torch.nn.modules")
linear = module("torch.nn.modules.linear")
parameter = module("torch.nn.parameter")


def storage_class(name):
    c = type(name, (), {})
    c.__module__ = "torch"
    setattr(torch, name, c)
    return c


STORAGES = {n: storage_class(n) for n in ["FloatStorage", "HalfStorage", "LongStorage", "BoolStorage", "UntypedStorage"]}


class DType:
    def __init__(self, name):
        self.name = name
        self.__module__ = "torch"

    def __reduce__(self):
        return self.name


for n in ["float8_e4m3fn", "uint16", "float32"]:
    setattr(torch, n, DType(n))


def _rebuild_tensor_v2(*a):
    pass


def _rebuild_tensor_v3(*a):
    pass


def _rebuild_parameter(*a):
    pass


for f in (_rebuild_tensor_v2, _rebuild_tensor_v3):
    f.__module__ = "torch._utils"
    setattr(utils, f.__name__, f)
_rebuild_parameter.__module__ = "torch._utils"
utils._rebuild_parameter = _rebuild_parameter


class Storage:
    def __init__(self, cls, data, numel):
        self.cls, self.data, self.numel = cls, data, numel


class Tensor:
    def __init__(self, storage, offset, size, stride, dtype=None, param=False):
        self.s, self.offset, self.size, self.stride, self.dtype, self.param = storage, offset, size, stride, dtype, param

    def __reduce__(self):
        if self.dtype is not None:
            t = (_rebuild_tensor_v3, (self.s, self.offset, self.size, self.stride, False, collections.OrderedDict(), self.dtype))
        else:
            t = (_rebuild_tensor_v2, (self.s, self.offset, self.size, self.stride, False, collections.OrderedDict()))
        if self.param:
            return (_rebuild_parameter, (self.inner(), True, collections.OrderedDict()))
        return t

    def inner(self):
        return Tensor(self.s, self.offset, self.size, self.stride, self.dtype)


class Linear:
    pass


Linear.__module__ = "torch.nn.modules.linear"
linear.Linear = Linear


class P(pickle.Pickler):
    def __init__(self, f, keys):
        super().__init__(f, protocol=2)
        self.keys = keys

    def persistent_id(self, obj):
        if isinstance(obj, Storage):
            key = str(len(self.keys))
            self.keys[key] = obj
            return ("storage", obj.cls, key, "cpu", obj.numel)
        return None


def save(path, obj, prefix="archive"):
    import io

    keys = collections.OrderedDict()
    buf = io.BytesIO()
    P(buf, keys).dump(obj)
    with zipfile.ZipFile(path, "w", zipfile.ZIP_STORED) as z:
        def put(name, data):
            zi = zipfile.ZipInfo("%s/%s" % (prefix, name), (1980, 1, 1, 0, 0, 0))
            zi.compress_type = zipfile.ZIP_STORED
            z.writestr(zi, data)
        put("data.pkl", buf.getvalue())
        put("byteorder", b"little")
        for k, s in keys.items():
            put("data/" + k, s.data)
        put("version", b"3\n")


def f32(*v):
    return struct.pack("<%df" % len(v), *v)


def make():
    fl = lambda n: Storage(STORAGES["FloatStorage"], f32(*[float(i) for i in range(n)]), n)
    shared = fl(12)
    sd = collections.OrderedDict()
    sd["embed.weight"] = Tensor(fl(6), 0, (2, 3), (3, 1))
    sd["layers.0.w"] = Tensor(shared, 0, (3, 4), (4, 1))
    sd["layers.0.w_t"] = Tensor(shared, 0, (4, 3), (1, 4))  # a transposed view of the same storage
    sd["layers.0.tail"] = Tensor(shared, 8, (4,), (1,))  # offset into the storage
    sd["h"] = Tensor(Storage(STORAGES["HalfStorage"], bytes(range(8)), 4), 0, (4,), (1,))
    sd["ids"] = Tensor(Storage(STORAGES["LongStorage"], struct.pack("<3q", 1, 2, 3), 3), 0, (3,), (1,))
    sd["mask"] = Tensor(Storage(STORAGES["BoolStorage"], b"\x01\x00\x01", 3), 0, (3,), (1,))
    save(os.path.join(OUT, "torch-sd.pt"), sd, "torch-sd")
    ckpt = {"epoch": 3, "loss": 0.5, "model_state_dict": sd, "optimizer": {"state": {}, "param_groups": [{"lr": 0.1}]}}
    save(os.path.join(OUT, "torch-ckpt.pt"), ckpt, "torch-ckpt")

    lin = Linear()
    lin.__dict__.update(
        training=True,
        _parameters=collections.OrderedDict(
            weight=Tensor(fl(6), 0, (2, 3), (3, 1), param=True), bias=Tensor(fl(2), 0, (2,), (1,), param=True)
        ),
        _buffers=collections.OrderedDict(),
        _modules=collections.OrderedDict(),
    )
    root = Linear()
    root.__dict__.update(training=True, _parameters=collections.OrderedDict(), _buffers=collections.OrderedDict(), _modules=collections.OrderedDict(fc=lin))
    save(os.path.join(OUT, "torch-module.pt"), root, "torch-module")

    u = lambda n: Storage(STORAGES["UntypedStorage"], bytes(range(n)), n)
    v3 = collections.OrderedDict()
    v3["q"] = Tensor(u(6), 0, (2, 3), (3, 1), dtype=torch.float8_e4m3fn)
    v3["u16"] = Tensor(u(8), 1, (3,), (1,), dtype=torch.uint16)
    v3["f"] = Tensor(fl(2), 0, (2,), (1,))
    save(os.path.join(OUT, "torch-v3.pt"), v3, "torch-v3")


if __name__ == "__main__":
    make()
