import hashlib
import struct
from pathlib import Path

import mxnet as mx
import numpy as np

dense = mx.nd.arange(6).reshape((2, 3))
row = mx.nd.sparse.row_sparse_array(([[1, 2, 3]], [1]), shape=(3, 3))
csr = mx.nd.sparse.csr_matrix(([1, 2, 3], [0, 2, 1], [0, 2, 2, 3]), shape=(3, 3))
mx.nd.save("tiny-0000.params", {"arg:weight": dense, "aux:rows": row, "aux:csr": csr})
arg = mx.sym.Variable("data")
weight = mx.sym.Variable("weight")
mx.sym.elemwise_add(arg, weight, name="sum").save("tiny-symbol.json")
v1 = struct.pack("<QQQIi2qiii", 0x112, 0, 1, 0xF993FAC8, 2, 2, 3, 1, 0, 0)
Path("dense-v1.params").write_bytes(v1 + dense.asnumpy().tobytes() + bytes(8))
with mx.np_shape(True):
    scalar = mx.nd.array(42, dtype="int32")
    mx.nd.save("scalar-v3.params", [scalar])
    assert mx.nd.load("scalar-v3.params")[0].asnumpy().item() == 42
assert np.array_equal(mx.nd.load("dense-v1.params")[0].asnumpy(), dense.asnumpy())

values = mx.nd.load("tiny-0000.params")
for key, value in values.items():
    data = value.asnumpy() if value.stype == "default" else value.data.asnumpy()
    print(key, value.shape, value.dtype, value.stype, hashlib.sha256(data.tobytes()).hexdigest())
for file in ("tiny-0000.params", "tiny-symbol.json", "scalar-v3.params", "dense-v1.params"):
    data = Path(file).read_bytes()
    print(file, len(data), hashlib.sha256(data).hexdigest())
