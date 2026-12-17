"""Produce tiny tensor, cache and VM fixtures with CPU TVM 0.25.0."""

from pathlib import Path

import numpy as np
import tvm
from tvm.contrib import tvmjs

array = np.arange(6, dtype="float32").reshape(2, 3)
Path("modern.params").write_bytes(tvm.runtime.save_param_dict({"w": tvm.runtime.tensor(array)}))
tvmjs.dump_tensor_cache({"w": array}, "cache", encode_format="f32-to-bf16", show_progress=False)
builder = tvm.relax.ExecBuilder()
with builder.function("main", num_inputs=0):
    builder.emit_call("vm.builtin.copy", [tvm.runtime.tensor(array.flatten())], dst=builder.r(0))
    builder.emit_ret(builder.r(0))
builder.get().mod.write_to_file("constant.ro", "")
