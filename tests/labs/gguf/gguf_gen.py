"""Generate controlled GGUF samples with gguf-py (lab only). Usage: python gguf_gen.py OUTDIR"""
import os
import sys

import numpy as np
import gguf
from gguf.constants import GGML_QUANT_SIZES, GGMLQuantizationType as T

out = sys.argv[1]
os.makedirs(out, exist_ok=True)


def base(w):
    w.add_name("lab")
    w.add_uint8("t.u8", 7); w.add_int8("t.i8", -7); w.add_uint16("t.u16", 700); w.add_int16("t.i16", -700)
    w.add_uint32("t.u32", 70000); w.add_int32("t.i32", -70000); w.add_float32("t.f32", 1.5); w.add_bool("t.bool", True)
    w.add_string("t.str", "hello"); w.add_string("t.empty", "")
    w.add_uint64("t.u64", 1 << 40); w.add_int64("t.i64", -(1 << 40)); w.add_float64("t.f64", 2.25)
    w.add_array("t.arr_i32", [1, 2, 3]); w.add_array("t.arr_str", ["a", "bc"]); w.add_array("t.arr_empty", [])
    w.add_array("t.arr_nested", [[1, 2], [3]])


def write(w):
    w.write_header_to_file(); w.write_kv_data_to_file(); w.write_tensors_to_file(); w.close()


# 1. plain f32/f16/i32 small, default alignment, one tensor whose size is not a multiple of 32
w = gguf.GGUFWriter(f"{out}/plain.gguf", "llama")
base(w)
w.add_tensor("a", np.arange(6, dtype=np.float32).reshape(2, 3))
w.add_tensor("b", np.arange(5, dtype=np.float16))
w.add_tensor("c", np.arange(4, dtype=np.int32))
write(w)

# 2. alignment 64
w = gguf.GGUFWriter(f"{out}/align64.gguf", "llama")
w.add_custom_alignment(64)
w.add_tensor("a", np.arange(3, dtype=np.float32)); w.add_tensor("b", np.arange(70, dtype=np.float32))
write(w)

# 3. big endian
w = gguf.GGUFWriter(f"{out}/bigendian.gguf", "llama", endianess=gguf.GGUFEndian.BIG)
base(w)
w.add_tensor("a", np.arange(6, dtype=np.float32).reshape(2, 3))
write(w)

# 4. every quant type gguf-py knows, as raw bytes: 2 rows x one block (or 256 elems for plain types)
w = gguf.GGUFWriter(f"{out}/allquant.gguf", "llama")
w.add_quantization_version(2)
for t, (be, bb) in sorted(GGML_QUANT_SIZES.items(), key=lambda x: x[0].value):
    cols = be if be > 1 else 8
    raw = np.frombuffer(bytes((i * 7 + t.value) & 0xFF for i in range(2 * (cols // be) * bb)), dtype=np.uint8).reshape(2, (cols // be) * bb)
    w.add_tensor(f"q.{t.name}", raw, raw_dtype=t)
write(w)

# 5. split shards (2 tensors per shard)
w = gguf.GGUFWriter(f"{out}/split.gguf", "llama", split_max_tensors=2)
base(w)
for i in range(5):
    w.add_tensor(f"t{i}", np.full((4,), i, dtype=np.float32))
w.write_header_to_file(); w.write_kv_data_to_file(); w.write_tensors_to_file(); w.close()

# 6. zero tensors (vocab-only style)
w = gguf.GGUFWriter(f"{out}/notensors.gguf", "llama")
base(w)
write(w)
print(sorted(os.listdir(out)))
