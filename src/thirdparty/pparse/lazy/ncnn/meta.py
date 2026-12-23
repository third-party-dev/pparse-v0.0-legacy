"""ncnn constants, the text parameter grammar and the per-layer weight plan. See docs/formats/FORMAT-ncnn.md.

The ``.bin`` has no table: which buffers it holds, in which order and how large, follows from each layer's
type and parameters (``src/layer/<type>.cpp``, ``load_model``). ``weight_plan`` is that knowledge.
"""

from __future__ import annotations

import re
from typing import Any, Dict, List, NamedTuple, Optional, Sequence, Tuple

from thirdparty.pparse.lazy.ncnn.layers import LAYER_TYPES

MAGIC = 7767517  # 0x007685DD; the text form spells it in decimal
MAX_COUNT = 1_000_000  # net.cpp max_net_count
MAX_PARAM_ID = 32  # paramdict.h NCNN_MAX_PARAM_COUNT
MAX_STRING = 255
MAX_LINE = 1 << 20
CUSTOM_BIT = 1 << 8  # layer_type.h
PARAM_END = -233
ARRAY_BASE = -23300
STRING_BASE = -23400

# The flag word before a buffer loaded with type 0 (modelbin.cpp): tag -> (dtype, bytes per element).
FLAGS = {
    0x00000000: ("F32", 4),
    0x0002C056: ("F32", 4),
    0x01306B47: ("F16", 2),
    0x01348B83: ("BF16", 2),
    0x000D4B38: ("I8", 1),
}
PALETTE_BYTES = 256 * 4  # any other flag: a table of 256 float32, then one u8 index per element


def align4(n: int) -> int:
    return (n + 3) & ~3


def type_name(index: int) -> str:
    """The layer type of a ``.param.bin`` type index."""
    if index & CUSTOM_BIT:
        return f"custom{index & ~CUSTOM_BIT}"
    return LAYER_TYPES[index] if 0 <= index < len(LAYER_TYPES) else f"type{index}"


# ----- text parameters -----

_INT = re.compile(r"[+-]?\d+\Z")
_FLOAT = re.compile(r"[+-]?(?:\d+\.?\d*|\.\d+)(?:[eE][+-]?\d+)?\Z")


def number(text: str) -> Any:
    """An int or float as ncnn spells it (a point or exponent makes a float); other text is returned unchanged."""
    if _INT.match(text):
        return int(text)
    return float(text) if _FLOAT.match(text) else text


def text_param(token: str) -> Tuple[str, Any]:
    """``key=value`` -> ``(id, value)``; ``-23303=2,1,2`` and ``3=1,2`` are both the array of parameter 3."""
    key, equals, value = token.partition("=")
    if not equals or not key:
        raise ValueError(f"not a key=value parameter: {token!r}")
    if not _INT.match(key):
        return key, value  # PNNX: named parameters, @attributes, #shapes, $input names
    index = int(key)
    if index <= ARRAY_BASE:
        items = value.split(",")
        count, items = number(items[0]), items[1:]
        if count != len(items):
            raise ValueError(f"array parameter {token[:80]!r} does not hold {count} elements")
        return str(ARRAY_BASE - index), [number(item) for item in items]
    if value[:1] == '"' and value[-1:] == '"' and len(value) > 1:
        return key, value[1:-1]
    if "," in value and not value[:1].isalpha():
        return key, [number(item) for item in value.split(",") if item]
    return key, number(value)


def split_line(text: str) -> List[str]:
    """Tokens of a layer line; a quoted string value keeps its spaces."""
    if '="' not in text:
        return text.split()
    return re.findall(r'[^\s="]+="[^"]*"|\S+', text)


# ----- weights -----


class Buffer(NamedTuple):
    """One weight buffer. ``dtype`` ``None``: a flag word gives the type; otherwise the bytes follow directly."""

    name: str
    shape: Tuple[int, ...]  # outermost dimension first
    dtype: Optional[str] = None
    row_bytes: Optional[int] = None  # bit-packed rows: bytes per row

    @property
    def elements(self) -> int:
        count = 1
        for dim in self.shape:
            count *= dim
        return count


SIZES = {"F32": 4, "F16": 2, "BF16": 2, "I8": 1}


def stored_bytes(buffer: Buffer) -> int:
    """Bytes of an unflagged buffer, padding excluded."""
    if buffer.row_bytes is not None:
        return buffer.elements // buffer.shape[-1] * buffer.row_bytes if buffer.shape[-1] else 0
    return buffer.elements * SIZES[buffer.dtype or "F32"]


def flagged_layout(tag: int, elements: int) -> Tuple[str, int, int]:
    """``(dtype, bytes before the elements, element bytes)`` of a type 0 buffer after its flag word."""
    if tag in FLAGS:
        dtype, width = FLAGS[tag]
        return dtype, 0, elements * width
    # ModelBin adds the four flag bytes: only an all-zero word means raw float32.
    return "U8", PALETTE_BYTES, elements


class Params:
    """``ParamDict.get`` with an int default: missing, float and string values give the default."""

    def __init__(self, params: Dict[str, Any]) -> None:
        self.params = params

    def __call__(self, index: int, default: int = 0) -> int:
        value = self.params.get(str(index), default)
        return value if isinstance(value, int) else default


def _f32(name: str, *shape: int) -> Buffer:
    return Buffer(name, shape, "F32")


def _packed(name: str, rows: int, columns: int, bits: int) -> Buffer:
    return Buffer(name, (rows, columns), f"I{bits}", (columns * bits + 7) // 8)


def _split(size: int, *outer: int) -> Tuple[int, ...]:
    """``outer + (size / product(outer),)``; one flat dimension when that does not divide."""
    count = 1
    for dim in outer:
        count *= dim
    return (*outer, size // count) if count and size % count == 0 else (size,)


def _conv(kind: str, get: Params) -> List[Buffer]:
    rank = 1 if kind.endswith("1D") else 3 if kind.endswith("3D") else 2
    transposed = kind.startswith("Deconvolution")
    if rank < 3 and get(28 if transposed else 19):
        return []  # dynamic_weight: the kernel is an input
    outputs, width = get(0), get(1)
    kernel = [width] if rank == 1 else [get(11, width), width] if rank == 2 else [get(21, width), get(11, width), width]
    size, area = get(6), outputs
    for dim in kernel:
        area *= dim
    shape = (outputs, size // area, *kernel) if area > 0 and size % area == 0 else (size,)
    buffers = [Buffer("weight", shape)]
    if get(5):
        buffers.append(_f32("bias", outputs))
    term = get(8) if kind in ("Convolution", "ConvolutionDepthWise") else 0
    if kind == "Convolution" and term:
        buffers += [_f32("weight_int8_scales", outputs), _f32("bottom_int8_scale", 1)]
    elif term in (1, 101, 2, 102):
        buffers += [_f32("weight_int8_scales", get(7, 1) if term in (1, 101) else 1), _f32("bottom_int8_scale", 1)]
    if term > 100:
        buffers.append(_f32("top_int8_scale", 1))
    return buffers


def _recurrent(kind: str, get: Params) -> List[Buffer]:
    outputs, size = get(0), get(1)
    directions = 2 if get(2) == 2 else 1
    gates = {"RNN": 1, "GRU": 3, "LSTM": 4}[kind]
    hidden = get(3, outputs) if kind == "LSTM" else outputs
    rows = hidden * gates
    if directions * rows <= 0:
        raise ValueError(f"{kind} without outputs")
    inputs = size // directions // rows
    buffers = [
        Buffer("weight_xc", (directions, rows, inputs)),
        Buffer("bias_c", (directions, 1 if kind == "RNN" else 4, hidden)),
        Buffer("weight_hc", (directions, rows, outputs)),
    ]
    if hidden != outputs:
        buffers.append(Buffer("weight_hr", (directions, outputs, hidden)))
    if get(8):
        buffers += [_f32("weight_xc_int8_scales", directions, rows), _f32("weight_hc_int8_scales", directions, rows)]
    return buffers


def _block_format(term: int) -> Optional[Tuple[int, int, bool]]:
    """``quantize_term`` 4xx/6xx/8xx -> (bits, block size, has input scales); ``None`` for other values."""
    bits, form, block = term // 100, term % 100 // 10, term % 10
    return (bits, 32 << block, form == 1) if bits in (4, 6, 8) and form <= 1 and block <= 2 else None


def _attention(get: Params) -> List[Buffer]:
    dim = get(0)
    if dim <= 0:
        raise ValueError("MultiHeadAttention without embed_dim")
    qdim = get(2) // dim
    sides = [("q", dim, qdim), ("k", dim, get(3, dim)), ("v", dim, get(4, dim)), ("out", qdim, dim)]
    term = get(18)
    block = _block_format(term)
    buffers = []
    for name, rows, columns in sides:
        buffers.append(_packed(f"{name}_weight", rows, columns, block[0]) if block else Buffer(f"{name}_weight", (rows, columns)))
        buffers.append(_f32(f"{name}_bias", rows))
    if block:
        size = block[1]
        buffers += [_f32(f"{name}_weight_scales", rows, (columns + size - 1) // size) for name, rows, columns in sides]
        if block[2]:
            buffers += [_f32(f"{name}_input_scales", columns) for name, _rows, columns in sides]
    elif term:
        buffers += [_f32(f"{name}_weight_int8_scales", dim) for name in "qkv"] + [_f32("out_weight_int8_scale", 1)]
    return buffers


def _gemm(get: Params) -> List[Buffer]:
    m, n, k, term = get(7), get(8), get(9), get(18)
    buffers = []
    block = _block_format(term) if term >= 400 else None
    if term >= 400 and block is None and term not in (900, 901, 902):
        raise ValueError(f"unknown Gemm quantize_term {term}")
    if get(4) == 1:
        buffers.append(Buffer("A", (k, m) if get(2) else (m, k)))
    if get(5) == 1:
        if not get(3):
            buffers.append(Buffer("B", (k, n)))
        elif term in (900, 901, 902):
            buffers.append(Buffer("B", (n, k), "I8"))
        else:
            buffers.append(_packed("B", n, k, block[0]) if block else Buffer("B", (n, k)))
    if get(6) == 1:
        shape = {0: (1,), 1: (m,), 2: (m, 1), 3: (m, n), 4: (1, n)}.get(get(10))
        if shape:
            buffers.append(Buffer("C", shape))
    if term == 900:
        buffers.append(Buffer("B_scales", (n, k // 32), "F16"))
    elif term in (901, 902):
        buffers.append(_f32("B_scales", n, 1))
    elif block:
        buffers.append(_f32("B_scales", n, (k - 1) // block[1] + 1))
        if block[2]:
            buffers.append(_f32("B_input_scales", k))
    elif term:
        if get(4) == 1:
            buffers.append(_f32("A_int8_scales", m))
        if get(5) == 1:
            buffers.append(_f32("B_int8_scale", 1))
    return buffers


def _embed(get: Params) -> List[Buffer]:
    outputs, size, term = get(0), get(3), get(18)
    if outputs <= 0:
        raise ValueError("Embed without outputs")
    shape = (size // outputs, outputs) if size % outputs == 0 else (size,)
    buffers = [Buffer("weight", shape, "I8" if term == 900 else None)]
    if get(2):
        buffers.append(_f32("bias", outputs))
    if term == 900:
        buffers.append(Buffer("weight_scales", (size // 32,), "F16"))
    elif term:
        buffers.append(_f32("weight_int8_scale", 1))
    return buffers


def _memory(get: Params) -> List[Buffer]:
    w, h, d, c, load = get(0), get(1), get(11), get(2), get(21, 1)
    shape = (c, d, h, w) if d else (c, h, w) if c else (h, w) if h else (w,) if w else None
    if shape is None:
        return []
    if load not in (0, 1, 3, 4, 6, 8):
        raise ValueError(f"unknown MemoryData load type {load}")
    return [Buffer("data", shape, {0: None, 1: "F32"}.get(load, "I8"))]


def _inner_product(get: Params) -> List[Buffer]:
    outputs = get(0)
    buffers = [Buffer("weight", _split(get(2), outputs))]
    if get(1):
        buffers.append(_f32("bias", outputs))
    if get(8):
        buffers += [_f32("weight_int8_scales", outputs), _f32("bottom_int8_scale", 1)]
    return buffers


def _affine(get: Params, size: int, term: int, *names: str) -> List[Buffer]:
    return [_f32(name, get(size)) for name in names] if get(term, 1) else []


def _sized(*items: Tuple[str, int, int, bool]) -> Any:
    """Plain float32 vectors: (name, id of the size, its default, load only when non-zero)."""

    def plan(get: Params) -> List[Buffer]:
        return [_f32(name, get(i, d)) for name, i, d, optional in items if get(i, d) or not optional]

    return plan


def _scale(get: Params) -> List[Buffer]:
    size = get(0)
    return [] if size == PARAM_END else [_f32("scale", size)] + ([_f32("bias", size)] if get(1) else [])


_PLANS = {
    "BatchNorm": lambda get: [_f32(name, get(0)) for name in ("slope", "mean", "variance", "bias")],
    "Bias": _sized(("bias", 0, 0, False)),
    "Embed": _embed,
    "Gemm": _gemm,
    "GroupNorm": lambda get: _affine(get, 1, 3, "gamma", "beta"),
    "InnerProduct": _inner_product,
    "InstanceNorm": lambda get: _affine(get, 0, 2, "gamma", "beta"),
    "LayerNorm": lambda get: _affine(get, 0, 2, "gamma", "beta"),
    "RMSNorm": lambda get: _affine(get, 0, 2, "gamma"),
    "MemoryData": _memory,
    "MultiHeadAttention": _attention,
    "Normalize": _sized(("scale", 3, 0, False)),
    "Padding": _sized(("per_channel_pad", 6, 0, True)),
    "PReLU": _sized(("slope", 0, 0, False)),
    "Quantize": _sized(("scale", 0, 1, False)),
    "Dequantize": _sized(("scale", 0, 1, False), ("bias", 1, 0, True)),
    "Requantize": _sized(("scale_in", 0, 1, False), ("scale_out", 1, 1, False), ("bias", 2, 0, True)),
    "Scale": _scale,
    # k2-fsa/sherpa-ncnn registers its own layers; this is the only one of them that has weights.
    "SimpleUpsample": lambda get: [Buffer("bias", (get(0), get(1)))],
}


def weight_plan(layer_type: str, params: Dict[str, Any]) -> List[Buffer]:
    """The buffers a layer reads from the ``.bin``, in order. Raises ``ValueError`` for impossible parameters."""
    get = Params(params)
    if layer_type.startswith(("Convolution", "Deconvolution")) or layer_type == "DeformableConv2D":
        buffers = _conv(layer_type.replace("DeformableConv2D", "Convolution2D"), get)
    elif layer_type in ("RNN", "GRU", "LSTM"):
        buffers = _recurrent(layer_type, get)
    elif layer_type in _PLANS:
        buffers = _PLANS[layer_type](get)
    else:
        return []
    for buffer in buffers:
        if any(dim < 0 for dim in buffer.shape) or buffer.elements >= 1 << 40:
            raise ValueError(f"impossible {layer_type} {buffer.name} shape {list(buffer.shape)}")
    return buffers


def is_pnnx(layer_type: str, params: Sequence[str]) -> bool:
    """PNNX graphs share the header but name their operators (``nn.Conv2d``) and parameters."""
    return "." in layer_type or any(key[:1] in "@#$" for key in params)


PNNX_DTYPES = {
    "f32": "F32", "f64": "F64", "f16": "F16", "bf16": "BF16", "i32": "I32", "i64": "I64", "i16": "I16", "i8": "I8",
    "u8": "U8", "bool": "BOOL", "c64": "C64", "c128": "C128", "c32": "C32",
}
_SIGNATURE = re.compile(r"\(([^)]*)\)(\w+)\Z")


def pnnx_type(text: str) -> Tuple[Optional[str], Optional[List[Optional[int]]]]:
    """``(1,?,3)f32`` -> ``("F32", [1, None, 3])``."""
    match = _SIGNATURE.match(text)
    if not match:
        return None, None
    dims = [int(d) if d.strip().isdigit() else None for d in match.group(1).split(",") if d.strip()]
    return PNNX_DTYPES.get(match.group(2)), dims
