"""DL4J constants and pure layout helpers (docs/formats/FORMAT-dl4j.md; evidence levels in comments)."""

from __future__ import annotations

import json
import struct
from typing import Any, Dict, List, Optional, Tuple

MEMBER_CONFIG = "configuration.json"          # E4: ModelSerializer entry names
MEMBER_COEFFICIENTS = "coefficients.bin"
MEMBER_UPDATER = "updaterState.bin"
MEMBER_NORMALIZER = "normalizer.bin"
MEMBER_PREPROCESSOR = "preprocessor.bin"
MEMBER_NO_PARAMS = "noParams.marker"
ARRAY_MEMBERS = (MEMBER_COEFFICIENTS, MEMBER_UPDATER)

# Allocation-mode strings that write 32-bit lengths (E4 JAVACPP on 4 samples; others from BaseDataBuffer, E1).
NARROW_ALLOC = ("DIRECT", "HEAP", "JAVACPP")
WIDE_ALLOC = ("LONG_SHAPE", "MIXED_DATA_TYPES")
ALLOC_MODES = NARROW_ALLOC + WIDE_ALLOC

# ND4J element type -> (registry dtype, bytes).  E4 for FLOAT/DOUBLE/INT, E1 for the rest (BaseDataBuffer.write).
ND4J_TYPES: Dict[str, Tuple[str, int]] = {
    "FLOAT": ("F32", 4),
    "DOUBLE": ("F64", 8),
    "HALF": ("F16", 2),
    "BFLOAT16": ("BF16", 2),
    "INT": ("I32", 4),
    "LONG": ("I64", 8),
    "SHORT": ("I16", 2),
    "BYTE": ("I8", 1),
    "UBYTE": ("U8", 1),
    "UINT16": ("U16", 2),
    "UINT32": ("U32", 4),
    "UINT64": ("U64", 8),
    "BOOL": ("BOOL", 1),
}
SHAPE_TYPES = {"INT": 4, "LONG": 8}

MAX_RANK = 32                      # hostile-input bound on shape-info rank
MAX_UTF = 64                       # alloc/type strings are short
MAX_HEADER_BYTES = 2 * (2 + MAX_UTF + 8 + 2 + MAX_UTF) + 8 * (2 * MAX_RANK + 4)
MAX_CONFIG_BYTES = 256 << 20       # configuration.json is read whole (to json.loads)


class NeedMore(Exception):
    """The header buffer is too short; ``needed`` is a lower bound of the bytes required."""

    def __init__(self, needed: int) -> None:
        super().__init__(needed)
        self.needed = needed


def _utf(buf: bytes, pos: int) -> Tuple[str, int]:
    if len(buf) < pos + 2:
        raise NeedMore(pos + 2)
    (n,) = struct.unpack_from(">H", buf, pos)
    if n > MAX_UTF:
        raise ValueError(f"string length {n} at {pos}")
    if len(buf) < pos + 2 + n:
        raise NeedMore(pos + 2 + n)
    try:
        return buf[pos + 2 : pos + 2 + n].decode("ascii"), pos + 2 + n
    except UnicodeDecodeError as exc:
        raise ValueError("non-ASCII string in ND4J header") from exc


def _buffer_head(buf: bytes, pos: int) -> Tuple[str, int, str, int]:
    alloc, pos = _utf(buf, pos)
    if alloc not in ALLOC_MODES:
        raise ValueError(f"unknown allocation mode {alloc!r}")
    width = 4 if alloc in NARROW_ALLOC else 8
    if len(buf) < pos + width:
        raise NeedMore(pos + width)
    (count,) = struct.unpack_from(">i" if width == 4 else ">q", buf, pos)
    if count < 0:
        raise ValueError(f"negative element count {count}")
    kind, pos = _utf(buf, pos + width)
    return alloc, count, kind, pos


def parse_array_header(buf: bytes) -> Dict[str, Any]:
    """Parse an ND4J array header (``Nd4j.write``): shape buffer, then the data buffer header.

    Returns ``alloc, shape_type, shape_info, rank, shape, stride, extras, ews, order, data_alloc, count, type,
    dtype, elem_size, data_offset``; ``dtype`` is ``None`` for an element type with no registry mapping.
    Raises ``NeedMore`` (short buffer) or ``ValueError`` (not an ND4J array).
    """
    alloc, count, shape_type, pos = _buffer_head(buf, 0)
    if shape_type not in SHAPE_TYPES:
        raise ValueError(f"shape buffer type {shape_type!r}")
    if not 4 <= count <= 2 * MAX_RANK + 4:
        raise ValueError(f"shape-info length {count}")
    width = SHAPE_TYPES[shape_type]
    end = pos + count * width
    if len(buf) < end:
        raise NeedMore(end)
    info = list(struct.unpack_from(">%d%s" % (count, "i" if width == 4 else "q"), buf, pos))
    rank = info[0]
    if not 0 <= rank <= MAX_RANK or count != 2 * rank + 4:   # E3 (Shape.shapeInfoLength)
        raise ValueError(f"shape-info length {count} does not match rank {rank}")
    order = info[-1]
    if order not in (0x63, 0x66):
        raise ValueError(f"order char {order:#x}")
    data_alloc, n, kind, data_off = _buffer_head(buf, end)
    out = {
        "alloc": alloc,
        "shape_type": shape_type,
        "shape_info": info,
        "rank": rank,
        "shape": info[1 : 1 + rank],
        "stride": info[1 + rank : 1 + 2 * rank],
        "extras": info[-3],
        "ews": info[-2],
        "order": chr(order),
        "data_alloc": data_alloc,
        "count": n,
        "type": kind,
        "data_offset": data_off,
    }
    mapped = ND4J_TYPES.get(kind)
    out["dtype"], out["elem_size"] = mapped if mapped else (None, None)
    return out


# ----- per-layer parameter layout -------------------------------------------------------------------------------

def _short(cls: Any) -> str:
    return str(cls).rsplit(".", 1)[-1]


def layer_class(layer: Any) -> Optional[str]:
    """Short class name of a layer object (``@class``, or the legacy wrapper-object key)."""
    if not isinstance(layer, dict):
        return None
    if "@class" in layer:
        return _short(layer["@class"])
    if len(layer) == 1:
        (key,) = layer
        return key[:1].upper() + key[1:]
    return None


def layer_body(layer: Any) -> Dict[str, Any]:
    if isinstance(layer, dict) and "@class" not in layer and len(layer) == 1:
        inner = next(iter(layer.values()))
        return inner if isinstance(inner, dict) else {}
    return layer if isinstance(layer, dict) else {}


NO_PARAM_LAYERS = frozenset({
    "ActivationLayer", "SubsamplingLayer", "Subsampling1DLayer", "ZeroPaddingLayer", "ZeroPadding1DLayer",
    "Cropping2D", "Cropping1D", "GlobalPoolingLayer", "Upsampling2D", "Upsampling1D", "DropoutLayer",
    "Yolo2OutputLayer", "LossLayer", "LocalResponseNormalization", "SpaceToDepthLayer",
})   # E3: sizes of these are 0 in the 4 samples' totals


def _int(body: Dict[str, Any], *keys: str) -> int:
    for key in keys:
        value = body.get(key)
        if isinstance(value, int) and not isinstance(value, bool) and value >= 0:
            return value
    raise ValueError(f"missing {keys[0]}")


def layer_params(layer: Any) -> Optional[List[Tuple[str, List[int], str]]]:
    """``[(param, shape, order)]`` in vector order, or ``None`` when the layer type has no layout rule.

    ``order`` is the storage order of the slice (``c``/``f``/``-``). A layer with no parameters gives ``[]``.
    Raises ``ValueError`` for a layer whose configuration lacks the sizes.
    """
    kind = layer_class(layer)
    body = layer_body(layer)
    if kind in NO_PARAM_LAYERS:
        return []
    if kind in ("DenseLayer", "OutputLayer"):    # DefaultParamInitializer: W then b (E3 total)
        n_in, n_out = _int(body, "nin", "nIn"), _int(body, "nout", "nOut")
        out = [("W", [n_in, n_out], "f")]
        if body.get("hasBias", True):
            out.append(("b", [n_out], "-"))
        return out
    if kind in ("ConvolutionLayer", "Convolution2D"):   # bias first, then W [out,in,kH,kW] (E3 total; order from source)
        n_in, n_out = _int(body, "nin", "nIn"), _int(body, "nout", "nOut")
        k = body.get("kernelSize")
        if not (isinstance(k, list) and len(k) == 2 and all(isinstance(i, int) and i >= 0 for i in k)):
            raise ValueError("missing kernelSize")
        out = [("b", [n_out], "-")] if body.get("hasBias", True) else []
        return out + [("W", [n_out, n_in, k[0], k[1]], "c")]
    if kind == "BatchNormalization":                    # gamma, beta, mean, var (E3 total; order E1)
        n = _int(body, "nout", "nOut")
        names = ("mean", "var") if body.get("lockGammaBeta") else ("gamma", "beta", "mean", "var")
        return [(p, [n], "-") for p in names]
    if kind == "SeparableConvolution2D":                # sizes E3 (3 samples); internal order unknown -> one slice
        n_in, n_out = _int(body, "nin", "nIn"), _int(body, "nout", "nOut")
        k = body.get("kernelSize")
        if not (isinstance(k, list) and len(k) == 2 and all(isinstance(i, int) and i >= 0 for i in k)):
            raise ValueError("missing kernelSize")
        mult = body.get("depthMultiplier", 1)
        total = n_in * mult * k[0] * k[1] + n_in * mult * n_out + (n_out if body.get("hasBias", True) else 0)
        return [("params", [total], "-")]
    return None


def summarize_config(raw: bytes) -> Dict[str, Any]:
    """Decode ``configuration.json`` into a layer list (no tensor data involved).

    ``kind`` is ``ComputationGraph`` (``vertices``), ``MultiLayerNetwork`` (``confs``) or ``unknown``.
    ``layers`` entries: ``{index, name, vertex, class, layer, params | None, error?}`` in parameter-vector order.
    """
    try:
        cfg = json.loads(raw.decode("utf-8"))
    except (ValueError, RecursionError) as exc:
        return {"kind": "unknown", "error": f"configuration.json is not JSON: {exc}", "layers": []}
    if not isinstance(cfg, dict):
        return {"kind": "unknown", "error": "configuration.json is not an object", "layers": []}
    out: Dict[str, Any] = {"keys": list(cfg), "layers": []}
    entries: List[Tuple[str, str, Any]] = []        # (name, vertex class, layer object)
    if isinstance(cfg.get("vertices"), dict):
        out["kind"] = "ComputationGraph"
        out["inputs"] = cfg.get("networkInputs")
        out["outputs"] = cfg.get("networkOutputs")
        out["vertex_inputs"] = cfg.get("vertexInputs")
        names = list(cfg["vertices"])
        order = cfg.get("topologicalOrderStr")
        if isinstance(order, list) and sorted(x for x in order if x in cfg["vertices"]) == sorted(names):
            names = [x for x in order if x in cfg["vertices"]]
            out["order_source"] = "topologicalOrderStr"
        else:
            out["order_source"] = "vertices"
        for name in names:
            vertex = cfg["vertices"][name]
            vcls = layer_class(vertex) if isinstance(vertex, dict) else None
            layer = None
            if isinstance(vertex, dict):
                body = layer_body(vertex)
                layer = (body.get("layerConf") or {}).get("layer") if isinstance(body.get("layerConf"), dict) else None
            entries.append((name, vcls or "?", layer))
    elif isinstance(cfg.get("confs"), list):
        out["kind"] = "MultiLayerNetwork"
        out["order_source"] = "confs"
        for i, conf in enumerate(cfg["confs"]):
            layer = conf.get("layer") if isinstance(conf, dict) else None
            name = (layer_body(layer).get("layerName") if layer else None) or str(i)
            entries.append((name, "Layer", layer))
    else:
        out["kind"] = "unknown"
        return out
    for i, (name, vcls, layer) in enumerate(entries):
        item: Dict[str, Any] = {"index": i, "name": name, "vertex": vcls, "class": layer_class(layer), "params": None}
        if layer is not None:
            try:
                item["params"] = layer_params(layer)
            except ValueError as exc:
                item["error"] = str(exc)
        else:
            item["params"] = []                      # non-layer vertex (merge, element-wise, ...): no parameters
        out["layers"].append(item)
    return out


def plan_tensors(layers: List[Dict[str, Any]], total: Optional[int]) -> Tuple[List[Dict[str, Any]], Optional[str]]:
    """Slice the parameter vector (``total`` elements) by layer.  Returns ``(slices, problem)``.

    Slices are produced only when every layer has a layout rule and the sizes add up to ``total`` (E3); otherwise
    ``slices`` is empty and ``problem`` says why.
    """
    slices: List[Dict[str, Any]] = []
    cursor = 0
    for layer in layers:
        if layer.get("error"):
            return [], f"layer {layer['name']!r}: {layer['error']}"
        params = layer.get("params")
        if params is None:
            return [], f"layer {layer['name']!r} ({layer.get('class')}) has no parameter layout rule"
        for param, shape, order in params:
            count = 1
            for dim in shape:
                count *= dim
            slices.append({"name": f"{layer['name']}.{param}", "layer": layer["name"], "param": param,
                           "shape": shape, "elem_count": count, "elem_offset": cursor, "order": order})
            cursor += count
    if total is not None and cursor != total:
        return [], f"layer sizes add up to {cursor} elements, coefficients.bin holds {total}"
    return slices, None
