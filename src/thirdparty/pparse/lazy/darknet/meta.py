#!/usr/bin/env python3

# darknet/meta.py

"""
Darknet constants, option accessors and the weights layout engine (pure: no I/O).

Evidence: docs/formats/FORMAT-darknet.md (every rule names its section there). The engine turns a parsed
``.cfg`` (a list of ``{"type", "options"}`` sections, ``[net]`` first) into one ``LayerSpec`` per layer:
shapes, the layer's inputs (for the graph) and the float32 tensors the ``.weights`` payload holds for it, in
file order. Layers Darknet would load that v1 cannot lay out raise ``UnsupportedFormatException`` (plan D5);
everything before them stays laid out because ``layers()`` is a generator.
"""

from __future__ import annotations

import re
from dataclasses import dataclass
from typing import Any, Dict, Iterator, List, Mapping, Optional, Sequence, Tuple

from thirdparty.pparse.lib.exceptions import UnsupportedFormatException

Shape = Tuple[int, int, int]  # (channels, height, width)

MAX_LINE = 64 << 10  # longest cfg line we read (FORMAT "cfg grammar": fgetl has no limit)
HEADER_BYTES = 12  # three int32 before ``seen``

# `string_to_layer_type` aliases (FORMAT "cfg grammar"); keys are the stripped section names without brackets.
ALIASES: Dict[str, str] = {
    "conv": "convolutional", "deconv": "deconvolutional", "conn": "connected", "max": "maxpool", "avg": "avgpool",
    "soft": "softmax", "network": "net", "lrn": "normalization",
}  # fmt: skip

# Sections that carry no weights and pass the shape through (FORMAT "Payload per layer", "Shape propagation").
SHAPED = frozenset({"implicit", "convolutional", "connected", "maxpool", "avgpool", "route", "upsample", "reorg", "crop"})
PASS_THROUGH = frozenset(
    {"yolo", "region", "detection", "dropout", "softmax", "cost", "activation", "normalization", "logistic", "l2norm",
     "gaussian_yolo", "empty", "silence"}
)
# Weight-bearing or shape-defining types v1 cannot lay out (plan D5): the engine stops at the first one.
UNSUPPORTED = frozenset(
    {"local", "rnn", "gru", "lstm", "crnn", "conv_lstm", "deconvolutional"}
)


def canonical(section_type: str) -> str:
    """Canonical section name for a stripped header such as ``[conv]`` (brackets removed, aliases resolved)."""
    name = section_type.strip("[]").lower() if section_type.startswith("[") else section_type.lower()
    return ALIASES.get(name, name)


# ----- C-style option accessors (atoi / atof read a numeric prefix; a missing option gives the default) -----

_INT = re.compile(r"\s*[+-]?\d+")
_FLOAT = re.compile(r"\s*[+-]?(\d+\.?\d*|\.\d+)([eE][+-]?\d+)?")


CLAMP = 1 << 62  # an option wider than this is not a layer size; clamped so int() never sees thousands of digits


def atoi(text: Optional[str]) -> int:
    found = _INT.match(text or "")
    if not found:
        return 0
    digits = found.group().strip()
    if len(digits.lstrip("+-")) > 18:
        return -CLAMP if digits.startswith("-") else CLAMP
    return int(digits)


def atof(text: Optional[str]) -> float:
    found = _FLOAT.match(text or "")
    return float(found.group().strip()) if found else 0.0


def opt_int(options: Mapping[str, Optional[str]], key: str, default: int = 0) -> int:
    return atoi(options[key]) if key in options else default


def opt_float(options: Mapping[str, Optional[str]], key: str, default: float = 0.0) -> float:
    return atof(options[key]) if key in options else default


def opt_list(options: Mapping[str, Optional[str]], key: str) -> List[int]:
    """Comma separated integers (``atoi`` per piece), as Darknet reads ``layers=``."""
    return [atoi(piece) for piece in (options.get(key) or "").split(",")] if options.get(key) else []


# ----- header -----


def header_layout(major: int, minor: int) -> Tuple[int, bool, bool]:
    """``(seen_size, transpose, rule_conflict)`` for a ``.weights`` header (FORMAT "Versions", E3).

    pjreddie: ``seen`` is u64 iff ``major*10 + minor >= 2`` and both are below 1000; ``transpose`` iff either is
    above 1000. AlexeyAB drops the below-1000 test, so the forks disagree only for transposed headers.
    """
    wide = major * 10 + minor >= 2
    pjreddie = wide and major < 1000 and minor < 1000
    alexey = wide
    return (8 if pjreddie else 4), (major > 1000 or minor > 1000), pjreddie != alexey


# ----- layout -----


@dataclass(frozen=True)
class TensorSpec:
    name: str
    shape: Tuple[int, ...]
    count: int  # float32 elements


@dataclass(frozen=True)
class LayerSpec:
    index: int
    type: str
    in_shape: Shape
    out_shape: Shape
    inputs: Tuple[int, ...]  # absolute layer indices; -1 is the [net] input
    tensors: Tuple[TensorSpec, ...] = ()
    notes: Tuple[str, ...] = ()

    @property
    def floats(self) -> int:
        return sum(t.count for t in self.tensors)


def _bad(message: str) -> UnsupportedFormatException:
    return UnsupportedFormatException(message)


def _count(*dims: int) -> int:
    n = 1
    for d in dims:
        n *= d
    return n


def net_shape(options: Mapping[str, Optional[str]]) -> Shape:
    """``(channels, height, width)`` of ``[net]`` (Darknet defaults are 0)."""
    return opt_int(options, "channels"), opt_int(options, "height"), opt_int(options, "width")


def _resolve(ref: int, index: int, what: str) -> int:
    """A layer reference: negative is relative to ``index``; the target must be an earlier layer."""
    target = index + ref if ref < 0 else ref
    if not 0 <= target < index:
        raise _bad(f"darknet layer {index}: {what} {ref} resolves to {target}, not an earlier layer")
    return target


def _bn_tensors(prefix: str, n: int) -> Tuple[TensorSpec, ...]:
    return (
        TensorSpec(f"{prefix}scales", (n,), n),
        TensorSpec(f"{prefix}rolling_mean", (n,), n),
        TensorSpec(f"{prefix}rolling_variance", (n,), n),
    )


def layer_spec(
    index: int,
    section_type: str,
    options: Mapping[str, Optional[str]],
    outs: Sequence[Shape],
    net: Shape,
    transpose: bool = False,
    net_inputs: int = 0,
) -> LayerSpec:
    """The ``LayerSpec`` of layer ``index`` given the output shapes ``outs`` of the layers before it."""
    kind = canonical(section_type)
    previous = outs[index - 1] if index > 0 else net
    inputs: Tuple[int, ...] = (index - 1,)
    c, h, w = previous
    out: Shape = previous
    tensors: Tuple[TensorSpec, ...] = ()
    notes: List[str] = []
    dontload = opt_int(options, "dontload") != 0

    if kind in UNSUPPORTED:
        raise _bad(f"darknet layer {index}: type {kind!r} not supported yet")
    if kind == "convolutional":
        if not (c and h and w):
            raise _bad(f"darknet layer {index}: convolutional layer needs an image input")
        n = opt_int(options, "filters", 1)
        size = opt_int(options, "size", 1)
        stride = opt_int(options, "stride", 1)
        stride_x, stride_y = opt_int(options, "stride_x", stride), opt_int(options, "stride_y", stride)
        groups = opt_int(options, "groups", 1) or 1
        padding = size // 2 if opt_int(options, "pad") else opt_int(options, "padding")
        if stride_x < 1 or stride_y < 1 or size < 1 or n < 1:
            raise _bad(f"darknet layer {index}: bad convolutional size/stride/filters")
        out = (n, (h + 2 * padding - size) // stride_y + 1, (w + 2 * padding - size) // stride_x + 1)
        n_load = opt_int(options, "numload") or n  # pjreddie: numload replaces n for the load only
        if n_load != n:
            notes.append(f"numload {n_load} replaces filters {n} in the weights")
        if "share_index" in options:  # AlexeyAB: the weights of another layer, not stored again
            shared = _resolve(opt_int(options, "share_index"), index, "convolutional share_index")
            notes.append(f"shares the weights of layer {shared}")
        elif not dontload:
            batch = (opt_int(options, "batch_normalize") or opt_int(options, "cbn")) and not opt_int(options, "dontloadscales")
            shape: Tuple[int, ...] = (n_load, c // groups, size, size)
            if opt_int(options, "flipped"):  # both forks transpose after reading
                shape = (_count(*shape[1:]), n_load)
                notes.append("flipped: weights stored as [inputs, filters]")
            tensors = (TensorSpec("biases", (n_load,), n_load),)
            tensors += _bn_tensors("", n_load) if batch else ()
            tensors += (TensorSpec("weights", shape, _count(*shape)),)
    elif kind == "connected":
        n = opt_int(options, "output", 1)
        fan_in = c * h * w or (net_inputs if index == 0 else 0)
        out = (n, 1, 1)
        if not dontload:
            batch = opt_int(options, "batch_normalize") != 0 and not opt_int(options, "dontloadscales")
            shape = (fan_in, n) if transpose else (n, fan_in)
            tensors = (TensorSpec("biases", (n,), n), TensorSpec("weights", shape, _count(*shape)))
            tensors += _bn_tensors("", n) if batch else ()
    elif kind == "batchnorm":
        if not dontload:
            tensors = _bn_tensors("", c)
    elif kind == "maxpool":
        if opt_int(options, "maxpool_depth"):
            raise _bad(f"darknet layer {index}: maxpool_depth not supported yet")
        stride = opt_int(options, "stride", 1)
        size = opt_int(options, "size", stride)
        padding = opt_int(options, "padding", size - 1)
        if stride < 1:
            raise _bad(f"darknet layer {index}: bad maxpool stride")
        out = (c, (h + padding - size) // stride + 1, (w + padding - size) // stride + 1)
    elif kind == "avgpool":
        out = (c, 1, 1)
    elif kind == "route":
        refs = opt_list(options, "layers")
        if not refs:
            raise _bad(f"darknet layer {index}: route without layers")
        inputs = tuple(_resolve(r, index, "route layer") for r in refs)
        groups = opt_int(options, "groups", 1) or 1
        group_id = opt_int(options, "group_id")
        if not 0 <= group_id < groups:
            raise _bad(f"darknet layer {index}: route group_id {group_id} out of range for groups {groups}")
        first = outs[inputs[0]]
        out = (sum(outs[i][0] for i in inputs) // groups, first[1], first[2])
        c, h, w = first
        if any(outs[i][1:] != first[1:] for i in inputs):
            notes.append("route inputs differ in height or width")
    elif kind == "shortcut":
        refs = opt_list(options, "from")
        if not refs:
            raise _bad(f"darknet layer {index}: shortcut without from")
        inputs = (index - 1, *(_resolve(r, index, "shortcut from") for r in refs))
        weighted = options.get("weights_type") or "none"
        if weighted != "none":  # AlexeyAB: one factor per input, or per input and channel
            if weighted not in ("per_feature", "per_layer", "per_channel"):
                raise _bad(f"darknet layer {index}: shortcut weights_type {weighted!r}")
            shape = (len(inputs), c) if weighted == "per_channel" else (len(inputs),)
            tensors = (TensorSpec("weights", shape, _count(*shape)),)
    elif kind in ("scale_channels", "sam"):  # no weights; the shape of the layer ``from`` names
        source = _resolve(opt_int(options, "from"), index, f"{kind} from")
        inputs = (index - 1, source)
        out = outs[source]
    elif kind == "implicit":  # AlexeyAB: a learned constant, read without any input
        inputs = ()
        out = (opt_int(options, "filters", 128), opt_int(options, "atoms", 1), 1)
        tensors = (TensorSpec("weights", (out[1], out[0]), _count(*out)),)
    elif kind == "upsample":
        stride = opt_int(options, "stride", 2)
        if stride == 0:
            raise _bad(f"darknet layer {index}: upsample stride 0")
        out = (c, h * stride, w * stride) if stride > 0 else (c, h // -stride, w // -stride)
    elif kind == "reorg":
        stride = opt_int(options, "stride", 1)
        if stride < 1:
            raise _bad(f"darknet layer {index}: bad reorg stride")
        if opt_int(options, "reverse"):
            out = (c // (stride * stride), h * stride, w * stride)
        else:
            out = (c * stride * stride, h // stride, w // stride)
    elif kind == "crop":
        out = (c, opt_int(options, "crop_height", h), opt_int(options, "crop_width", w))
    elif kind in PASS_THROUGH:
        pass
    else:
        raise _bad(f"darknet layer {index}: unknown section type {section_type!r}; its weights are unknown")
    if kind in SHAPED and min(out) < 1:
        raise _bad(f"darknet layer {index}: {kind} has an empty output shape {out}")
    return LayerSpec(index, kind, (c, h, w), out, inputs, tensors, tuple(notes))


def layers(
    sections: Sequence[Mapping[str, Any]], transpose: bool = False
) -> Iterator[LayerSpec]:
    """Lay out ``sections`` (``[net]`` first, each ``{"type", "options"}``); stops with the exception for a layer v1 cannot lay out."""
    if not sections or canonical(sections[0]["type"]) != "net":
        raise _bad("darknet cfg does not start with [net]")
    net_options = sections[0]["options"]
    net = net_shape(net_options)
    net_inputs = opt_int(net_options, "inputs", net[0] * net[1] * net[2])
    outs: List[Shape] = []
    for index, section in enumerate(sections[1:]):
        spec = layer_spec(index, section["type"], section["options"], outs, net, transpose, net_inputs)
        outs.append(spec.out_shape)
        yield spec


def plan_layout(sections: Sequence[Mapping[str, Any]], transpose: bool = False) -> List[LayerSpec]:
    """All layers of ``sections`` (raises at the first unsupported layer)."""
    return list(layers(sections, transpose))


def partial_layout(sections: Sequence[Mapping[str, Any]], transpose: bool = False) -> Tuple[List[LayerSpec], List[str]]:
    """The layers up to the first one that cannot be laid out, and why it cannot."""
    found: List[LayerSpec] = []
    try:
        for spec in layers(sections, transpose):
            found.append(spec)
    except UnsupportedFormatException as error:
        return found, [str(error)]
    return found, []


def total_floats(specs: Sequence[LayerSpec]) -> int:
    return sum(spec.floats for spec in specs)


def sections_from_text(text: str) -> List[Dict[str, Any]]:
    """Sections of cfg ``text`` by the same rules as the progressive parser (for ``claim`` and tests; no nodes).

    Raises ``UnsupportedFormatException`` for an option before the first section or a first section that is not [net].
    """
    sections: List[Dict[str, Any]] = []
    for raw in text.split("\n"):
        line = re.sub(r"[ \t\n\r]", "", raw)
        if not line or line[0] in "#;":
            continue
        if line.startswith("["):
            sections.append({"type": canonical(line.strip("[]")), "options": {}})
            continue
        if not sections:
            raise _bad("darknet cfg: option before the first section")
        key, eq, value = line.partition("=")
        if eq and not value:
            continue
        sections[-1]["options"].setdefault(key, value if eq else None)
    if not sections or sections[0]["type"] != "net":
        raise _bad("darknet cfg does not start with [net]")
    return sections


OUTPUT_TYPES = frozenset({"yolo", "region", "detection"})


def graph(sections: Sequence[Mapping[str, Any]], specs: Sequence[LayerSpec]) -> Dict[str, Any]:
    """Nodes, edges and outputs derived from the layout (plan 5b; follows the proposed ``pparse-graph`` shape).

    Edges are ``producer -> consumer`` over absolute layer indices; ``-1`` is the ``[net]`` input. Every edge goes to
    a later layer from an earlier one or the input (``validate`` below checks it).
    """
    net = net_shape(sections[0]["options"]) if sections else (0, 0, 0)
    nodes = [
        dict(
            index=spec.index, op=spec.type, inputs=list(spec.inputs), in_shape=list(spec.in_shape),
            out_shape=list(spec.out_shape), attributes=dict(sections[spec.index + 1]["options"]),
            tensors=[t.name for t in spec.tensors],
        )
        for spec in specs
    ]  # fmt: skip
    edges = [dict(source=src, target=spec.index, position=pos) for spec in specs for pos, src in enumerate(spec.inputs)]
    outputs = [spec.index for spec in specs if spec.type in OUTPUT_TYPES] or ([specs[-1].index] if specs else [])
    for edge in edges:
        if not -1 <= edge["source"] < edge["target"]:
            raise _bad(f"darknet graph edge {edge['source']} -> {edge['target']} is not forward")
    return dict(inputs=[dict(index=-1, name="input", shape=list(net))], nodes=nodes, edges=edges, outputs=outputs)
