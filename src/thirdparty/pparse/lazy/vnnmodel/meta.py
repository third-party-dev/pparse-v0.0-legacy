"""Tables of the VNN layout. Evidence: docs/formats/FORMAT-vnnmodel.md."""

from __future__ import annotations

from typing import Any, Dict, List, Optional, Tuple

MAGIC = b"/N\0\0"
SLOTS = 8
MAX_NETWORKS = 1024
MAX_ELEMENTS = 1 << 32

_CONV = (
    "in_channels", "out_channels", "kernel_w", "kernel_h", "pad_left", "pad_top", "pad_right", "pad_bottom",
    "stride_w", "stride_h", "dilation_w", "dilation_h", "groups", "has_bias",
)  # fmt: skip
_POOL = ("kernel_w", "kernel_h", "pad_left", "pad_top", "pad_right", "pad_bottom", "stride_w", "stride_h")

# type name -> (field names, struct codes). ``u16_n``/``u8_n`` are values whose purpose is not known.
LAYERS: Dict[str, Tuple[Tuple[str, ...], str]] = {
    "InputInfo": (("u16_0",), "H"),
    "ActivationInfo": (("activation", "alpha", "beta", "u16_0"), "HeeH"),
    "Conv2dInfo": (_CONV, "13HB"),
    "ConvTranspose2dInfo": (_CONV, "13HB"),
    "AvgPool2dInfo": ((*_POOL, "u8_0", "u8_1"), "8HBB"),
    "MaxPool2dInfo": ((*_POOL, "dilation_w", "dilation_h", "u8_0"), "10HB"),
    "Upsample2dInfo": (("scale_a", "scale_b", "u8_0", "u16_0"), "ffBH"),
    "ElementWiseOperatorInfo": (("operation",), "H"),
    "ConcatenateInfo": (("axis",), "H"),
    "TensorReshapeInfo": ((), ""),
    "FullConnectionInfo": (("in_features", "out_features", "has_bias"), "HHB"),
    "PixelShuffleInfo": (("scale",), "f"),
}
QUANT = {"InferenceParamActQuant": "H", "InferenceParamConv2DQuant": "HH", "InferenceParamUpsampling2DQuant": "H"}

# Read off the kernel names each code is paired with.
ACTIVATIONS = {2: "Relu", 3: "Relu6", 4: "LeakyRelu", 6: "Sigmoid"}


def group(fields: Dict[str, Any]) -> Dict[str, Any]:
    """Join ``*_h``/``*_w`` pairs and the four pads into lists, height first."""
    out: Dict[str, Any] = {}
    for name, value in fields.items():
        if name.endswith("_w"):
            out[name[:-2]] = [fields[name[:-2] + "_h"], value]
        elif name == "pad_left":
            out["pads"] = [fields[f"pad_{side}"] for side in ("top", "left", "bottom", "right")]
        elif not name.endswith("_h") and not name.startswith("pad_"):
            out[name] = value
    if "activation" in out:
        out["activation_name"] = ACTIVATIONS.get(out["activation"])
    return out


def weight_shapes(kind: str, attributes: Dict[str, Any]) -> Dict[str, Optional[List[int]]]:
    """Arrays stored after a layer's fields, in file order; ``None`` for one whose length nothing predicts."""
    if kind in ("Conv2dInfo", "ConvTranspose2dInfo"):
        inputs, outputs, groups = attributes["in_channels"], attributes["out_channels"], attributes["groups"]
        first, second = (outputs, inputs) if kind == "Conv2dInfo" else (inputs, outputs)
        bias = [outputs] if attributes["has_bias"] else [0]
        return dict(weight=[first, second // max(groups, 1), *attributes["kernel"]], bias=bias)
    if kind == "FullConnectionInfo":
        outputs = attributes["out_features"]
        return dict(weight=[outputs, attributes["in_features"]], bias=[outputs] if attributes["has_bias"] else [0])
    return dict(slope=None) if kind == "ActivationInfo" else {}
