"""Darknet fixtures: cfg text generators (plan D4) and a ``.weights`` writer. Stdlib + numpy only.

``yolov3_cfg()`` and ``yolov3_tiny_cfg()`` build the networks from their structure, not from the real files; their
layouts must reproduce the totals measured on the real cfgs (FORMAT-darknet.md "Test vectors"):

    yolov3       62,001,757 floats, 366 tensors, 107 layers
    yolov3-tiny   8,858,734 floats,  59 tensors,  24 layers
"""

from __future__ import annotations

import struct
from typing import Any, List, Optional, Tuple

import numpy

YOLOV3_FLOATS, YOLOV3_TENSORS, YOLOV3_LAYERS = 62_001_757, 366, 107
YOLOV3_TINY_FLOATS, YOLOV3_TINY_TENSORS, YOLOV3_TINY_LAYERS = 8_858_734, 59, 24


def section(kind: str, **options: Any) -> str:
    return f"[{kind}]\n" + "".join(f"{k}={v}\n" for k, v in options.items()) + "\n"


def net(height: int = 416, width: int = 416, channels: int = 3, **extra: Any) -> str:
    return section("net", batch=1, width=width, height=height, channels=channels, **extra)


def conv(filters: int, size: int, stride: int = 1, bn: bool = True, activation: str = "leaky", **extra: Any) -> str:
    options = dict(batch_normalize=1) if bn else {}
    return section("convolutional", **options, filters=filters, size=size, stride=stride, pad=1, activation=activation, **extra)


def yolov3_cfg() -> str:
    parts = [net(), conv(32, 3)]
    for filters, repeat in ((64, 1), (128, 2), (256, 8), (512, 8), (1024, 4)):
        parts.append(conv(filters, 3, stride=2))
        for _ in range(repeat):
            parts += [conv(filters // 2, 1), conv(filters, 3), section("shortcut", **{"from": -3}, activation="linear")]

    def head(mid: int) -> List[str]:
        return [conv(mid, 1), conv(mid * 2, 3), conv(mid, 1), conv(mid * 2, 3), conv(mid, 1)]

    def detect(mid: int) -> List[str]:
        return [conv(mid * 2, 3), conv(255, 1, bn=False, activation="linear"), section("yolo", classes=80, num=9)]

    parts += head(512) + detect(512)  # layers 75-82
    parts += [section("route", layers=-4), conv(256, 1), section("upsample", stride=2), section("route", layers="-1, 61")]
    parts += head(256) + detect(256)  # layers 87-94
    parts += [section("route", layers=-4), conv(128, 1), section("upsample", stride=2), section("route", layers="-1, 36")]
    parts += head(128) + detect(128)  # layers 99-106
    return "".join(parts)


def yolov3_tiny_cfg() -> str:
    parts = [net()]
    for filters in (16, 32, 64, 128, 256):
        parts += [conv(filters, 3), section("maxpool", size=2, stride=2)]
    parts += [conv(512, 3), section("maxpool", size=2, stride=1), conv(1024, 3), conv(256, 1), conv(512, 3)]
    parts += [conv(255, 1, bn=False, activation="linear"), section("yolo", classes=80, num=6)]
    parts += [section("route", layers=-4), conv(128, 1), section("upsample", stride=2), section("route", layers="-1, 8")]
    parts += [conv(256, 3), conv(255, 1, bn=False, activation="linear"), section("yolo", classes=80, num=6)]
    return "".join(parts)


def weights_bytes(
    floats: int,
    header: Tuple[int, int, int] = (0, 2, 0),
    seen: int = 32013312,
    truncate: Optional[int] = None,
    extra: bytes = b"",
) -> bytes:
    """Header, ``seen`` (u64 when ``major*10 + minor >= 2`` and both are below 1000, else u32), then ``arange(floats)``
    as little-endian float32: float ``k`` has the value ``k``, so every tensor boundary can be checked exactly."""
    major, minor, _revision = header
    wide = major * 10 + minor >= 2 and major < 1000 and minor < 1000
    data = struct.pack("<iii", *header) + struct.pack("<Q" if wide else "<I", seen)
    data += numpy.arange(floats, dtype="<f4").tobytes() + extra
    return data if truncate is None else data[:truncate]
