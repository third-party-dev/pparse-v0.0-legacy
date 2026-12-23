"""Generated DL4J model zips (ND4J big-endian arrays written per docs/formats/FORMAT-dl4j.md)."""

from __future__ import annotations

import json
import struct
from typing import Any, Dict, List, Optional

from pparse_fixtures import zip_bytes


def utf(s: str) -> bytes:
    return struct.pack(">H", len(s)) + s.encode()


def nd4j_array(values: Optional[List[float]], count: Optional[int] = None, dtype: str = "FLOAT", alloc: str = "JAVACPP") -> bytes:
    """Row vector [1, N]; ``values=None`` writes the headers only (like the stripped public samples)."""
    n = len(values) if values is not None else count
    wide = alloc not in ("DIRECT", "HEAP", "JAVACPP")
    cnt = (lambda x: struct.pack(">q", x)) if wide else (lambda x: struct.pack(">i", x))
    shape_type, w = ("LONG", "q") if wide else ("INT", "i")
    info = [2, 1, n, n, 1, 0, 1, 0x63]
    out = utf(alloc) + cnt(8) + utf(shape_type) + struct.pack(">8" + w, *info)
    out += utf(alloc) + cnt(n) + utf(dtype)
    if values is not None:
        out += struct.pack(">%d%s" % (n, {"FLOAT": "f", "DOUBLE": "d", "HALF": "e"}[dtype]), *values)
    return out


def layer(cls: str, **kw: Any) -> Dict[str, Any]:
    return {"@class": "org.deeplearning4j.nn.conf.layers." + cls, **kw}


def mlp_config() -> Dict[str, Any]:
    """Conv(1->2, 3x3, bias) + BatchNorm(2) + Dense(4->3, bias)."""
    return {
        "confs": [
            {"layer": layer("ConvolutionLayer", layerName="conv", nin=1, nout=2, kernelSize=[3, 3], hasBias=True)},
            {"layer": layer("BatchNormalization", layerName="bn", nin=2, nout=2, lockGammaBeta=False)},
            {"layer": layer("DenseLayer", layerName="fc", nin=4, nout=3, hasBias=True)},
        ],
        "backpropType": "Standard",
    }


MLP_PARAMS = 2 + 18 + 4 * 2 + 12 + 3  # conv b, W; bn gamma, beta, mean, var; dense W, b


def dl4j_zip(params: Optional[List[float]] = None, config: Optional[Dict[str, Any]] = None, updater: Any = False, **kw: Any) -> bytes:
    """``updater``: ``True`` writes 2N zeros; a list writes those values."""
    values = [float(i) for i in range(MLP_PARAMS)] if params is None else params
    members: Dict[str, bytes] = {
        "configuration.json": json.dumps(config or mlp_config()).encode(),
        "coefficients.bin": nd4j_array(values, **kw),
    }
    if updater is True:
        members["updaterState.bin"] = nd4j_array([0.0] * (2 * len(values)), **kw)
    elif updater:
        members["updaterState.bin"] = nd4j_array(list(updater), **kw)
    return zip_bytes(members)


ADAM = {"@class": "org.nd4j.linalg.learning.config.Adam", "learningRate": 0.001, "beta1": 0.9, "beta2": 0.999}
SGD = {"@class": "org.nd4j.linalg.learning.config.Sgd", "learningRate": 0.1}
