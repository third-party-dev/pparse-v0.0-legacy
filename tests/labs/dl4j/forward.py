"""Forward passes of DL4J's own 1.0.0-beta6 regression models over pparse's parameter slices.

The models and their saved inputs/outputs are in https://github.com/KonduitAI/dl4j-test-resources
(src/main/resources/regression_testing/100b6). Each pass follows the layer code of deeplearning4j-1.0.0-beta6
(DenseLayer/OutputLayer, the regression CustomLayerImpl, LSTMHelpers, SimpleRnn, BidirectionalLayer, convolution,
separable/depthwise convolution, pooling, padding, upsampling, cropping). ``check`` returns the max absolute error
per model; run ``python -I tests/labs/dl4j/forward.py DIR`` to print them.
"""

import sys
from pathlib import Path

import numpy as np

sys.path[:0] = [str(Path(__file__).resolve().parents[3] / "src")]

from thirdparty.pparse.lazy.dl4j.meta import parse_array_header  # noqa: E402
from thirdparty.pparse.view.dl4j import Dl4j  # noqa: E402

BIG_ENDIAN = {"F16": ">f2", "F32": ">f4", "F64": ">f8"}


def read_array(path):
    raw = Path(path).read_bytes()
    h = parse_array_header(raw)
    data = np.frombuffer(raw, BIG_ENDIAN[h["dtype"]], h["count"], h["data_offset"])
    return data.reshape(h["shape"], order=h["order"].upper()).astype(np.float64)


def weights(path):
    view = Dl4j(tolerant=False).open_fpath(str(path))
    return {name: view.tensor(name).as_numpy().astype(np.float64) for name in view.tensor_names()}


def relu(z):
    return np.maximum(z, 0)


def sigmoid(z):
    return 1 / (1 + np.exp(-z))


def softmax(z):
    e = np.exp(z - z.max(1, keepdims=True))
    return e / e.sum(1, keepdims=True)


def custom_layer(t, x):
    """Dense(tanh) -> CustomLayer (tanh on the first half of its outputs, sigmoid on the rest) -> Output(softmax)."""
    h = np.tanh(x @ t["layer0.W"] + t["layer0.b"])
    z = h @ t["layer1.W"] + t["layer1.b"]
    half = z.shape[1] // 2
    h = np.concatenate([np.tanh(z[:, :half]), sigmoid(z[:, half:])], axis=1)
    return softmax(h @ t["layer2.W"] + t["layer2.b"])


def lstm(x, W, RW, b):
    """LSTMHelpers: columns [block input | forget | output | input modulation]; ReLU layer activation here."""
    n = RW.shape[0]
    h, c, out = np.zeros((x.shape[0], n)), np.zeros((x.shape[0], n)), []
    for step in range(x.shape[2]):
        z = x[:, :, step] @ W + h @ RW[:, : 4 * n] + b
        c = sigmoid(z[:, n : 2 * n]) * c + sigmoid(z[:, 3 * n :]) * relu(z[:, :n])
        h = sigmoid(z[:, 2 * n : 3 * n]) * relu(c)
        out.append(h)
    return np.stack(out, 2)


def simple_rnn(x, W, RW, b):
    h, out = np.zeros((x.shape[0], RW.shape[0])), []
    for step in range(x.shape[2]):
        h = relu(x[:, :, step] @ W + h @ RW + b)
        out.append(h)
    return np.stack(out, 2)


def bidirectional(x, cell, t, name):
    """BidirectionalLayer CONCAT: forward params (prefix f), backward params (prefix b) over the reversed series."""
    fwd = cell(x, t[f"{name}.fW"], t[f"{name}.fRW"], t[f"{name}.fb"])
    bwd = cell(x[:, :, ::-1], t[f"{name}.bW"], t[f"{name}.bRW"], t[f"{name}.bb"])[:, :, ::-1]
    return np.concatenate([fwd, bwd], 1)


def rnn_graph(t, x):
    merged = np.concatenate([bidirectional(x, lstm, t, "rnn1"), bidirectional(x, simple_rnn, t, "rnn2")], 1)
    return softmax(merged.max(2) @ t["out.W"] + t["out.b"])  # global max pooling over time


def windows(x, kh, kw, sh, sw):
    n, c, height, width = x.shape
    oh, ow = (height - kh) // sh + 1, (width - kw) // sw + 1
    out = np.empty((n, c, oh, ow, kh, kw))
    for i in range(kh):
        for j in range(kw):
            out[..., i, j] = x[:, :, i : i + sh * oh : sh, j : j + sw * ow : sw]
    return out


def conv(x, W, b, stride=(1, 1)):  # W [out, in, kH, kW]
    return np.einsum("ncHWij,ocij->noHW", windows(x, W.shape[2], W.shape[3], *stride), W) + b[None, :, None, None]


def depthwise(x, W):  # W [mult, in, kH, kW]; output channel c * mult + m
    out = np.einsum("ncHWij,mcij->ncmHW", windows(x, W.shape[2], W.shape[3], 1, 1), W)
    return out.reshape(x.shape[0], -1, *out.shape[3:])


def synthetic_cnn(t, x):
    x = relu(conv(x, t["layer0.W"], t["layer0.b"], (2, 1)))
    x = np.pad(x, ((0, 0), (0, 0), (1, 1), (1, 1)))  # ConvolutionMode.Same, 3x3 stride 1
    x = np.einsum("ncHW,oc->noHW", depthwise(x, t["layer1.W"]), t["layer1.pW"][:, :, 0, 0])
    x = relu(x + t["layer1.b"][None, :, None, None])
    x = windows(x, 3, 3, 2, 2).max((4, 5))
    x = np.pad(x, ((0, 0), (0, 0), (4, 4), (4, 4))).repeat(3, 2).repeat(3, 3)
    x = relu(depthwise(x, t["layer5.W"].transpose(3, 2, 0, 1)) + t["layer5.b"][None, :, None, None])
    x = windows(x, 2, 2, 2, 2).max((4, 5))[:, :, 3:-3, 2:-2]
    return sigmoid(conv(x, t["layer8.W"], t["layer8.b"]))


def check(directory):
    d = Path(directory)
    errors = {}
    for variant in ("double", "float", "half"):
        y = custom_layer(weights(d / f"CustomLayerExample_100b6_{variant}.bin"),
                         read_array(d / f"CustomLayerExample_Input_100b6_{variant}.bin"))  # fmt: skip
        errors[f"CustomLayerExample_{variant}"] = float(np.abs(y - read_array(d / f"CustomLayerExample_Output_100b6_{variant}.bin")).max())
    for name, run in (("SyntheticBidirectionalRNNGraph", rnn_graph), ("SyntheticCNN", synthetic_cnn)):
        y = run(weights(d / f"{name}_100b6.bin"), read_array(d / f"{name}_Input_100b6.bin"))
        errors[name] = float(np.abs(y - read_array(d / f"{name}_Output_100b6.bin")).max())
    return errors


if __name__ == "__main__":
    for model, error in check(sys.argv[1]).items():
        print(f"{model:32s} max |error| {error:.3g}")
