"""A minimal converter ``_net.json``, its weights tar, and a context binary stub."""

import io
import json
import struct
import tarfile


def _tensor(kind, code, dims, **extra):
    return dict(type=kind, data_type=code, dims=dims, axis_format="NHWC", quant_params=dict(definition=2147483647), **extra)


def net():
    tensors = {
        "x": _tensor(0, 0x232, [1, 2]),
        "w": _tensor(4, 0x232, [2, 3]),
        "h": _tensor(3, 0x216, [1, 3]),
        "y": _tensor(1, 0x408, [1, 3]),
    }
    node = dict(
        package="qti.aisw", type="FullyConnected", input_names=["x", "w"], output_names=["h"],
        scalar_params={"keep": {"1288": 1}},
        tensor_params={"stride": {"fc_stride": _tensor(4, 0x132, [2], data=[2, 2])}},
    )
    relu = dict(package="qti.aisw", type="Neuron", input_names=["h"], output_names=["y"])
    document = {
        "model.cpp": "/tmp/m.cpp", "model.bin": "/tmp/m.bin", "converter_command": "qnn-onnx-converter",
        "graph": {"tensors": tensors, "nodes": {"fc": node, "relu": relu}},
    }
    return json.dumps(document).encode()


def weights():
    out = io.BytesIO()
    with tarfile.open(fileobj=out, mode="w", format=tarfile.USTAR_FORMAT) as archive:
        info = tarfile.TarInfo("w.raw")
        data = struct.pack("<6f", *range(6))
        info.size = len(data)
        archive.addfile(info, io.BytesIO(data))
    return out.getvalue()


CONTEXT = struct.pack(">IIII", 2, 2, 0, 0) + bytes(range(64))
WRAPPED = struct.pack("<IQQ", 0x5678ABCD, 7, len(CONTEXT)).ljust(256, b"\0") + CONTEXT
