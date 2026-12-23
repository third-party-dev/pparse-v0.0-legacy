"""Small DLC archives and bare members built with ``flatc`` from JSON.

``python make_samples.py tests/data/dlc``
"""

import io
import json
import subprocess
import sys
import tempfile
import zipfile
from pathlib import Path

SCHEMA = (Path(__file__).parents[3] / "src/thirdparty/pparse/data/fbs/dlc/schema.fbs").read_text()


def buffer(root: str, identifier: str, value: dict) -> bytes:
    namespace, table = root.rsplit(".", 1)
    with tempfile.TemporaryDirectory() as work:
        work = Path(work)
        (work / "s.fbs").write_text(f'{SCHEMA}\nnamespace {namespace};\nroot_type {table};\nfile_identifier "{identifier}";\n')
        (work / "m.json").write_text(json.dumps(value))
        subprocess.run(["flatc", "-b", "-o", str(work), str(work / "s.fbs"), str(work / "m.json")], check=True)
        return next(p for p in work.iterdir() if p.stem == "m" and p.suffix != ".json").read_bytes()


def member(major: int, root: str, identifier: str, value: dict) -> bytes:
    return bytes([0xD5, 0x0A, major, 0, 0, 0, 0, 0]) + buffer(root, identifier, value)


def archive(path: Path, model: bytes, params: bytes) -> None:
    out = io.BytesIO()
    with zipfile.ZipFile(out, "w", zipfile.ZIP_STORED) as zf:
        for name, data in (("dlc.metadata", b"converter-command=snpe-onnx-to-dlc -i t.onnx\nconverter-version=2.0\n"),
                           ("model", model), ("model.params", params)):
            zf.writestr(zipfile.ZipInfo(name, (2026, 1, 1, 0, 0, 0)), data)
    path.write_bytes(out.getvalue())


def value(kind, **fields):
    return dict(kind=kind, **fields)


V4 = dict(graphs=[dict(
    name="g",
    nodes=[dict(name="conv", type="Conv2d", inputs=["x", "w"], outputs=["h"], attributes=[
               dict(name="group", kind=0, value=value(0x32, int32_value=1)),
               dict(name="stride", kind=1, tensor=dict(name="conv_stride", location=4, shape=[2], dtype=0x132))]),
           dict(name="act", type="Neuron", inputs=["h"], outputs=["y"],
                attributes=[dict(name="kind", kind=0, value=value(0x608, string_value="Sigmoid"))])],
    tensors=[dict(name="x", location=1, shape=[1, 2], dtype=0x232), dict(name="w", location=4, shape=[2, 3], dtype=0x232),
             dict(name="h", location=2, shape=[1, 3], dtype=0x232), dict(name="y", location=2, shape=[1, 3], dtype=0x232)])])
W = list(range(24))
STRIDE = [1, 0, 0, 0, 2, 0, 0, 0]
PARAMS4 = dict(graphs=[dict(name="g", tensors=[dict(name="w", bytes=W)],
                            nodes=[dict(tensors=[dict(name="conv_stride", bytes=STRIDE)]), dict(tensors=[])])])
NAMES = dict(graphs=[dict(name="g", tensors=[dict(name="w")], nodes=[dict(tensors=[dict(name="conv_stride")]), dict(tensors=[])])])
V3 = dict(nodes=[dict(index=0, name="in", type="Input", inputs=["x"], outputs=["x"]),
                 dict(index=1, name="fc", type="FullyConnected", inputs=["x"], outputs=["y"],
                      attributes=[dict(name="units", type=2, int32_value=3),
                                  dict(name="OutputDims", type=11,
                                       attributes=[dict(name="0", type=8, int32_list=[1, 3])])])])
PARAMS3 = dict(nodes=[dict(name="fc", weights=[
    dict(name="weights", shape=[2, 3], data=dict(dtype=9, floats=[0, 1, 2, 3, 4, 5])),
    dict(name="bias", shape=[3], data=dict(dtype=6, bytes=[7, 8, 9]))])])

if __name__ == "__main__":
    out = Path(sys.argv[1])
    model4 = member(4, "dlc.v4.Model", "NETD", V4)
    archive(out / "v4.dlc", model4, member(4, "dlc.v4.ModelParameters", "NETP", PARAMS4))
    nested = buffer("dlc.v4.ModelParameters", "NETP", NAMES)
    wide = dict(buffers=[dict(bytes=W), dict(bytes=STRIDE)], params=list(nested))
    archive(out / "nr64.dlc", model4, member(4, "dlc.v4.ModelParameters64", "NR64", wide))
    archive(out / "v3.dlc", member(3, "dlc.v3.Model", "NETD", V3), member(3, "dlc.v3.ModelParameters", "NETP", PARAMS3))
    (out / "model").write_bytes(model4)
