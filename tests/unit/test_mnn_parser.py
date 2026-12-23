import io
import os
import random
import struct
from pathlib import Path

import pytest
from format_checks import check_truncation

from thirdparty.pparse.view.mnn import MNN

LAB = Path(__file__).parents[1] / "data" / "mnn"
RAW = (LAB / "tiny.mnn").read_bytes()


def load(raw=RAW, tolerant=False):
    return MNN(tolerant=tolerant).from_bytesio(io.BytesIO(raw), "tiny.mnn")


def test_tensors():
    tensors = {t["name"]: t for t in load().tensors()}
    assert struct.unpack("<4f", tensors["w"]["data"]) == (1, 2, 3, 4) and tensors["w"]["shape"] == [2, 2]
    assert RAW[tensors["w"]["offset"] :][:16] == tensors["w"]["data"]
    assert tensors["conv.weight"]["shape"] == [2, 1, 1, 1]
    assert struct.unpack("<2f", tensors["conv.bias"]["data"]) == (1, -1)
    fc = tensors["fc.weight"]
    assert fc["type"] == "I8" and fc["data"] == bytes([1, 2, 3, 4])
    assert fc["quantization"] == dict(encoding="int8", scales=[0.25])
    far = tensors["far"]
    assert far["missing"] and (far["offset"], far["nbytes"]) == (4, 12)


def test_sidecar_beside_the_model():
    view = MNN(tolerant=False).open_fpath(str(LAB / "tiny.mnn"))
    far = next(t for t in view.tensors() if t["name"] == "far")
    assert not far["missing"] and struct.unpack("<3f", far["data"]) == (2, 3, 4)


def test_graph_and_metadata():
    view = load()
    graph = view.graph()
    assert graph["errors"] == [] and graph["inputs"] == ["x"] and graph["outputs"] == ["out"]
    assert [n["op_type"] for n in graph["nodes"]] == ["Input", "Const", "Convolution", "InnerProduct", "BinaryOp", "Const"]
    assert graph["nodes"][2]["attributes"]["common"]["outputCount"] == 2
    assert dict(producer=1, tensor="w", consumer=4) in graph["edges"] and len(graph["edges"]) == 4
    meta = view.metadata()
    assert meta["source"] == "ONNX" and meta["converter_version"] == "3.0.0" and meta["biz_metadata"] == {"author": "t"}
    (region,) = view.regions()
    assert RAW[region["offset"] :][: region["length"]] == bytes([1, 2, 3, 4])


def test_schema_has_the_upstream_additions():
    from thirdparty.pparse.view.mnn import _enums

    assert _enums()["OpType"][306] == "RoPE" and _enums()["OpType"][604] == "GridSample"


def test_truncation_and_corruption():
    check_truncation(MNN, RAW, "tiny.mnn", cuts=80)
    rng = random.Random(3)
    for _ in range(150):
        broken = bytearray(RAW)
        broken[rng.randrange(len(broken))] = rng.randrange(256)
        view = load(bytes(broken), tolerant=True)
        try:
            view.graph(), view.tensors(), view.metadata(), view.regions()
        except Exception as error:
            assert view.errors, repr(error)


@pytest.mark.skipif(not os.environ.get("MNN_SAMPLE_DIR"), reason="set MNN_SAMPLE_DIR to exported models")
def test_public_samples():
    for path in Path(os.environ["MNN_SAMPLE_DIR"]).glob("[!.]*.mnn"):
        view = MNN(tolerant=False).open_fpath(str(path))
        graph = view.graph()
        assert graph["errors"] == [] and graph["nodes"], path.name
        assert not any(isinstance(n["op_type"], int) for n in graph["nodes"]), path.name
        assert all(t["data"] is not None and "size_mismatch" not in t for t in view.tensors()), path.name
