import io
import os
import random
from pathlib import Path

import pytest
from format_checks import check_truncation

from thirdparty.pparse.lazy.protobuf import probe
from thirdparty.pparse.lib.identify import ProbeInput, Rank
from thirdparty.pparse.view.mindir import Mindir

LAB = Path(__file__).parents[1] / "data" / "mindir"
RAW = (LAB / "tiny.mindir").read_bytes()


def load(raw=RAW, tolerant=False):
    return Mindir(tolerant=tolerant).from_bytesio(io.BytesIO(raw), "tiny.mindir")


def test_probe():
    found = probe(ProbeInput("m.bin", None, len(RAW), RAW, b""))
    assert found.rank == Rank.STRUCTURE and found.label == "MindSpore MindIR"
    assert probe(ProbeInput("m.mindir", None, 4, b"\x08\x07\x12\x00", b"")).rank == Rank.EXTENSION
    onnx = b"\x08\x07\x12\x07pytorch"
    assert probe(ProbeInput("m.bin", None, len(onnx), onnx, b"")) is None


def test_tensors_graph_and_metadata():
    view = load()
    tensors = {t["name"]: t for t in view.tensors()}
    w = tensors["w"]
    assert (w["type"], w["shape"], w["nbytes"], w["data"]) == ("F32", [2, 3], 24, bytes(range(24)))
    assert RAW[w["offset"] : w["offset"] + w["nbytes"]] == w["data"]
    assert tensors["c"]["type"] == "I64" and tensors["c"]["data"] == [5, 6]
    far = tensors["far"]
    assert far["missing"] and far["data_file"] == "tiny_variables/data_0" and far["nbytes"] == 4
    found = Mindir(tolerant=False).open_fpath(str(LAB / "tiny.mindir")).tensors()
    assert next(t for t in found if t["name"] == "far")["data"] == bytes([2, 3, 4, 5])
    graph = view.graph()
    assert graph["errors"] == [] and graph["inputs"] == ["x"] and graph["outputs"] == ["y"]
    constant, matmul, add = graph["nodes"]
    assert matmul["op_type"] == "MatMul" and matmul["raw_op_type"] == "REF::MatMul:18"
    assert matmul["attributes"] == dict(transpose_b=True, stride=[1, 2], format="NCHW")
    assert matmul["output_shapes"] == [[1, 3]]
    assert graph["edges"] == [dict(producer=1, tensor="h", consumer=2), dict(producer=0, tensor="c", consumer=2)]
    assert view.metadata()["user_info"] == {"author": "t"} and view.regions() == []


def test_unsafe_external_path(tmp_path):
    raw = RAW.replace(b"tiny_variables/data_0", b"../../../../etc/hosts")
    (tmp_path / "m.mindir").write_bytes(raw)
    far = next(t for t in Mindir().open_fpath(str(tmp_path / "m.mindir")).tensors() if t["name"] == "far")
    assert far["missing"] and far["data"] is None


def test_truncation_and_corruption():
    check_truncation(Mindir, RAW, "tiny.mindir", cuts=120)
    rng = random.Random(0)
    for _ in range(150):
        raw = bytearray(RAW)
        raw[rng.randrange(len(raw))] = rng.randrange(256)
        view = load(bytes(raw), tolerant=True)
        try:
            view.graph(), view.tensors()
        except Exception as error:
            assert not isinstance(error, (RecursionError, MemoryError))


@pytest.mark.skipif(not os.environ.get("MINDIR_SAMPLE_DIR"), reason="set MINDIR_SAMPLE_DIR to exported models")
def test_public_samples():
    for path in Path(os.environ["MINDIR_SAMPLE_DIR"]).glob("*.mindir"):
        raw = path.read_bytes()
        view = Mindir(tolerant=False).open_fpath(str(path))
        assert view.graph()["errors"] == [] and view.regions() == []
        for t in view.tensors():
            assert "size_mismatch" not in t and raw[t["offset"] : t["offset"] + t["nbytes"]] == t["data"]
