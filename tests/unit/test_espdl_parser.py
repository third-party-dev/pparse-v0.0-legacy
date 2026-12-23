import io
import os
import struct
from pathlib import Path

import pytest
from format_checks import check_probe, check_truncation

import thirdparty.pparse.lib as pparse
from thirdparty.pparse.lazy.espdl import probe
from thirdparty.pparse.view.espdl import Espdl

LAB = Path(__file__).parents[1] / "data" / "espdl"
FILES = ("gemm_c.espdl", "gemm_p4.espdl", "pdl2.espdl", "pdl3.espdl")


def raw_of(name):
    return (LAB / name).read_bytes()


def load(raw, tolerant=False):
    return Espdl(tolerant=tolerant).from_bytesio(io.BytesIO(raw), "m.espdl")


def check_tensors(view, raw):
    for tensor in view.tensors():
        assert raw[tensor["offset"] : tensor["offset"] + tensor["nbytes"]] == bytes(tensor["data"])


def test_probe():
    check_probe(probe, {"espdl-model", "espdl-package"}, [raw_of(name) for name in FILES], name="m.espdl")


@pytest.mark.parametrize("name", ["gemm_c.espdl", "gemm_p4.espdl"])
def test_model(name):
    raw = raw_of(name)
    view = load(raw)
    assert view.regions() == []
    tensors = {t["name"]: t for t in view.tensors()}
    assert tensors["ops.0.weight"]["shape"] == [1, 1, 16, 16] and tensors["ops.0.weight"]["type"] == "I8"
    assert tensors["ops.0.weight"]["exponents"] == [-8] and tensors["ops.0.bias"]["nbytes"] == 64
    check_tensors(view, raw)
    graph = view.graph()
    assert graph["errors"] == [] and graph["inputs"] == ["onnx::Gemm_0"]
    node = graph["nodes"][0]
    assert node["op_type"] == "Gemm"
    assert node["attributes"] == dict(activation="Relu", alpha=1.0, beta=1.0, quant_type="S8", transB=0)


@pytest.mark.parametrize("name,kind", [("pdl2.espdl", "PDL2"), ("pdl3.espdl", "PDL3")])
def test_package(name, kind):
    raw = raw_of(name)
    view = load(raw)
    metadata = view.metadata()
    assert metadata["format"] == kind
    assert [m["name"] for m in metadata["models"]] == ["gemm_c.espdl", "gemm_p4.espdl"]
    assert len(view.tensors()) == 4 and len(view.graph()["nodes"]) == 2
    check_tensors(view, raw)
    assert view.verify_package() is (True if kind == "PDL3" else None)
    if kind == "PDL3":
        assert load(raw[:-1] + bytes([raw[-1] ^ 1])).verify_package() is False


def test_edl1_and_encrypted():
    raw = raw_of("gemm_c.espdl")
    body = raw[16:]
    old = load(b"EDL1" + raw[4:12] + body)
    assert old.metadata()["format"] == "EDL1" and len(old.tensors()) == 2
    check_tensors(old, b"EDL1" + raw[4:12] + body)
    locked = load(b"EDL2" + struct.pack("<I", 1) + raw[8:])
    assert locked.tensors() == [] and locked.regions()[0]["kind"] == "encrypted"
    assert locked.regions()[0]["length"] == len(body)
    assert load(raw + b"xyz").regions()[0]["length"] == 3


@pytest.mark.parametrize("name", FILES)
def test_truncation(name):
    check_truncation(Espdl, raw_of(name), "m.espdl", cuts=60)


def test_hostile():
    raw = raw_of("pdl2.espdl")
    for bad in (
        b"EDL9" + bytes(20),
        b"EDL2" + struct.pack("<III", 7, 8, 0) + bytes(8),
        b"PDL2" + struct.pack("<I", 2**31) + bytes(64),
        raw[:8] + struct.pack("<I", 0) + raw[12:],
    ):
        with pytest.raises(pparse.UnsupportedFormatException):
            load(bad)
    huge = load(b"EDL2" + struct.pack("<III", 0, 2**32 - 1, 0) + bytes(64), tolerant=True)
    assert huge.tensors() == []


@pytest.mark.skipif(not os.environ.get("ESPDL_SAMPLE_DIR"), reason="set ESPDL_SAMPLE_DIR to esp-dl models")
def test_public_samples():
    for path in Path(os.environ["ESPDL_SAMPLE_DIR"]).glob("*.espdl"):
        raw = path.read_bytes()
        view = load(raw)
        assert view.graph()["errors"] == [], path.name
        check_tensors_ok = [t for t in view.tensors() if t["data"] is not None]
        for tensor in check_tensors_ok:
            assert raw[tensor["offset"] : tensor["offset"] + tensor["nbytes"]] == tensor["data"], path.name
