import io
import os
from pathlib import Path

import pytest
from format_checks import check_probe, check_truncation

import thirdparty.pparse.lib as pparse
from thirdparty.pparse.lazy.dlc import probe
from thirdparty.pparse.view.dlc import Dlc

LAB = Path(__file__).parents[1] / "data" / "dlc"
FILES = ("v4.dlc", "nr64.dlc", "v3.dlc", "model")


def raw_of(name):
    return (LAB / name).read_bytes()


def load(name_or_raw, tolerant=False):
    raw = raw_of(name_or_raw) if isinstance(name_or_raw, str) else name_or_raw
    return Dlc(tolerant=tolerant).from_bytesio(io.BytesIO(raw), "m.dlc")


def test_probe():
    check_probe(probe, {"dlc-archive", "dlc-member"}, [raw_of(name) for name in FILES], name="m.dlc")


@pytest.mark.parametrize("name", ["v4.dlc", "nr64.dlc"])
def test_v4(name):
    view = load(name)
    assert view.regions() == []
    weights, stride = view.tensors()
    assert (weights["name"], weights["type"], weights["shape"], weights["data"]) == ("w", "F32", [2, 3], bytes(range(24)))
    assert (stride["name"], stride["type"], stride["nbytes"]) == ("conv_stride", "U32", 8)
    assert "size_mismatch" not in weights and "size_mismatch" not in stride
    graph = view.graph()
    assert graph["errors"] == [] and graph["inputs"] == ["x"] and graph["outputs"] == ["y"]
    assert graph["edges"] == [dict(producer=0, tensor="h", consumer=1)]
    assert graph["nodes"][0]["attributes"] == dict(group=1, stride=dict(tensor="conv_stride"))
    assert graph["nodes"][1]["attributes"] == dict(kind="Sigmoid")
    info = view.metadata()
    assert info["info"]["converter-version"] == "2.0" and info["model"]["major"] == 4


def test_v3():
    view = load("v3.dlc")
    weights, bias = view.tensors()
    assert weights["data"] == [0.0, 1.0, 2.0, 3.0, 4.0, 5.0] and weights["nbytes"] == 24
    assert bias["data"] == bytes([7, 8, 9]) and bias["type"] == "U8"
    graph = view.graph()
    assert graph["inputs"] == ["x"] and graph["outputs"] == ["y"]
    assert graph["nodes"][1]["attributes"] == {"units": 3, "OutputDims": {"0": [1, 3]}}


def test_bare_member_and_v2():
    view = load("model")
    assert view.metadata()["container"] == "member" and len(view.graph()["nodes"]) == 2
    old = load(b"\xd5\x0a\x02\x00\x00\x00\x00\x00" + bytes(40))
    assert old.regions()[0]["kind"] == "opaque" and old.tensors() == []


@pytest.mark.parametrize("name", FILES)
def test_truncation(name):
    check_truncation(Dlc, raw_of(name), "m.dlc", cuts=60)


def test_hostile():
    for bad in (b"not a dlc at all....", b"PK\x05\x06" + bytes(18)):
        with pytest.raises(pparse.UnsupportedFormatException):
            load(bad)
    raw = bytearray(raw_of("model"))
    raw[8:12] = (2**31).to_bytes(4, "little")
    assert load(bytes(raw), tolerant=True).graph()["nodes"] == []


@pytest.mark.skipif(not os.environ.get("DLC_SAMPLE_DIR"), reason="set DLC_SAMPLE_DIR to public .dlc files")
def test_public_samples():
    for path in Path(os.environ["DLC_SAMPLE_DIR"]).glob("*.dlc"):
        view = Dlc(tolerant=False).open_fpath(str(path))
        assert view.graph()["errors"] == [], path.name
        tensors = view.tensors()
        assert tensors and not [t for t in tensors if t["data"] is None or "size_mismatch" in t], path.name
