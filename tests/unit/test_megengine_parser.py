import io
import os
import random
import struct
from pathlib import Path

import pytest
from format_checks import check_truncation

from thirdparty.pparse.lazy.megengine import probe
from thirdparty.pparse.lib.identify import ProbeInput, Rank
from thirdparty.pparse.view.megengine import MegEngine

LAB = Path(__file__).parents[1] / "data" / "megengine"
SAMPLES = {name: (LAB / f"{name}.mge").read_bytes() for name in ("tiny", "with_data", "tiny_packed")}


def load(raw, tolerant=False):
    return MegEngine(tolerant=tolerant).from_bytesio(io.BytesIO(raw), "m.mge")


def sample(data):
    return ProbeInput("m.mge", None, len(data), data, b"")


def test_probe():
    for raw in SAMPLES.values():
        assert probe(sample(raw)).rank == Rank.STRUCTURE
    assert probe(sample(b"MGBC" + bytes(40))).rank == Rank.MAGIC
    for raw in (b"\x80\x04\x95" + bytes(40), b"\x08\0\0\0mgv2mgv2" + bytes(20), b"TFL3" * 8, b""):
        assert probe(sample(raw)) is None


@pytest.mark.parametrize("name", ("tiny", "with_data"))
def test_dump(name):
    raw = SAMPLES[name]
    view = load(raw)
    meta = view.metadata()
    assert meta["mge_version"] == "1.12.0" and meta["user_info"] == b"u"
    assert meta["test_cases"] == (1 if name == "with_data" else None)
    weight = view.tensors()[1]
    assert (weight["name"], weight["type"], weight["shape"]) == ("w", "F32", [1, 2])
    assert struct.unpack("<2f", weight["data"]) == (1, 2) and raw[weight["offset"] :][:8] == weight["data"]
    graph = view.graph()
    assert graph["errors"] == [] and graph["inputs"] == ["x"] and graph["outputs"] == ["y"]
    add = graph["nodes"][2]
    assert add["inputs"] == ["x", "w"] and add["param_type"] == "Elemwise" and add["attributes"] == {"mode": 16}  # ElemwiseMode.ADD
    assert len(graph["edges"]) == 2
    regions = view.regions()
    if name == "with_data":
        assert raw[regions[0]["offset"] :][: regions[0]["length"]] == b"TESTDATA"
    else:
        assert regions == []


def test_packed_and_v1():
    view = load(SAMPLES["tiny_packed"])
    assert view.metadata()["models"] == [{"name": "m", "model_decryption_method": "NONE"}]
    (region,) = view.regions()
    start = region["offset"]
    assert SAMPLES["tiny_packed"][start : start + region["length"]] == SAMPLES["tiny"]
    v1 = b"MGBS" + bytes(4) + struct.pack("<Q", 8) + b"\x01" * 8 + struct.pack("<I", 4) + b"graf"
    view = load(v1)
    assert [(r["name"], r["offset"], r["length"]) for r in view.regions()] == [("tensor data", 16, 8), ("v1 graph", 28, 4)]
    assert view.graph()["nodes"] == []


@pytest.mark.parametrize("name", SAMPLES)
def test_truncation_and_corruption(name):
    raw = SAMPLES[name]
    check_truncation(MegEngine, raw, "m.mge", cuts=60)
    rng = random.Random(4)
    for _ in range(100):
        broken = bytearray(raw)
        broken[rng.randrange(len(broken))] = rng.randrange(256)
        view = load(bytes(broken), tolerant=True)
        try:
            view.graph(), view.tensors(), view.metadata(), view.regions()
        except Exception as error:
            assert view.errors, repr(error)


@pytest.mark.skipif(not os.environ.get("MEGENGINE_SAMPLE_DIR"), reason="set MEGENGINE_SAMPLE_DIR to exported models")
def test_public_samples():
    for path in Path(os.environ["MEGENGINE_SAMPLE_DIR"]).glob("*.mge"):
        view = MegEngine(tolerant=False).open_fpath(str(path))
        graph = view.graph()
        assert graph["errors"] == [] and graph["nodes"] and graph["outputs"], path.name
        assert not any("size_mismatch" in t for t in view.tensors()), path.name
