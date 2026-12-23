import io
import os
import random
import struct
from pathlib import Path

import pytest
from format_checks import check_truncation

from thirdparty.pparse.lazy.cntk import probe
from thirdparty.pparse.lib.identify import ProbeInput, Rank
from thirdparty.pparse.view.cntk import Cntk

LAB = Path(__file__).parents[1] / "data" / "cntk"
V1 = (LAB / "tiny_v1.cmf").read_bytes()
V2 = (LAB / "tiny_v2.model").read_bytes()


def load(raw, tolerant=False):
    return Cntk(tolerant=tolerant).from_bytesio(io.BytesIO(raw), "m.model")


def sample(data):
    return ProbeInput("m.model", None, len(data), data, b"")


def test_probe():
    assert probe(sample(V1)).rank == Rank.MAGIC
    assert probe(sample(V2)).rank == Rank.STRUCTURE
    assert probe(sample(b"ktnc" + bytes(20))).rank == Rank.MAGIC
    for raw in (b"", b"\x08\x07\x12\x07pytorch", b"\x12\x04spam", b"B\0C\0X\0\0\0"):
        assert probe(sample(raw)) is None


def test_v1():
    view = load(V1)
    assert view.metadata()["version"] == 14 and view.metadata()["Output"] == ["z"]
    (weight,) = view.tensors()
    assert (weight["name"], weight["type"], weight["shape"]) == ("W", "F32", [2, 2])
    assert struct.unpack("<4f", weight["data"]) == (1, 2, 3, 4) and V1[weight["offset"] :][:16] == weight["data"]
    graph = view.graph()
    assert [(n["name"], n["op_type"]) for n in graph["nodes"]] == [("x", "InputValue"), ("W", "LearnableParameter"),
                                                                   ("z", "Times")]
    assert graph["inputs"] == ["x"] and graph["errors"] == [] and len(graph["edges"]) == 2
    (region,) = view.regions()
    assert region["name"] == "node records" and region["offset"] + region["length"] < len(V1)


@pytest.mark.parametrize("large", (False, True))
def test_v2(large):
    raw = b"ktnc" + struct.pack("<I", len(V2)) + V2 + b"payload" if large else V2
    view = load(raw)
    assert view.metadata()["type"] == "CompositeFunction" and view.metadata()["root"] == "Times1"
    (weight,) = view.tensors()
    assert (weight["name"], weight["kind"], weight["type"], weight["shape"]) == ("W1", "parameter", "F32", [2, 1])
    assert struct.unpack("<2f", weight["data"]) == (5, 6) and raw[weight["offset"] :][:8] == weight["data"]
    graph = view.graph()
    assert graph["errors"] == [] and graph["inputs"] == ["X1"] and graph["outputs"] == ["Times1_Output_0"]
    assert [(n["op_type"], n["inputs"]) for n in graph["nodes"]] == [("Times", ["W1", "X1"])]
    if large:
        (region,) = view.regions()
        assert raw[region["offset"] :] == b"payload" and region["length"] == 7


@pytest.mark.parametrize("raw", (V1, V2), ids=("v1", "v2"))
def test_truncation_and_corruption(raw):
    check_truncation(Cntk, raw, "m.model", cuts=60)
    rng = random.Random(6)
    for _ in range(100):
        broken = bytearray(raw)
        broken[rng.randrange(len(broken))] = rng.randrange(256)
        view = load(bytes(broken), tolerant=True)
        try:
            view.graph(), view.tensors(), view.metadata()
        except Exception as error:
            assert view.errors, repr(error)


@pytest.mark.skipif(not os.environ.get("CNTK_SAMPLE_DIR"), reason="set CNTK_SAMPLE_DIR to exported models")
def test_public_samples():
    for path in Path(os.environ["CNTK_SAMPLE_DIR"]).iterdir():
        view = Cntk(tolerant=False).open_fpath(str(path))
        graph = view.graph()
        assert graph["errors"] == [] and graph["nodes"] and all(n["op_type"] for n in graph["nodes"]), path.name
        tensors = view.tensors()
        assert tensors and not any("size_mismatch" in t or t["data"] is None for t in tensors), path.name
