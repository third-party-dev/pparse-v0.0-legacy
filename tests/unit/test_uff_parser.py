import io
import os
import random
import struct
from pathlib import Path

import pytest
from format_checks import check_truncation

from thirdparty.pparse.lazy.uff import probe
from thirdparty.pparse.lib.identify import ProbeInput, Rank
from thirdparty.pparse.view.uff import Uff

LAB = Path(__file__).parents[1] / "data" / "uff"
SAMPLES = {name: (LAB / name).read_bytes() for name in ("tiny.uff", "tiny.pbtxt")}


def load(raw, name, tolerant=False):
    return Uff(tolerant=tolerant).from_bytesio(io.BytesIO(raw), name)


def sample(data, name="m.pb"):
    return ProbeInput(name, None, len(data), data, b"")


def test_probe():
    for name, raw in SAMPLES.items():
        assert probe(sample(raw, name)).rank == Rank.STRUCTURE, name
    assert probe(sample(b"", "m.uff")).rank == Rank.EXTENSION
    for raw in (b"\x08\x07\x12\x07pytorch", b'version: 1\nlayer { name: "a" }', b"", b"\x0a\x04node"):
        assert probe(sample(raw)) is None, raw


@pytest.mark.parametrize("name", SAMPLES)
def test_tensors_and_graph(name):
    raw = SAMPLES[name]
    view = load(raw, name)
    meta = view.metadata()
    assert (meta["version"], meta["graphs"]) == (1, ["main"])
    assert meta["descriptors"] == {"tensorflow_extension": 1}
    (weight,) = view.tensors()
    assert (weight["name"], weight["type"], weight["shape"], weight["ref"]) == ("w", "F32", [2], "weights_w")
    assert struct.unpack("<2f", weight["data"]) == (1, 2)
    if name.endswith(".uff"):
        assert raw[weight["offset"] :][:8] == weight["data"]
    graph = view.graph()
    assert graph["errors"] == [] and graph["inputs"] == ["x"] and graph["outputs"] == ["y"]
    assert graph["nodes"][2]["inputs"] == ["x", "w"] and graph["nodes"][2]["attributes"] == {"operation": "add"}
    assert len(graph["edges"]) == 3


@pytest.mark.parametrize("name", SAMPLES)
def test_truncation_and_corruption(name):
    raw = SAMPLES[name]
    check_truncation(Uff, raw, name, cuts=60)
    rng = random.Random(7)
    for _ in range(100):
        broken = bytearray(raw)
        broken[rng.randrange(len(broken))] = rng.randrange(256)
        view = load(bytes(broken), name, tolerant=True)
        try:
            view.graph(), view.tensors(), view.metadata()
        except Exception as error:
            assert view.errors, repr(error)


@pytest.mark.skipif(not os.environ.get("UFF_SAMPLE_DIR"), reason="set UFF_SAMPLE_DIR to exported models")
def test_public_samples():
    for path in Path(os.environ["UFF_SAMPLE_DIR"]).rglob("*"):
        if path.suffix not in (".uff", ".pbtxt"):
            continue
        view = Uff(tolerant=False).open_fpath(str(path))
        assert view.graph()["errors"] == [], path.name
        tensors = view.tensors()
        assert not any("size_mismatch" in t for t in tensors), path.name
        if path.suffix == ".uff":
            assert all(t["data"] is not None and t["offset"] is not None for t in tensors), path.name
