import io
import json
import os
import random
from pathlib import Path

import pytest
from format_checks import check_truncation

from thirdparty.pparse.lazy.flatbuffers import probe
from thirdparty.pparse.lib.identify import ProbeInput, Rank
from thirdparty.pparse.view.kann import Kann

LAB = Path(__file__).parents[1] / "data" / "kann"
RAW = (LAB / "tiny.kgraph").read_bytes()


def load(raw=RAW, tolerant=False):
    return Kann(tolerant=tolerant).from_bytesio(io.BytesIO(raw), "m.kgraph")


def compare(view, oracle):
    graph = view.graph()
    assert graph["errors"] == []
    assert [[n["name"], n["op_type"]] for n in graph["nodes"]] == oracle["nodes"]
    assert [[t["name"], t["source_type"], t["shape"]] for t in view.tensors()] == oracle["params"]


def test_probe():
    found = probe(ProbeInput("m.kgraph", None, len(RAW), RAW, b""))
    assert found.rank == Rank.STRUCTURE and found.label == "KaNN graph"
    assert probe(ProbeInput("m.bin", None, 8, b"\xff\xff\0\0KaNN", b"")) is None


def test_matches_flatc():
    view = load()
    compare(view, json.loads((LAB / "tiny.kgraph.oracle.json").read_text()))
    weights, biases = view.tensors()
    assert weights["type"] == "I8" and weights["data"] == [1, -2, 3, -4]
    assert weights["scale"] == 0.5 and weights["zero_point"] == 0
    assert biases["data"] is None
    conv = view.graph()["nodes"][0]
    assert conv["relu"] and conv["attributes"] == {"kernel size": [1, 1], "order": 0, "tiles": {"c0": "1"}}
    graph = view.graph()
    assert graph["edges"] == [dict(producer=0, tensor="h", consumer=1)]
    assert graph["inputs"] == ["x"] and graph["outputs"] == ["y"]
    assert view.metadata() == dict(graphs=1, arcs=3, nodes=2)


def test_truncation_and_corruption():
    check_truncation(Kann, RAW, "m.kgraph", cuts=200)
    rng = random.Random(0)
    for _ in range(100):
        raw = bytearray(RAW)
        for _ in range(3):
            raw[rng.randrange(len(raw))] = rng.randrange(256)
        view = load(bytes(raw), tolerant=True)
        try:
            view.graph(), view.tensors()
        except Exception as error:  # a damaged table may miss fields the view needs
            assert not isinstance(error, (RecursionError, MemoryError))


@pytest.mark.skipif(not os.environ.get("KANN_SAMPLE_DIR"), reason="set KANN_SAMPLE_DIR to kann-models-zoo graphs")
def test_public_samples():
    root = Path(os.environ["KANN_SAMPLE_DIR"])
    for path in root.glob("*.kgraph"):
        compare(load(path.read_bytes()), json.loads((root / "oracle" / f"{path.name}.oracle.json").read_text()))
