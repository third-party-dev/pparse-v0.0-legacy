import io
import os
import random
import struct
from pathlib import Path

import pytest
from format_checks import check_truncation

from thirdparty.pparse.lazy.tengine import probe
from thirdparty.pparse.lib.identify import ProbeInput, Rank
from thirdparty.pparse.view.tengine import Tengine

RAW = (Path(__file__).parents[1] / "data" / "tengine" / "tiny.tmfile").read_bytes()


def load(raw=RAW, tolerant=False):
    return Tengine(tolerant=tolerant).from_bytesio(io.BytesIO(raw), "tiny.tmfile")


def sample(name, data):
    return ProbeInput(name, None, len(data), data, b"")


def test_probe():
    assert probe(sample("m.bin", RAW)).rank == Rank.STRUCTURE
    broken = RAW[:8] + struct.pack("<I", 12) + RAW[12:]
    assert probe(sample("m.tmfile", broken)).rank == Rank.EXTENSION and probe(sample("m.bin", broken)) is None
    for data in (b"\x02\0\0\0" + bytes(40), struct.pack("<4HI", 2, 0, 0, 0, 1 << 20) + bytes(40), b"TFL3" * 4, b""):
        assert probe(sample("m.bin", data)) is None


def test_metadata_tensors_and_graph():
    view = load()
    meta = view.metadata()
    assert meta["source_format"] == "ONNX" and meta["subgraphs"][0]["nodes"] == 5
    tensors = {t["name"]: t for t in view.tensors()}
    weight = tensors["weight"]
    assert (weight["type"], weight["shape"], weight["data"]) == ("U8", [2, 2], bytes(range(4)))
    assert weight["quant"] == [dict(zero_point=2, scale=0.25, width=8)]
    assert struct.unpack("<2i", tensors["bias"]["data"]) == (5, -5)
    assert RAW[tensors["bias"]["offset"] :][:8] == tensors["bias"]["data"]
    assert tensors["data"]["data"] is None and tensors["data"]["kind"] == "input"
    graph = view.graph()
    assert graph["errors"] == [] and graph["inputs"] == ["data"] and graph["outputs"] == ["out"]
    fc, relu = graph["nodes"][3:]
    assert fc["op_type"] == "FullyConnected" and fc["attributes"] == {"num_output": 2}
    assert relu["attributes"]["negative_slope"] == pytest.approx(0.1)
    assert dict(producer=3, tensor="fc", consumer=4) in graph["edges"] and len(graph["edges"]) == 4


def test_unknown_parameter_revision_is_kept_as_words():
    operator = RAW.index(struct.pack("<3I", 2, 1, 11)) + 4  # the parameter word, then the operator table
    grown = bytearray(RAW)
    # Point the block 12 bytes before the operator table, so it is larger than the struct.
    grown[operator + 8 : operator + 12] = struct.pack("<I", operator - 12)
    fc = load(bytes(grown)).graph()["nodes"][3]
    assert "raw_words" in fc["attributes"] and len(fc["attributes"]["raw_words"]) == 3


def test_truncation_and_corruption():
    check_truncation(Tengine, RAW, "tiny.tmfile", cuts=150)
    rng = random.Random(1)
    for _ in range(200):
        broken = bytearray(RAW)
        broken[rng.randrange(len(broken))] = rng.randrange(256)
        view = load(bytes(broken), tolerant=True)
        try:
            view.graph(), view.tensors(), view.metadata()
        except (KeyError, IndexError) as error:
            assert view.errors, error


@pytest.mark.skipif(not os.environ.get("TENGINE_SAMPLE_DIR"), reason="set TENGINE_SAMPLE_DIR to exported models")
def test_public_samples():
    for path in Path(os.environ["TENGINE_SAMPLE_DIR"]).glob("*.tmfile"):
        view = Tengine(tolerant=False).open_fpath(str(path))
        graph = view.graph()
        assert graph["errors"] == [] and graph["nodes"], path.name
        assert not any(n["op_type"].startswith("op_") for n in graph["nodes"]), path.name
        assert not any("size_mismatch" in t for t in view.tensors()), path.name
