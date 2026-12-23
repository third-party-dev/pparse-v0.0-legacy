import io
import os
import random
import struct
from pathlib import Path

import pytest
from format_checks import check_truncation

from thirdparty.pparse.lazy.kmodel import probe
from thirdparty.pparse.lib.identify import ProbeInput, Rank
from thirdparty.pparse.view.kmodel import KModel

LAB = Path(__file__).parents[1] / "data" / "kmodel"
SAMPLES = {v: (LAB / f"v{v}.kmodel").read_bytes() for v in (3, 4, 5, 6, 7)}


def load(raw, tolerant=False):
    return KModel(tolerant=tolerant).from_bytesio(io.BytesIO(raw), "model.kmodel")


@pytest.mark.parametrize("version", SAMPLES)
def test_probe_and_version(version):
    raw = SAMPLES[version]
    found = probe(ProbeInput("m.kmodel", None, len(raw), raw, b""))
    assert found.rank == Rank.STRUCTURE
    assert load(raw).metadata()["version"] == version
    assert probe(ProbeInput("m.bin", None, len(raw), raw, b"")) is None or version > 3


def test_probe_rejects_others():
    for head in (b"LDMK" + bytes(28), struct.pack("<8I", 3, 1, 1, 1, 0, 0, 0, 0), b"GGUF" + bytes(28), b"LD"):
        assert probe(ProbeInput("m.kmodel", None, len(head), head, b"")) is None


def test_v3_layers():
    view = load(SAMPLES[3])
    graph = view.graph()
    assert [n["op_type"] for n in graph["nodes"]] == ["FULLY_CONNECTED", "SOFTMAX"]
    assert graph["edges"] == [dict(producer=0, tensor="main:64", consumer=1)]
    assert graph["inputs"] == ["main:0"] and graph["outputs"] == ["main:128"]
    weights, bias = view.tensors()
    assert weights["shape"] == [2, 3] and struct.unpack("<6f", weights["data"]) == tuple(range(6))
    assert bias["shape"] == [3] and SAMPLES[3][bias["offset"] :][: bias["nbytes"]] == bias["data"]


def test_v4_constants_weights_and_graph():
    view = load(SAMPLES[4])
    graph = view.graph()
    matmul, copy = graph["nodes"]
    assert matmul["op_type"] == "matmul" and matmul["attributes"]["activation_max"] == 1.0
    assert matmul["inputs"] == ["main:0", "const:0", "layer0.bias"]
    assert copy["op_type"] == "memory_copy" and graph["edges"] == [dict(producer=0, tensor="main:16", consumer=1)]
    assert graph["inputs"] == ["main:0"] and graph["outputs"] == ["main:24"] and graph["errors"] == []
    tensors = {t["name"]: t for t in view.tensors()}
    assert struct.unpack("<4f", tensors["const:0"]["data"]) == (1, 2, 3, 4)
    assert struct.unpack("<2f", tensors["layer0.bias"]["data"]) == (0.5, 0.25)


@pytest.mark.parametrize("version", (5, 6, 7))
def test_modules_functions_sections(version):
    raw = SAMPLES[version]
    view = load(raw)
    (module,) = view.metadata()["modules"]
    assert module["kind"] == "stackvm" and module["functions"] == 1
    (function,) = view.functions()
    assert raw[function["text_offset"] :][: function["text_size"]] == bytes(range(10))
    regions = {r["name"]: r for r in view.regions()}
    assert set(regions) == {"module0.rdata", "module0.text"}
    assert raw[regions["module0.rdata"]["offset"] :][:8] == b"R" * 8
    graph = view.graph()
    assert len(graph["nodes"]) == 1
    if version == 5:
        assert graph["inputs"] == ["input:0"] and graph["nodes"][0]["outputs"] == ["output:0"]
        assert view.functions()[0]["inputs"] == [dict(name="input:0", type="F32", shape=[1, 4])]
        assert module["mempools"] == {"rdata": 8, "data": 64}


@pytest.mark.parametrize("version", SAMPLES)
def test_truncation_and_corruption(version):
    raw = SAMPLES[version]
    check_truncation(KModel, raw, "model.kmodel", cuts=120)
    rng = random.Random(version)
    for _ in range(100):
        broken = bytearray(raw)
        broken[rng.randrange(len(broken))] = rng.randrange(256)
        view = load(bytes(broken), tolerant=True)
        try:
            view.graph(), view.tensors(), view.regions(), view.metadata()
        except (KeyError, IndexError) as error:
            assert view.errors, error


def test_short_body_keeps_the_layer_table():
    view = load(SAMPLES[4][:-4], tolerant=True)
    assert view.errors and [n["op_type"] for n in view.graph()["nodes"]] == ["matmul", "memory_copy"]


def test_huge_counts():
    for raw in (b"LDMK" + struct.pack("<9I", 4, 0, 0, 0, 0, 1 << 31, 0, 0, 0), b"LDMK" + struct.pack("<7I", 7, 0, 8, 1 << 31, 0, 0, 0)):
        assert load(raw, tolerant=True).errors


@pytest.mark.skipif(not os.environ.get("KMODEL_SAMPLE_DIR"), reason="set KMODEL_SAMPLE_DIR to exported models")
def test_public_samples():
    for path in Path(os.environ["KMODEL_SAMPLE_DIR"]).glob("*.kmodel"):
        if path.read_bytes()[:2] == b"PK":
            continue  # one upstream download is a zip archive named .kmodel
        view = KModel().open_fpath(str(path))
        # test1.kmodel is published 4 bytes short of its node table.
        assert not view.errors or path.name == "test1.kmodel", path.name
        assert all(t["data"] is not None for t in view.tensors()), path.name
        nodes = view.graph()["nodes"]
        assert nodes and all(not n["op_type"].startswith(("opcode_", "type_")) for n in nodes), path.name
