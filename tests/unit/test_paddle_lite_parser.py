"""Paddle Lite ``.nb`` (FORMAT-paddle.md P5): probe, header, topology, parameter records, graph, regions."""

import io
import os
import struct
from pathlib import Path

import pytest
from fixtures_batch import DATA
from format_checks import check_probe, check_truncation, sample

import thirdparty.pparse.lib as pparse
from thirdparty.pparse.lazy.paddle_lite import probe
from thirdparty.pparse.lib.identify import Rank
from thirdparty.pparse.view.paddle_lite import PaddleLite

V2 = (DATA / "paddle_lite" / "tiny_v2.nb").read_bytes()
V1 = (DATA / "paddle_lite" / "tiny_v1.nb").read_bytes()
VALUES = {"fc.b": [0.5, -0.5], "fc.w": [[0.125 * (2 * r + c) for c in range(2)] for r in range(4)], "q.scale": [1, -2, 3]}
# records start after header (26) + topology + params header (12)
TOPO = struct.unpack_from("<Q", V2, 18)[0]
FIRST = 26 + TOPO + 12


def load(raw, name="m.nb", tolerant=False):
    return PaddleLite(tolerant=tolerant).from_bytesio(io.BytesIO(raw), name)


def test_probe_and_no_false_positives():
    check_probe(probe, {"paddle-lite", "paddle-lite-v1"}, [V1, V2])
    found = probe(sample(V2, "m.bin"))
    assert found.rank == Rank.STRUCTURE and "meta_version 2, opt v2.99.0" in found.reason


def test_vpmn_is_not_paddle():
    raw = b"VPMN" + bytes(60)
    assert probe(sample(raw, "x.nb")) is None
    with pytest.raises(pparse.UnsupportedFormatException):
        load(raw, "x.nb")


def test_topology_past_the_end_is_magic_only():
    assert probe(sample(V2[:200], "m.nb")).rank == Rank.MAGIC


@pytest.mark.parametrize("raw", [V2, V1], ids=["v2", "v1"])
def test_parameters(raw):
    view = load(raw)
    assert view.problems() == []
    assert view.tensor_names() == ["fc.b", "fc.w", "q.scale"]
    assert [(r["type"], r["shape"]) for r in view.records()] == [("F32", [2]), ("F32", [4, 2]), ("I8", [3])]
    for name, values in VALUES.items():
        tensor = view.tensor(name)
        assert tensor.as_numpy().tolist() == values
        start, end = tensor.get_offsets()
        assert raw[start:end] == tensor.get_data_bytes()
    assert view.coverage()["fraction"] == 1.0


def test_v2_header_and_records():
    view = load(V2)
    header = view.header()
    assert (header["meta_version"], header["opt_version"], header["param_count"], header["max_tensor_size"]) == (2, "v2.99.0", 3, 32)
    records = [r["record"] for r in view.records()]
    assert [r["fb_offset"] for r in records] == [4, 8, 12]
    assert records[0]["offset"] == FIRST
    for a, b in zip(records, records[1:]):
        assert a["offset"] + 4 + a["total_size"] == b["offset"]
    assert records[-1]["offset"] + 4 + records[-1]["total_size"] == len(V2)


def test_regions_tile_the_file():
    for raw in (V1, V2):
        regions = load(raw).regions()
        at = 0
        for region in regions:
            assert region["offset"] == at, region
            at += region["length"]
        assert at == len(raw)
        assert {r["name"] for r in regions if r["kind"] == "data"} == set(VALUES)


def test_graph_and_metadata():
    view = load(V2)
    block = view.graph()["blocks"][0]
    assert [n["op_type"] for n in block["nodes"]] == ["feed", "fc", "fetch"]
    assert block["nodes"][1]["inputs"] == {"Input": ["x"], "W": ["fc.w"], "Bias": ["fc.b"]}
    assert block["nodes"][1]["attributes"] == {"in_num_col_dims": 1, "activation_type": "relu", "alpha": 0.0, "padding_weights": True, "shape": [1, 2]}
    assert block["inputs"] == [{"name": "x", "col": 0}] and block["outputs"] == [{"name": "y", "col": 0}]
    assert block["unresolved"] == []
    assert [p["name"] for p in view.program().persistable()] == view.tensor_names()
    meta = view.metadata()
    assert meta["program_version"] == {"raw": 2001003, "text": "2.1.3"} and meta["op_versions"] == {"fc": 1}


def test_trailing_bytes_are_opaque():
    view = load(V2 + b"tail")
    assert [(r["kind"], r["offset"], r["length"]) for r in view.regions()][-1] == ("opaque", len(V2), 4)


def test_naive_buffer_is_kept_opaque():
    raw = struct.pack("<QQ", 1, 8) + b"fc_0.w_0" + bytes(40)
    assert probe(sample(raw, "param.nb")).rank == Rank.EXTENSION
    assert probe(sample(raw, "param.bin")) is None
    view = load(raw, "param.nb")
    assert view.header()["form"] == "naive"
    assert [(r["kind"], r["length"]) for r in view.regions()] == [("opaque", len(raw))]
    with pytest.raises(pparse.UnsupportedFormatException):
        load(raw, "param.bin")


def test_truncation():
    check_truncation(PaddleLite, V2, "m.nb")
    check_truncation(PaddleLite, V1, "m.nb")


def patched(offset, fmt, value):
    raw = bytearray(V2)
    struct.pack_into(fmt, raw, offset, value)
    return bytes(raw)


@pytest.mark.parametrize(
    "raw, expect",
    [
        (patched(26 + TOPO + 6, "<H", 65535), "cannot fit"),  # param count with no data for it
        (patched(26 + TOPO + 4, "<H", 2), "header_size 2"),  # header_size below 6
        (patched(FIRST + 4, "<I", 0x10000), "fb_offset"),  # fb_offset >= total_size
        (patched(FIRST + 4, "<I", 0), "fb_offset"),
    ],
)
def test_hostile_records_become_problems(raw, expect):
    view = load(raw, tolerant=True)
    assert any(expect in p for p in view.problems()), view.problems()
    assert view.regions()[-1]["kind"] == "opaque"


@pytest.mark.parametrize("patch", [(FIRST, "<I", 0xFFFFFF00), (18, "<Q", 1 << 50), (18, "<Q", 2)])
def test_hostile_sizes_finish(patch):
    view = load(patched(*patch), tolerant=True)
    assert view.errors
    assert all(isinstance(e, (pparse.EndOfDataException, pparse.UnsupportedFormatException)) for e in view.errors)


SAMPLES = os.environ.get("PPARSE_PADDLE_SAMPLES")


@pytest.mark.skipif(not SAMPLES, reason="set PPARSE_PADDLE_SAMPLES to a directory with squeezenet1.1.nb")
def test_squeezenet():
    raw = (Path(SAMPLES) / "squeezenet1.1.nb").read_bytes()
    assert probe(sample(raw[:65536], "squeezenet1.1.nb", size=len(raw))).rank == Rank.STRUCTURE
    view = load(raw, "squeezenet1.1.nb")
    records = view.records()
    assert len(records) == 52 and {r["type"] for r in records} == {"F32"} and view.problems() == []
    assert [r["name"] for r in records] == sorted(r["name"] for r in records)
    assert len(view.graph()["blocks"][0]["nodes"]) == 41 and view.graph()["blocks"][0]["unresolved"] == []
    assert view.coverage()["fraction"] == 1.0
    assert view.metadata()["opt_version"] == "v2.9.1"
