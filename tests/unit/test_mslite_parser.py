"""MindSpore Lite: the three schemas, external weights, the encrypted envelope. See docs/formats/FORMAT-mslite.md.

``tests/data/mslite/*.ms`` were written by flatc. The public MSL0 model is checked when PPARSE_MSLITE_SAMPLE names it.
"""

import io
import os
import shutil
import struct
from pathlib import Path

import pytest
from fixtures_mslite import MSL0, MSW, encrypted
from format_checks import check_probe, check_truncation, sample

import thirdparty.pparse.lib as pparse
from thirdparty.pparse.lazy.mslite import probe
from thirdparty.pparse.lib import Rank
from thirdparty.pparse.view.mslite import Mslite

DATA = Path(__file__).resolve().parent.parent / "data" / "mslite"
MSL2, V13, MSL1 = ((DATA / f"{name}.ms").read_bytes() for name in ("msl2", "msl2_v13", "msl1"))
PUBLIC = os.environ.get("PPARSE_MSLITE_SAMPLE")


def view(data, weights=None, name="m.ms"):
    found = Mslite(weights).from_bytesio(io.BytesIO(data), name)
    assert found.errors == []
    return found


def test_probe():
    check_probe(probe, {"mslite", "mslite-msl0", "mslite-encrypted", "mslite-msw"}, [MSL2, V13, MSL1, encrypted(), MSW])
    for data in (MSL2, MSL1, encrypted(), MSW):
        assert probe(sample(data, "blob")).rank == Rank.STRUCTURE
    assert probe(sample(MSL0, "m.ms")).rank == Rank.STRUCTURE
    assert probe(sample(MSL0, "m.bin")) is None  # no signature: the name is needed
    assert probe(sample(b"\0" * 64, "m.ms")) is None


def test_msl2_tensors():
    tensors = {t["name"]: t for t in view(MSL2, MSW).tensors()}
    found = view(MSL2, MSW)
    assert (tensors["w"]["type"], tensors["w"]["shape"], tensors["w"]["nbytes"]) == ("I8", [3, 2], 6)
    assert found.tensor_data(tensors["w"]) == bytes([1, 2, 3, 4, 5, 6])
    assert [q["scale"] for q in tensors["w"]["quantization"]] == [0.5, 0.25, 0.125]
    assert (tensors["b"]["data_file"], tensors["b"]["offset"]) == ("msl2.msw", 4096)
    assert struct.unpack("<3f", found.tensor_data(tensors["b"])) == (1.0, 2.0, 3.0)
    assert tensors["packed"]["packing"] == "FSE" and tensors["packed"]["nbytes"] == 3 and not tensors["packed"]["errors"]
    assert tensors["x"]["offset"] is None and found.tensor_data(tensors["x"]) is None


def test_missing_weights_keep_the_metadata():
    found = view(MSL2)
    bias = next(t for t in found.tensors() if t["name"] == "b")
    assert bias["shape"] == [3] and found.tensor_data(bias) is None
    assert [region["name"] for region in found.missing()] == ["msl2.msw"]
    assert view(MSL2, MSW).missing() == []


def test_weights_beside_the_model_are_found(tmp_path):
    shutil.copy(DATA / "msl2.ms", tmp_path / "msl2.ms")
    (tmp_path / "msl2.msw").write_bytes(MSW)
    found = Mslite().open_fpath(str(tmp_path / "msl2.ms"))
    assert found.missing() == [] and found.tensor_data(found.tensors()[2]) is not None


def test_msl2_graph():
    graph = view(MSL2).graph()
    assert [n["op_type"] for n in graph["nodes"]] == ["MatMulFusion", "Activation"]
    assert graph["nodes"][0]["attributes"] == {"transpose_b": True, "activation_type": 1}
    assert graph["edges"] == [dict(producer=0, tensor=3, consumer=1)]
    assert graph["subgraphs"][0]["nodes"] == [0, 1] and graph["errors"] == []


def test_operator_numbers_follow_the_release():
    nodes = view(V13).graph()["nodes"]
    assert [n["op_type"] for n in nodes] == ["While", "MatMul"]  # LSTMGrad and MatMulFusion since 1.5 / 1.6
    assert nodes[0]["attributes"] == {} and "attributes_note" in nodes[0]
    assert nodes[1]["attributes"] == {"transpose_a": True}
    msl1 = view(MSL1).graph()["nodes"][0]  # Add is tag 21 here; that number is BinaryCrossEntropyGrad... in MSL2
    assert (msl1["op_type"], msl1["attributes"]) == ("Add", {"activationType": 1})
    assert view(MSL0).graph()["nodes"][0]["op_type"] == "Add"


def test_provenance():
    assert view(MSL2).metadata() == dict(
        format="MSL2", name="tiny", producer="MindSpore Lite 2.3.0", framework_type=1, mempool_size=0, obfuscated=False)
    assert view(MSL0).metadata()["format"] == "MSL0"


@pytest.mark.parametrize("data", [MSL2, V13, MSL1, MSL0, MSW, encrypted()])
def test_every_byte_is_named(data):
    regions = view(data).regions()
    assert regions[0]["offset"] == 0 and regions[-1]["offset"] + regions[-1]["length"] == len(data)
    assert all(a["offset"] + a["length"] == b["offset"] for a, b in zip(regions, regions[1:]))
    assert not [r for r in regions if r["name"] == "unparsed"]


def test_encrypted_model_is_mapped_not_read():
    data = encrypted((40, 8))
    found = view(data)
    value = found.root_node().value
    assert value["format"] == "encrypted" and [c["cipher_length"] for c in value["chunks"]] == [40, 8]
    assert found.tensors() == [] and found.graph()["nodes"] == []
    assert found.coverage()["by_kind"]["encrypted"] == 48


@pytest.mark.parametrize("at,value", [(20, 1 << 30), (24, -5), (24, 1 << 30), (40, 7)])
def test_contradictory_encryption_lengths(at, value):
    data = bytearray(encrypted())
    struct.pack_into("<i", data, at, value)
    errors = Mslite().from_bytesio(io.BytesIO(bytes(data)), "m.ms").errors
    assert isinstance(errors[0], (pparse.UnsupportedFormatException, pparse.EndOfDataException))


def test_hostile_counts_and_indices():
    data = bytearray(MSL2)
    at = data.index(struct.pack("<IIII", 3, 0, 1, 2))
    struct.pack_into("<I", data, at + 8, 0xFFFFFFFF)
    assert any("out of range" in error for error in view(bytes(data)).graph()["errors"])
    struct.pack_into("<I", data, at, 0xFFFFFFFF)
    broken = Mslite().from_bytesio(io.BytesIO(bytes(data)), "m.ms")
    assert broken.errors and len(broken.tensors()) == 6


@pytest.mark.parametrize("data", [MSL2, MSL0, MSW, encrypted()])
def test_truncated(data):
    check_truncation(Mslite, data, "m.ms")


def test_claim_groups_the_weight_file(tmp_path):
    from thirdparty.pparse.scan import scan

    (tmp_path / "msl2.ms").write_bytes(MSL2)
    (tmp_path / "msl2.msw").write_bytes(MSW)
    groups = scan(str(tmp_path)).groups.values()
    assert [g.claim.parser for g in groups] == ["thirdparty.pparse.lazy.mslite"]


@pytest.mark.skipif(not PUBLIC, reason="PPARSE_MSLITE_SAMPLE is not set")
def test_public_mobilenetv2():
    found = Mslite().open_fpath(PUBLIC)
    graph, tensors = found.graph(), found.tensors()
    assert (found.metadata()["producer"], len(tensors), len(graph["nodes"])) == ("MindSpore Lite 1.0.0", 327, 135)
    assert sum(1 for t in tensors if t["nbytes"]) == 191 and not any(t["errors"] for t in tensors)
    assert graph["errors"] == [] and graph["outputs"] == [257]
    assert found.coverage()["fraction"] == 1.0
