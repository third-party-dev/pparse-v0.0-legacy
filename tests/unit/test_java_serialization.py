"""Static Java serialization framing, handle aliases and byte windows."""

from __future__ import annotations

import gzip
import io
import struct
import zipfile
from pathlib import Path

import pytest
from fixtures_java_serialization import CUSTOM, DEFAULT_FIELDS, EXTERNAL_V1, EXTERNAL_V2, HANDLES
from pparse_fixtures import bytes_extraction, roundtrip

import thirdparty.pparse.lib as pparse
from thirdparty.pparse.lazy.java_serialization import configure_pparser, probe
from thirdparty.pparse.lib.audit import audit
from thirdparty.pparse.lib.identify import ProbeInput, Rank
from thirdparty.pparse.scan import ScanConfig, Scanner
from thirdparty.pparse.view.java_serialization import JavaSerialization


def _view(raw: bytes, profile: bool = False) -> JavaSerialization:
    return JavaSerialization(tolerant=False, collection_profile=profile).from_bytesio(io.BytesIO(raw))


def test_probe_checks_header_version_and_ranks() -> None:
    assert probe(ProbeInput("any", "any", len(HANDLES), HANDLES)).rank == Rank.STRUCTURE
    assert probe(ProbeInput("any", "any", 4, HANDLES[:4])).rank == Rank.MAGIC
    assert probe(ProbeInput("any.ser", "any.ser", 3, HANDLES[:3])) is None
    assert probe(ProbeInput("any.ser", "any.ser", 4, b"\xac\xed\x00\x04")) is None


def test_handles_self_references_and_lazy_arrays() -> None:
    obj = _view(HANDLES)
    first, array, reference, reset, last = list(obj.roots())
    assert first["handle"] == reference["target_handle"] == last["handle"] == 0x7E0000
    assert reference["target"] == 0 and last["epoch"] == reset["epoch"] == 1
    assert array["primitive"] == dict(kind="I", size=2, offset=36, length=8)
    assert not array["bytes"].is_loaded()
    assert struct.unpack(">ii", obj.payload(obj.records.index(array)).read(8)) == (1, 2)
    assert obj.coverage()["interpreted"] == len(HANDLES)
    obj = _view(DEFAULT_FIELDS)
    assert [node["offset"] for node in obj.roots()] == [4, 125, 170, 242]
    edges = list(obj.references())
    assert len(edges) >= 3
    assert all(obj.records[target]["epoch"] == obj.records[source]["target_epoch"] for source, target in edges)
    assert obj.coverage()["interpreted"] == len(DEFAULT_FIELDS)


@pytest.mark.parametrize("raw,offset", [(CUSTOM, 48), (EXTERNAL_V1, 41)])
def test_unverified_slots_remain_opaque(raw: bytes, offset: int) -> None:
    for profile in (False, True):
        obj = _view(raw, profile)
        assert obj.coverage()["interpreted"] == offset
        assert obj.coverage()["regions"][0]["offset"] == offset


def test_v2_external_and_modified_utf8() -> None:
    obj = _view(EXTERNAL_V2)
    assert [record["offset"] for record in obj.roots()] == [4, 59]
    assert obj.coverage()["interpreted"] == 62
    string = bytes.fromhex("aced0005740008c080eda0bdedb880")
    assert _view(string).string(0) == "\0😀"


def test_resumable_short_stream_at_every_cut() -> None:
    source = bytes_extraction(HANDLES, "full").data()
    for cut in range(len(HANDLES)):
        data = pparse.SplicedData(source, [(pparse.SplicedData.DATA, 0, cut)])
        parser = configure_pparser().from_reader(pparse.Range.open_ended(data.open()))
        root = parser.new_result_root()
        with pytest.raises(pparse.EndOfDataException):
            root.load()
        data.add(cut, len(HANDLES) - cut)
        data.finalize()
        root.load()
        assert [root.value["records"][i]["offset"] for i in root.value["roots"]] == [4, 13, 44, 49, 50]


@pytest.mark.parametrize("fidelity", ["index", "values", "resume"])
def test_maps_xml_and_audit(fidelity: str) -> None:
    data = bytes_extraction(b"head" + DEFAULT_FIELDS + b"tail", "whole").data()
    parser = configure_pparser().from_reader(pparse.Range(data.open(4), len(DEFAULT_FIELDS)))
    root = parser.new_result_root()
    root.load()
    first, _, second = roundtrip(parser.source(), fidelity=fidelity)
    assert first == second
    report = audit(parser.source())
    assert report.ok, str(report)


def test_xml_resume_and_invalid_handle(tmp_path: Path) -> None:
    path = tmp_path / "partial.ser"
    path.write_bytes(HANDLES[:42])
    obj = JavaSerialization(tolerant=False).open_fpath(str(path))
    assert not obj.complete
    xml = pparse.save_xml_string(obj._extraction, fidelity="resume")
    path.write_bytes(HANDLES)
    restored = pparse.load_xml(xml.encode(), allow_append=True)
    root = restored.results()["java_serialization"]
    root.load()
    assert len(root.value["roots"]) == 5
    bad = _view(bytes.fromhex("aced000571007e0000"))
    assert bad.coverage()["interpreted"] == 4
    assert "handle" in bad.coverage()["regions"][0]["evidence"]


@pytest.mark.parametrize("wrapper", ["gzip", "zip"])
def test_scanner_wrapper(tmp_path: Path, wrapper: str) -> None:
    if wrapper == "gzip":
        (tmp_path / "wrapped.bin.gz").write_bytes(gzip.compress(HANDLES))
    else:
        with zipfile.ZipFile(tmp_path / "wrapped.zip", "w") as out:
            out.writestr("wrapped.bin", HANDLES)
    result = Scanner().scan(str(tmp_path))
    ex = next(ex for ex in result.extractions.values() if "java_serialization" in ex.results())
    assert len(list(JavaSerialization(ex).roots())) == 5


def test_collection_profile_uses_exact_descriptor_and_bounds() -> None:
    name = b"java.util.ArrayList"
    descriptor = b"\x72" + struct.pack(">H", len(name)) + name + struct.pack(">qBH", 8683452581122892189, 3, 1)
    descriptor += b"I\x00\x04size\x78\x70"
    payload = b"\x00\x00\x00\x01\x77\x04\x00\x00\x00\x01\x74\x00\x01x\x78"
    raw = b"\xac\xed\x00\x05\x73" + descriptor + payload
    strict = _view(raw)
    assert strict.coverage()["regions"][0]["offset"] == len(raw) - len(payload)
    approved = _view(raw, profile=True)
    assert next(approved.roots())["length"] == len(raw) - 4
    assert approved.coverage()["interpreted"] == len(raw) - 4
    damaged = raw[:-6] + b"\x02" + raw[-5:]
    mismatch = _view(damaged, profile=True)
    assert "counts disagree" in mismatch.coverage()["regions"][0]["evidence"]


def test_hostile_string_and_array_lengths() -> None:
    length = bytes.fromhex("aced00057c7fffffffffffffff")
    assert _view(length).coverage()["regions"][0]["offset"] == 4
    bad = HANDLES[:32] + bytes.fromhex("7fffffff") + HANDLES[36:]
    array = _view(bad)
    assert array.coverage()["regions"][0]["offset"] == 32
