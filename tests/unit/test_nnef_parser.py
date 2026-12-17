import gzip
import io

import pytest
from fixtures_tar import tar_bytes
from fixtures_xir_hailo_nnef import GRAPH, QUANT, dat
from pparse_fixtures import bytes_extraction

import thirdparty.pparse.lib as pparse
from thirdparty.pparse.lazy.nnef import configure_pparser, probe
from thirdparty.pparse.lib.audit import audit
from thirdparty.pparse.lib.identify import ProbeInput, Rank
from thirdparty.pparse.view.nnef import Nnef


def test_nnef_archive_and_directory(tmp_path):
    records = {"graph.nnef": GRAPH, "graph.quant": QUANT, "weights/w.dat": dat()}
    for name, value in records.items():
        path = tmp_path / name
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(value)
    archive = tmp_path / "tiny.tgz"
    archive.write_bytes(gzip.compress(tar_bytes([{"path": name, "data": value} for name, value in records.items()], "ustar")))
    for path in (tmp_path, archive):
        view = Nnef(tolerant=False).open_fpath(path)
        assert view.graph()["errors"] == [] and len(view.graph()["edges"]) == 2
        weight, = view.tensors()
        assert not weight["data"].is_complete()
        assert weight["data"].value == b"\x01\x02"
        assert weight["quantization"]["arguments"][1]["value"] == [0.25, 0.5]
        assert weight["type"] == "U8" and not weight["shape_mismatch"]
        assert audit(view._extraction).ok


def test_nnef_probe_partial_and_untrusted_labels():
    raw = dat()
    assert probe(ProbeInput("tensor.bin", "tensor.bin", len(raw), raw)).rank == Rank.STRUCTURE
    assert probe(ProbeInput("other.dat", "other.dat", 4, b"data")) is None
    assert probe(ProbeInput("graph.nnef", "graph.nnef", len(GRAPH), GRAPH)).rank == Rank.STRUCTURE
    view = Nnef(tolerant=False).from_bytesio(io.BytesIO(GRAPH.replace(b"weights/w", b"../unsafe")))
    weight, = view.tensors()
    assert weight["data_file"] is None and weight["regions"][0]["kind"] == "missing"
    for cut in (2, 120, 129):
        partial = Nnef(tolerant=False).from_bytesio(io.BytesIO(raw[:cut]), "tensor.dat")
        assert isinstance(partial.errors[0], pparse.EndOfDataException)
    bad = raw[:8] + b"\xff" * 4 + raw[12:]
    with pytest.raises(pparse.UnsupportedFormatException):
        Nnef(tolerant=False).from_bytesio(io.BytesIO(bad), "tensor.dat")


def test_nnef_legacy_offset_and_xml(tmp_path):
    extraction = bytes_extraction(dat(legacy=True), "tensor.dat")
    root = configure_pparser()(extraction).new_result_root()
    root.load()
    assert root.value["offset"] == 132 and audit(extraction).ok
    path = tmp_path / "nnef.xml"
    pparse.save_xml(extraction, path, fidelity="resume")
    tensor, = Nnef(extraction=pparse.load_xml(path)).tensors()
    assert tensor["data"].value == b"\x01\x02"


def test_nnef_scanner_claims_archive_members(tmp_path):
    from thirdparty.pparse.scan.config import ScanConfig
    from thirdparty.pparse.scan.scanner import Scanner

    archive = tmp_path / "tiny.tgz"
    archive.write_bytes(gzip.compress(tar_bytes(
        [{"path": "model/graph.nnef", "data": GRAPH}, {"path": "model/graph.quant", "data": QUANT},
         {"path": "model/weights/w.dat", "data": dat()}], "ustar"
    )))
    result = Scanner(ScanConfig(parsers=["gzip", "tar", "nnef"])).scan(str(tmp_path))
    group, = result.groups.values()
    weight, = Nnef(extraction=group.extraction).tensors()
    assert weight["data"].value == b"\x01\x02"
