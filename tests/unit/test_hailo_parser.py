import io
import struct

import pytest
from fixtures_xir_hailo_nnef import HN, har, hef
from pparse_fixtures import bytes_extraction

import thirdparty.pparse.lib as pparse
from thirdparty.pparse.lazy.hailo import configure_pparser, probe
from thirdparty.pparse.lib.audit import audit
from thirdparty.pparse.lib.identify import ProbeInput, Rank
from thirdparty.pparse.view.hailo import Hailo


@pytest.mark.parametrize("version,header_size", list(enumerate((32, 28, 44, 56))))
def test_hailo_hef_layout(version, header_size):
    raw = hef(version)
    match = probe(ProbeInput("data.bin", "data.bin", len(raw), raw))
    assert match.rank == Rank.MAGIC and f"v{version}" in match.reason
    view = Hailo(tolerant=False).from_bytesio(io.BytesIO(raw))
    assert view.complete
    assert view.metadata()["producer"]["sdk_version_str"] == "3.34.0"
    assert view.metadata()["header"]["header_size"] == header_size
    assert len(view.graph()["network_groups"]) == 1
    if version == 3:
        assert [(r["kind"], r["offset"]) for r in view.regions()][1:] == [("opaque", 4096), ("opaque", 4108)]


def test_hailo_har_and_hn_graph():
    raw = har()
    assert probe(ProbeInput("test.har", "test.har", len(raw), raw)).options["encoding"] == "har"
    view = Hailo(tolerant=False).from_bytesio(io.BytesIO(raw), "test.har")
    assert set(view.members()) == {"tiny.hn", "tiny.metadata.json"}
    assert view.metadata()["sdk_version"] == "5.3.0"
    assert view.graph()["edges"] == [dict(producer="x", consumer="y")]
    assert view.weights() is None
    assert probe(ProbeInput("trace.har", "trace.har", 11, b'{"log":{}}')) is None
    assert probe(ProbeInput("tiny.hn", "tiny.hn", len(HN), HN)).rank == Rank.STRUCTURE


def test_hailo_hostile_and_truncated_sections():
    raw = hef(3)
    for cut in (5, 50, 60, len(raw) - 1):
        view = Hailo(tolerant=False).from_bytesio(io.BytesIO(raw[:cut]))
        assert isinstance(view.errors[0], pparse.EndOfDataException)
    bad = raw[:28] + struct.pack(">I", 0xffffffff) + raw[32:]
    with pytest.raises(pparse.UnsupportedFormatException):
        Hailo(tolerant=False).from_bytesio(io.BytesIO(bad))


def test_hailo_hef_xml_and_audit(tmp_path):
    extraction = bytes_extraction(hef(), "tiny.hef")
    configure_pparser()(extraction).new_result_root().load()
    assert audit(extraction).ok
    path = tmp_path / "hef.xml"
    pparse.save_xml(extraction, path, fidelity="resume")
    restored = Hailo(extraction=pparse.load_xml(path))
    assert restored.metadata()["producer"]["sdk_version_str"] == "3.34.0"
    assert restored.regions()[0]["name"] == "CCWS"


def test_hailo_hef_nonzero_source_offset():
    raw = hef()
    prefix = b"container-prefix"
    source = bytes_extraction(prefix + raw + b"suffix", "outer.bin")
    member = pparse.BytesExtraction.child_of(source, "m.hef", pparse.Range(source.data().open(len(prefix)), len(raw)))
    configure_pparser()(member).new_result_root().load()
    view = Hailo(extraction=member)
    assert view.metadata()["producer"]["sdk_version_str"] == "3.34.0"
    assert view.regions()[0]["offset"] == len(raw) - len(b"ccws payload")
    assert audit(source).ok


def test_hailo_scanner_opens_har_members(tmp_path):
    from thirdparty.pparse.scan.config import ScanConfig
    from thirdparty.pparse.scan.scanner import Scanner

    archive = tmp_path / "tiny.har"
    archive.write_bytes(har())
    result = Scanner(ScanConfig(parsers=["hailo", "tar", "json"])).scan(str(tmp_path))
    files = {extraction.name().rsplit("/", 1)[-1]: extraction for extraction in result.extractions.values()}
    assert {"tiny.har", "tiny.hn", "tiny.metadata.json"} <= files.keys()
    assert "hailo" in files["tiny.hn"].results()
