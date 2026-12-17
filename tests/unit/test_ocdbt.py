"""OCDBT bounds, checksums, scoped traversal, XML and compression."""

from __future__ import annotations

from pathlib import Path

import pytest
from fixtures_ocdbt import ANCHOR, INTERIOR, STORE, VALUE, envelope, interior, manifest
from pparse_fixtures import bytes_extraction, roundtrip

import thirdparty.pparse.lib as pparse
from thirdparty.pparse.lazy.tensorstore_ocdbt import configure_pparser, probe
from thirdparty.pparse.lib.audit import audit
from thirdparty.pparse.lib.identify import ProbeInput, Rank
from thirdparty.pparse.scan import ScanConfig, Scanner
from thirdparty.pparse.view.tensorstore_ocdbt import Ocdbt


def _write(root: Path, files: dict, skip: bytes = b"") -> Path:
    for key, data in files.items():
        if key != skip:
            path = root / key.decode()
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_bytes(data)
    return root / "manifest.ocdbt"


def test_chained_base_composition_and_scope(tmp_path: Path) -> None:
    anchor = _write(tmp_path, STORE)
    view = Ocdbt(tolerant=False).open_fpath(str(anchor))
    snapshot = view.snapshot(1)
    assert snapshot.complete
    row = snapshot.lookup(b"test/.zarray")
    assert row.file == b"a/b/c/value"
    assert bytes(row.open().peek(row.length)) == VALUE
    assert snapshot.lookup(b"test/missing") is None
    assert all(not spans["gaps"] for spans in view.coverage()["files"].values())

    result = Scanner(ScanConfig()).scan(str(tmp_path))
    child = next(ex for name, ex in result.extractions.items() if name.endswith("test/.zarray"))
    assert "json" in child.results()
    assert bytes(child.open().peek(50)) == VALUE
    restricted = Scanner(ScanConfig(exclude=["a/b/c/*"])).scan(str(tmp_path))
    assert not any(name.endswith("test/.zarray") for name in restricted.extractions)
    assert not any(name.endswith("/a/b/c/value") for name in restricted.extractions)


def test_unavailable_value_preserves_key(tmp_path: Path) -> None:
    anchor = _write(tmp_path, STORE, skip=b"a/b/c/value")
    view = Ocdbt(tolerant=False).open_fpath(str(anchor))
    snapshot = view.snapshot()
    assert snapshot.complete
    row, = snapshot.values
    assert row.region()["kind"] == "missing"
    with pytest.raises(pparse.EndOfDataException):
        row.open()


def test_wrong_kind_and_cycle(tmp_path: Path) -> None:
    raw = interior(b"a/root", 0, len(INTERIOR))
    cycle = interior(b"a/root", 0, len(raw))
    payload = dict(STORE)
    payload[b"manifest.ocdbt"] = manifest(b"a/root", 0, len(cycle))
    payload[b"a/root"] = cycle
    anchor = _write(tmp_path, payload)
    snapshot = Ocdbt(tolerant=False).open_fpath(str(anchor)).snapshot()
    assert any("cycle" in reason for reason in snapshot.diagnostics)
    wrong = envelope("0cdb1234", cycle[14:-4])
    (tmp_path / "a/root").write_bytes(wrong)
    snapshot = Ocdbt(tolerant=False).open_fpath(str(anchor)).snapshot()
    assert any("unexpected kind" in reason for reason in snapshot.diagnostics)


@pytest.mark.parametrize("fidelity", ["index", "values", "resume"])
def test_envelope_probe_xml_and_audit(fidelity: str) -> None:
    match = probe(ProbeInput("raw", "raw", len(ANCHOR), ANCHOR))
    assert match.rank == Rank.STRUCTURE and "v0" in match.label
    raw = bytes_extraction(b"HEAD" + ANCHOR + b"TAIL", "whole").data()
    parser = configure_pparser().from_reader(pparse.Range(raw.open(4), len(ANCHOR)))
    root = parser.new_result_root()
    root.load()
    first, _, second = roundtrip(parser.source(), fidelity=fidelity)
    assert first == second
    report = audit(parser.source())
    assert report.ok, str(report)
    damaged = ANCHOR[:-1] + bytes([ANCHOR[-1] ^ 255])
    root = configure_pparser()(bytes_extraction(damaged, "manifest.ocdbt")).new_result_root()
    root.load()
    assert root.value["checksum"] == "mismatch"
    assert root.value["opaque"]["length"] == len(ANCHOR) - 18


def test_append_xml_resume(tmp_path: Path) -> None:
    path = tmp_path / "manifest.ocdbt"
    path.write_bytes(ANCHOR[:-4])
    source = pparse.FileData(str(path))
    parser = configure_pparser().from_reader(pparse.Range(source.open(), source.length))
    root = parser.new_result_root()
    with pytest.raises(pparse.EndOfDataException):
        root.load()
    assert root._value["size"] == len(ANCHOR)
    state = pparse.save_xml_string(parser.source(), fidelity="resume")
    path.write_bytes(ANCHOR)
    restored = pparse.load_xml(state.encode(), allow_append=True)
    reopened = restored.results()["tensorstore_ocdbt"]
    reopened.load()
    assert reopened.value["checksum"] == "verified"


def test_zstd_and_disabled_codec(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    zstd = pytest.importorskip("compression.zstd")
    payload = envelope("0cdb3a2a", zstd.compress(ANCHOR[14:-4]), mode=1)
    anchor = _write(tmp_path, {**STORE, b"manifest.ocdbt": payload})
    view = Ocdbt(tolerant=False).open_fpath(str(anchor))
    assert view.snapshot().lookup(b"test/.zarray").open().peek(len(VALUE)) == VALUE
    assert view.coverage()["decoded"]

    from thirdparty.pparse.lib import codecs

    def unavailable(name: str):
        raise codecs.UnknownCodecError(name)

    monkeypatch.setattr(codecs, "codec", unavailable)
    parser = configure_pparser()(bytes_extraction(payload, "manifest.ocdbt"))
    root = parser.new_result_root()
    root.load()
    assert root.value["checksum"] == "verified"
    assert root.value["size"] == len(payload)
    assert "unavailable" in root.value["opaque"]["evidence"]


def test_numbered_fallback_and_exact_selection(tmp_path: Path) -> None:
    config = b"\xab" * 16 + b"\x01\x08\x80\x01\x02\x00"
    files = dict(STORE)
    files[b"manifest.ocdbt"] = envelope("0cdb3a2a", config)
    files[b"manifest.0000000000000001"] = ANCHOR
    files[b"manifest.0000000000000002"] = ANCHOR  # internally generation 1
    anchor = _write(tmp_path, files)
    view = Ocdbt(tolerant=False).open_fpath(str(anchor))
    assert view.snapshot().generation == 1
    assert "generation or settings disagree" in view.diagnostics[0]
    with pytest.raises(LookupError):
        view.snapshot(2)


@pytest.mark.parametrize("fidelity", ["index", "values", "resume"])
def test_scoped_companions_after_xml_round_trip(tmp_path: Path, fidelity: str) -> None:
    anchor = _write(tmp_path, STORE)
    view = Ocdbt(tolerant=False).open_fpath(str(anchor))
    assert view.snapshot().lookup(b"test/.zarray").open().peek(len(VALUE)) == VALUE
    xml = pparse.save_xml_string(view._extraction, fidelity=fidelity)
    restored = Ocdbt(pparse.load_xml(xml.encode()), tolerant=False)
    assert restored.snapshot().lookup(b"test/.zarray").open().peek(len(VALUE)) == VALUE
