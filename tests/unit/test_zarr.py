"""Zarr directory/archive/OCDBT metadata, lazy chunks and shard bounds."""

from __future__ import annotations

import io
import json
import struct
import zipfile
from pathlib import Path

import pytest
from fixtures_zarr import ZARR_V2
from pparse_fixtures import bytes_extraction, roundtrip

import thirdparty.pparse.lib as pparse
from thirdparty.pparse.lazy.zarr import configure_pparser, probe
from thirdparty.pparse.lib.audit import audit
from thirdparty.pparse.lib.crc32c import crc32c
from thirdparty.pparse.lib.identify import ProbeInput, Rank
from thirdparty.pparse.scan import ScanConfig, Scanner
from thirdparty.pparse.view.tensorstore_ocdbt import Snapshot, Value
from thirdparty.pparse.view.zarr import Zarr

EXPECTED = [[1, 2, 3, -7, -7], [4, 5, 6, -7, -7], [-7, -7, -7, 9, 10]]


def _v2_files() -> dict:
    return {".zarray": ZARR_V2, "0/0": struct.pack(">6h", 1, 4, 2, 5, 3, 6),
            "1/1": struct.pack(">6h", 9, -7, 10, -7, -7, -7)}


def _write(root: Path, files: dict) -> None:
    for key, value in files.items():
        path = root / key
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(value)


def test_probe_negative_controls() -> None:
    for name, raw in (
        ("meta", ZARR_V2.replace(b'"zarr_format":2', b'"zarr_format":1')),
        ("data.zarr", ZARR_V2), ("attributes.json", ZARR_V2),
        ("zarr.json", b'{"attributes":{"zarr_format":3,"node_type":"group"}}'),
        (".zarray", b'{"note":"zarr_format: 2"}'),
    ):
        assert probe(ProbeInput(name, name, len(raw), raw)) is None
    assert probe(ProbeInput(".zarray", ".zarray", len(ZARR_V2), ZARR_V2)).rank == Rank.STRUCTURE
    assert probe(ProbeInput(".zarray", ".zarray", None, ZARR_V2[:10])).rank == Rank.EXTENSION


def test_directory_edge_fill_order_and_stale_consolidation(tmp_path: Path) -> None:
    files = {"weights/" + name: raw for name, raw in _v2_files().items()}
    files[".zgroup"] = b'{"zarr_format":2}'
    files[".zmetadata"] = b'{"zarr_consolidated_format":1,"metadata":{"weights/.zarray":{"shape":[7,8]}}}'
    _write(tmp_path, files)
    view = Zarr(tolerant=False).open_fpath(str(tmp_path))
    array = view.array("weights")
    assert array.read().tolist() == EXPECTED
    assert array.chunk((1, 1)).clipped_shape == (1, 2)
    assert array.chunk((0, 1)).status == "fill"
    assert sum(region["length"] for region in view.coverage().values()) == sum(map(len, files.values()))
    assert view.conflicts == ["direct metadata overrides stale 'weights/.zarray' in '.zmetadata'"]
    doc = json.loads(ZARR_V2)
    doc["fill_value"] = None
    (tmp_path / "weights/.zarray").write_text(json.dumps(doc))
    view = Zarr(tolerant=False).open_fpath(str(tmp_path))
    assert view.array("weights").chunk((0, 1)).status == "undefined"


@pytest.mark.parametrize("archive", [False, True])
def test_scoped_inventory_and_binding(tmp_path: Path, archive: bool) -> None:
    files = _v2_files()
    if archive:
        with zipfile.ZipFile(tmp_path / "store.zip", "w") as out:
            for name, raw in files.items():
                out.writestr(f"inner/{name}", raw)
    else:
        _write(tmp_path, files)
    result = Scanner(ScanConfig()).scan(str(tmp_path))
    root = next(ex for ex in result.extractions.values() if "zarr" in ex.results())
    obj = Zarr(root)
    assert list(obj.values) == [".zarray", "0/0", "1/1"]
    assert obj.array().read().tolist() == EXPECTED


def test_snapshot_distinguishes_missing_and_unavailable() -> None:
    files = _v2_files()
    values = [
        Value(key.encode(), key.encode(), 0, len(raw), bytes_extraction(raw, key))
        for key, raw in sorted(files.items()) if key != "0/0"
    ]
    values.append(Value(b"0/0", b"d/missing", 0, len(files["0/0"]), None))
    view = Zarr().from_snapshot(Snapshot(4, values, True, []))
    assert view.array().chunk((0, 0)).status == "unavailable"
    assert view.array().chunk((0, 1)).status == "fill"
    incomplete = Zarr().from_snapshot(Snapshot(4, values, False, []))
    assert incomplete.array().chunk((0, 1)).status == "incomplete"


def _shard(placement: str, *, bad: str | None = None) -> tuple[dict, bytes]:
    converters = [{"name": "bytes", "configuration": {"endian": "little"}}]
    cfg = {"chunk_shape": [2, 3], "codecs": converters, "index_location": placement,
           "index_codecs": [*converters, {"name": "crc32c"}]}
    doc = dict(zarr_format=3, node_type="array", shape=[3, 5], data_type="int16", fill_value=-7,
               chunk_grid={"name": "regular", "configuration": {"chunk_shape": [4, 6]}},
               chunk_key_encoding="default", codecs=[{"name": "sharding_indexed", "configuration": cfg}])
    start = 68 if placement == "start" else 0
    missing = (1 << 64) - 1
    first = (start, 12)
    if bad == "half":
        first = (missing, 12)
    elif bad == "bounds":
        first = (1 << 48, 12)
    elif bad == "index":
        first = (0 if placement == "start" else 24, 12)
    pairs = struct.pack("<8Q", *first, missing, missing, missing, missing, start + 12, 12)
    check = crc32c(pairs) ^ int(bad == "crc")
    index = pairs + struct.pack("<I", check)
    data = struct.pack("<12h", 1, 2, 3, 4, 5, 6, 9, 10, -7, -7, -7, -7)
    return doc, index + data if placement == "start" else data + index


@pytest.mark.parametrize("placement", ["start", "end"])
def test_shard_index_and_shorthand(tmp_path: Path, placement: str) -> None:
    meta, data = _shard(placement)
    _write(tmp_path, {"zarr.json": json.dumps(meta).encode(), "c/0/0": data})
    view = Zarr(tolerant=False).open_fpath(str(tmp_path))
    array = view.array()
    index, pairs = array.shard_index("c/0/0")
    assert index == ((0, 68) if placement == "start" else (24, 68))
    assert pairs[1:3] == [None, None]
    assert array.read().tolist() == EXPECTED
    meta["extra"] = {"name": "unimplemented", "must_understand": True}
    (tmp_path / "zarr.json").write_text(json.dumps(meta))
    view = Zarr(tolerant=False).open_fpath(str(tmp_path))
    assert view.array().chunk((0, 0)).status == "unsupported"


@pytest.mark.parametrize("bad", ["half", "bounds", "index", "crc"])
def test_shard_damage_is_reported(tmp_path: Path, bad: str) -> None:
    meta, data = _shard("start", bad=bad)
    _write(tmp_path, {"zarr.json": json.dumps(meta).encode(), "c/0/0": data})
    assert Zarr().open_fpath(str(tmp_path)).array().chunk((0, 0)).status == "invalid"


@pytest.mark.parametrize("fidelity", ["index", "values", "resume"])
def test_xml_and_audit(fidelity: str) -> None:
    view = Zarr(tolerant=False).from_bytesio(io.BytesIO(ZARR_V2))
    first, _, second = roundtrip(view._extraction, fidelity=fidelity)
    assert first == second
    report = audit(view._extraction)
    assert report.ok, str(report)


def test_metadata_xml_resume(tmp_path: Path) -> None:
    path = tmp_path / ".zarray"
    path.write_bytes(ZARR_V2[:-10])
    obj = Zarr().open_fpath(str(path))
    assert not obj.complete
    data = pparse.FileData(str(path))
    parser = configure_pparser().from_reader(pparse.Range(data.open(), data.length))
    root = parser.new_result_root()
    with pytest.raises(pparse.EndOfDataException):
        root.load()
    xml = pparse.save_xml_string(parser.source(), fidelity="resume")
    path.write_bytes(ZARR_V2)
    restored = pparse.load_xml(xml.encode(), allow_append=True)
    root = restored.results()["zarr"]
    root.load()
    assert root.value["document"]["fill_value"] == -7


@pytest.mark.parametrize("fidelity", ["index", "values", "resume"])
def test_directory_namespace_after_xml_round_trip(tmp_path: Path, fidelity: str) -> None:
    _write(tmp_path, _v2_files())
    view = Zarr(tolerant=False).open_fpath(str(tmp_path))
    xml = pparse.save_xml_string(view._extraction, fidelity=fidelity)
    reopened = Zarr(pparse.load_xml(xml.encode()))
    assert reopened.array().read().tolist() == EXPECTED
