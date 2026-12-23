"""Plan 2: XML serialization framework (lib/xmlio.py)."""

from __future__ import annotations

import collections
import gzip
import io
import json
import logging
import math
import os
import pickle
import shutil
import struct
from pathlib import Path
from typing import Any, Dict

import pytest

import thirdparty.pparse.lib as pparse
from thirdparty.pparse.lib import constants
from thirdparty.pparse.utils import ListType, TypedBytes, TypedTuple

from pparse_fixtures import (
    FLATBUFFERS_SCHEMA,
    bytes_extraction,
    deep,
    file_extraction,
    flatbuffers_bytes,
    parse_with,
    roundtrip,
    safetensors_bytes,
    unwrap,
)


def value_roundtrip(value: Any, data: bytes = b"0123456789", **options: Any) -> Any:
    """Round-trip ``value`` as the value of a synthetic result node."""
    extraction = bytes_extraction(data, "v.bin")
    extraction.add_result("v", pparse.Node.synthetic(extraction.open(), value))
    first, imported, second = roundtrip(extraction, **options)
    assert first == second
    return imported.results()["v"].value


# ----- value codec (§4) -----


def test_scalars_round_trip_exactly() -> None:
    values = [None, True, False, 0, -1, 2**100, -(2**70), 1.5, 0.1, 1e308, 5e-324, "", "plain", "héllo ✓"]
    assert value_roundtrip(values) == values


def test_float_specials() -> None:
    nan, inf, ninf, nzero = value_roundtrip([math.nan, math.inf, -math.inf, -0.0])
    assert math.isnan(nan) and inf == math.inf and ninf == -math.inf
    assert nzero == 0.0 and math.copysign(1.0, nzero) == -1.0


def test_strings_xml_cannot_carry() -> None:
    tricky = ["a\tb\nc", "carriage\rreturn", "\x00\x01\x1f", "lone \ud800 surrogate", "]]> & < > \"'", " lead/trail "]
    assert value_roundtrip(tricky) == tricky


def test_bytes_and_annotated_types() -> None:
    tb = TypedBytes(b"\x00\xff\x10", ListType.UBYTE)
    tt = TypedTuple((1.5, 2.5), ListType.FLOAT)
    out = value_roundtrip([b"", b"\x00\xff", tb, tt])
    assert out[:2] == [b"", b"\x00\xff"]
    assert type(out[2]) is TypedBytes and out[2] == tb and out[2]._pparse_type == ListType.UBYTE
    assert type(out[3]) is TypedTuple and out[3] == tt and out[3]._pparse_type == ListType.FLOAT


def test_containers_and_keys() -> None:
    value = {
        "str": 1,
        2: "int key",
        (1, 2): "tuple key",
        b"k": "bytes key",
        None: "none key",
        "bad\x00key": "unsafe str key",
        "nested": [(1, (2, 3)), frozenset({1, 2}), {3, 4}, collections.OrderedDict(b=1, a=2), []],
    }
    out = value_roundtrip(value)
    assert out == value
    assert type(out["nested"][3]) is collections.OrderedDict and list(out["nested"][3]) == ["b", "a"]
    assert type(out["nested"][1]) is frozenset and type(out["nested"][2]) is set


def test_buffer_value_keeps_position() -> None:
    buf = io.BytesIO(b"abcdef")
    buf.seek(2)
    out = value_roundtrip({"buf": buf})["buf"]
    assert isinstance(out, io.BytesIO) and out.getvalue() == b"abcdef" and out.tell() == 2


def test_shared_and_cyclic_containers() -> None:
    shared = [1, 2]
    cyclic: list = ["head"]
    cyclic.append(cyclic)
    out = value_roundtrip({"x": shared, "y": shared, "z": (shared,), "cyc": cyclic})
    assert out["x"] is out["y"] is out["z"][0]
    assert out["cyc"][1] is out["cyc"]


def test_shared_pickle_memo_survives_round_trip() -> None:
    shared = [1, 2]
    extraction = bytes_extraction(pickle.dumps({"x": shared, "y": shared}, protocol=2), "s.pkl")
    parse_with("thirdparty.pparse.lazy.pickle", extraction, "pkl")
    _first, imported, _second = roundtrip(extraction)
    value = imported.results()["pkl"].value[0].value[-1]
    assert value["x"] is value["y"]


def test_nodes_shared_by_reference() -> None:
    extraction = bytes_extraction(b"0123456789", "v.bin")
    child = pparse.Node.synthetic(extraction.open(), "child")
    root = pparse.Node.synthetic(extraction.open(), {"a": child, "b": [child]})
    extraction.add_result("v", root)
    first, imported, _ = roundtrip(extraction)
    out = imported.results()["v"].value
    assert out["a"] is out["b"][0]
    assert first.count('type="ref"') == 1


def test_non_plain_value_is_an_export_error() -> None:
    extraction = bytes_extraction(b"x")
    extraction.add_result("v", pparse.Node.synthetic(extraction.open(), {"ok": 1, "bad": [object()]}))
    with pytest.raises(pparse.XmlExportError, match=r"\['bad'\]\[0\].*not a plain value"):
        pparse.save_xml_string(extraction)


# ----- inline threshold (§12 invariant 8) -----


def test_bytes_inline_threshold_and_ranges(tmp_path: Path) -> None:
    data = bytes(range(256)) * 4
    (tmp_path / "d.bin").write_bytes(data)
    extraction = file_extraction(tmp_path / "d.bin")
    reader = extraction.open()
    # Verbatim slices are looked for where parsers put them: node start/end, or after a 4-byte length prefix.
    node = pparse.Node.synthetic(reader, {"small": data[:100], "slice": data[4 : 4 + 300]}, length=len(data))
    extraction.add_result("v", node)

    xml = pparse.save_xml_string(extraction, inline_buffer_max=200)
    assert xml.count('type="range"') == 1 and xml.count('type="bytes"') == 1
    out = pparse.load_xml(xml.encode()).results()["v"].value
    assert out["small"] == data[:100] and out["slice"] == data[4:304]

    # exactly at the limit stays inline; one over (not verbatim) is an error
    extraction2 = bytes_extraction(b"\x00" * 10, "z.bin")
    extraction2.add_result("v", pparse.Node.synthetic(extraction2.open(), {"at": b"\x01" * 200}))
    assert 'type="bytes"' in pparse.save_xml_string(extraction2, inline_buffer_max=200)
    with pytest.raises(pparse.XmlExportError, match="not a verbatim slice"):
        pparse.save_xml_string(extraction2, inline_buffer_max=199)


def test_inline_threshold_is_runtime_adjustable(monkeypatch: pytest.MonkeyPatch) -> None:
    extraction = bytes_extraction(b"y" * 100, "small.bin")
    assert 'type="BytesIoData"' in pparse.save_xml_string(extraction)
    monkeypatch.setattr(constants, "INLINE_BUFFER_MAX", 50)
    with pytest.raises(pparse.XmlExportError, match="in-memory buffer"):
        pparse.save_xml_string(extraction)
    assert 'type="BytesIoData"' in pparse.save_xml_string(extraction, inline_buffer_max=100)


def test_derived_inline_or_recipe() -> None:
    import zipfile

    from pparse_fixtures import bytes_extraction, parse_with, zip_bytes

    payload = bytes(range(256)) * 40
    extraction = bytes_extraction(zip_bytes({"a.bin": payload}, zipfile.ZIP_DEFLATED, data_descriptors=False), "x.zip")
    root = parse_with("thirdparty.pparse.lazy.zip", extraction, "zip")
    size = extraction.children()[0].data().length
    inline = pparse.save_xml_string(extraction, inline_buffer_max=size)
    recipe = pparse.save_xml_string(extraction, inline_buffer_max=size - 1)
    assert '<inline encoding="base64">' in inline.split('type="Derived"')[1].split("</datasource>")[0]
    assert 'type="Derived"' in recipe and "<inline" not in recipe.split('type="Derived"')[1].split("\n")[0]

    for xml in (inline, recipe):
        imported = pparse.load_xml(xml.encode())
        entry = imported.children()[0]
        assert isinstance(entry.data(), pparse.DerivedData) and entry.open().peek(len(payload)) == payload
        assert deep(imported.results()["zip"]) == deep(root)


# ----- verification (§6, §12 invariant 6) -----


def _file_doc(tmp_path: Path, blob: bytes, **options: Any) -> str:
    path = tmp_path / "data.bin"
    path.write_bytes(blob)
    extraction = file_extraction(path)
    extraction.add_result("v", pparse.Node.synthetic(extraction.open(), 1))
    return pparse.save_xml_string(extraction, hash_chunk=1000, hash_samples=4, **options)


def test_verify_sampled_and_full(tmp_path: Path) -> None:
    blob = os.urandom(50_000)
    sampled = _file_doc(tmp_path, blob)
    full = _file_doc(tmp_path, blob, verify="full")
    path = tmp_path / "data.bin"

    window = pparse.Data.sample_offsets(len(blob), 1000, 4)[2][0]
    outside = window + 1500  # between sampled windows

    changed = bytearray(blob)
    changed[outside] ^= 1
    path.write_bytes(bytes(changed))
    pparse.load_xml(sampled.encode())  # sampled misses it ...
    with pytest.raises(pparse.XmlVerifyError, match="sha256"):
        pparse.load_xml(full.encode())  # ... full catches it

    changed[window] ^= 1
    path.write_bytes(bytes(changed))
    with pytest.raises(pparse.XmlVerifyError, match="sha256-sampled"):
        pparse.load_xml(sampled.encode())
    pparse.load_xml(sampled.encode(), verify="length")  # same length: length-only passes

    path.write_bytes(blob[:-1])
    with pytest.raises(pparse.XmlVerifyError, match="length"):
        pparse.load_xml(sampled.encode())


def test_verify_none_warns(tmp_path: Path, caplog: pytest.LogCaptureFixture) -> None:
    doc = _file_doc(tmp_path, b"abc")
    (tmp_path / "data.bin").write_bytes(b"different length")
    with caplog.at_level(logging.WARNING):
        pparse.load_xml(doc.encode(), verify="none")
    assert "verification disabled" in caplog.text


def test_allow_append_verifies_prefix(tmp_path: Path) -> None:
    blob = os.urandom(20_000)
    doc = _file_doc(tmp_path, blob)
    (tmp_path / "data.bin").write_bytes(blob + b"more data")
    with pytest.raises(pparse.XmlVerifyError):
        pparse.load_xml(doc.encode())
    pparse.load_xml(doc.encode(), allow_append=True)
    (tmp_path / "data.bin").write_bytes(bytes([blob[0] ^ 1]) + blob[1:] + b"more")
    with pytest.raises(pparse.XmlVerifyError):
        pparse.load_xml(doc.encode(), allow_append=True)


def test_digest_cached_between_exports(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    path = tmp_path / "d.bin"
    path.write_bytes(os.urandom(10_000))
    extraction = file_extraction(path)
    extraction.add_result("v", pparse.Node.synthetic(extraction.open(), 1))
    pparse.save_xml_string(extraction)
    reads = []
    original = pparse.FileData.peek
    monkeypatch.setattr(pparse.FileData, "peek", lambda self, c, n: reads.append(n) or original(self, c, n))
    pparse.save_xml_string(extraction)
    assert reads == []


# ----- portability (§5, §12 invariant 4) -----


def test_relative_paths_follow_a_moved_directory(tmp_path: Path, safetensors_index_dir: Path) -> None:
    model_dir = tmp_path.parent / f"{tmp_path.name}-model"
    shutil.copytree(str(safetensors_index_dir), str(model_dir))
    safetensors_index_dir = model_dir
    index = safetensors_index_dir / "model.safetensors.index.json"
    extraction = file_extraction(index)
    parse_with("thirdparty.pparse.lazy.safetensors.index", extraction, "safetensors_index")
    expected = deep(extraction.results()["safetensors_index"])
    pparse.save_xml(extraction, safetensors_index_dir / "state.xml")

    moved = tmp_path.parent / f"{tmp_path.name}-elsewhere"
    shutil.move(str(safetensors_index_dir), str(moved))
    # XML moved with the data: rel= paths (index rel to the XML, shards rel to the index) resolve.
    imported = pparse.load_xml(moved / "state.xml")
    assert deep(imported.results()["safetensors_index"]) == expected
    shards = [c for c in imported.children() if isinstance(c.provenance(), pparse.File)]
    assert [Path(c.provenance().path).parent for c in shards] == [moved, moved]


def test_path_map_and_search_dirs(tmp_path: Path) -> None:
    src = tmp_path / "a" / "doc.json"
    src.parent.mkdir()
    src.write_text('{"k": [1, 2]}')
    extraction = file_extraction(src)
    parse_with("thirdparty.pparse.lazy.json", extraction, "json")
    doc = pparse.save_xml_string(extraction)  # written to a string: no rel= base
    new = tmp_path / "b" / "doc.json"
    new.parent.mkdir()
    shutil.move(str(src), str(new))

    with pytest.raises(pparse.XmlImportError, match="not found; tried"):
        pparse.load_xml(doc.encode())
    for options in ({"path_map": {str(src.parent): str(new.parent)}}, {"search_dirs": [str(new.parent)]}):
        imported = pparse.load_xml(doc.encode(), **options)
        assert unwrap(imported.results()["json"]) == {"k": [1, 2]}
        assert imported.data().path() == str(new)


# ----- host-path parser options (§5, §13.2) -----


def _flatbuffers_with_schema_path(tmp_path: Path) -> Any:
    schema = tmp_path / "schemas" / "t.json"
    schema.parent.mkdir()
    schema.write_text(json.dumps(FLATBUFFERS_SCHEMA))
    extraction = bytes_extraction(flatbuffers_bytes(), "t.bin")
    parse_with("thirdparty.pparse.lazy.flatbuffers", extraction, "flatbuffers", json_schema_path=str(schema))
    return extraction, schema


def test_host_path_option_warns_and_loads(tmp_path: Path, caplog: pytest.LogCaptureFixture) -> None:
    extraction, schema = _flatbuffers_with_schema_path(tmp_path)
    with caplog.at_level(logging.WARNING):
        doc = pparse.save_xml_string(extraction)
    assert "host file path" in caplog.text

    caplog.clear()
    with caplog.at_level(logging.WARNING):
        imported = pparse.load_xml(doc.encode())
    assert "json_schema_path" in caplog.text and str(schema) in caplog.text
    assert unwrap(imported.results()["flatbuffers"])["root_table"] == {"x": 42, "s": "hi"}


def test_host_path_option_remapped_or_missing(tmp_path: Path, caplog: pytest.LogCaptureFixture) -> None:
    extraction, schema = _flatbuffers_with_schema_path(tmp_path)
    doc = pparse.save_xml_string(extraction)
    moved = tmp_path / "moved"
    shutil.move(str(schema.parent), str(moved))

    with caplog.at_level(logging.WARNING):
        imported = pparse.load_xml(doc.encode(), path_map={str(schema.parent): str(moved)})
    assert "remapped" in caplog.text
    parser = imported.parsers()["flatbuffers"]
    assert parser.options()["json_schema_path"] == str(moved / "t.json")

    with pytest.raises(pparse.XmlImportError, match="json_schema_path.*not found"):
        pparse.load_xml(doc.encode())


# ----- security (§8, §12 invariant 7) -----


def _json_doc() -> str:
    extraction = bytes_extraction(b'{"a": 1}', "a.json")
    parse_with("thirdparty.pparse.lazy.json", extraction, "json")
    return pparse.save_xml_string(extraction)


def test_dtd_and_entities_are_refused() -> None:
    doc = _json_doc()
    bomb = doc.replace(
        '<?xml version="1.0" encoding="utf-8"?>', '<?xml version="1.0"?><!DOCTYPE p [<!ENTITY a "aaaa">]>'
    )
    with pytest.raises(pparse.XmlSecurityError):
        pparse.load_xml(bomb.encode())


def test_unregistered_names_are_refused() -> None:
    doc = _json_doc()
    with pytest.raises(pparse.RegistryError):
        pparse.load_xml(doc.replace("thirdparty.pparse.lazy.json", "os.system").encode())
    with pytest.raises(pparse.RegistryError):
        pparse.load_xml(doc.replace("thirdparty.pparse.lazy.json.node.NodeContext", "builtins.object").encode())
    with pytest.raises(pparse.RegistryError):
        pparse.load_xml(doc.replace('type="BytesExtraction"', 'type="subprocess.Popen"').encode())


def test_broken_refs_and_versions_are_refused() -> None:
    doc = _json_doc()
    with pytest.raises(pparse.XmlImportError, match="broken reference"):
        pparse.load_xml(doc.replace('parser="p0"', 'parser="p9"').encode())
    with pytest.raises(pparse.XmlImportError, match="version"):
        pparse.load_xml(doc.replace('<pparse version="1"', '<pparse version="4"').encode())
    with pytest.raises(pparse.XmlImportError, match="format_version"):
        pparse.load_xml(doc.replace('format_version="1"', 'format_version="7"').encode())
    with pytest.raises(pparse.XmlImportError):
        pparse.load_xml(b"<notpparse/>")


# ----- laziness (§12 invariant 3) -----


def test_index_import_reads_no_data(tmp_path: Path, monkeypatch: pytest.MonkeyPatch, pt_path: Path) -> None:
    from pparse_fixtures import quiet
    from thirdparty.pparse.view.pytorch import PyTorch

    with quiet():
        pt = PyTorch().open_fpath(str(pt_path))
    doc = pparse.save_xml_string(pt._extraction, fidelity="index")

    reads = []
    for cls in (pparse.FileData, pparse.BytesIoData, pparse.DerivedData):
        original = cls.peek
        monkeypatch.setattr(cls, "peek", lambda self, c, n, _o=original: reads.append(n) or _o(self, c, n))
    imported = pparse.load_xml(doc.encode(), verify="none")
    assert reads == []
    assert deep(imported.results()["pt"]) == deep(pt.root_node())  # loads on access
    assert reads


# ----- data sources -----


class _FakeResponse:
    def __init__(self, status: int, headers: Dict[str, str], content: bytes = b"") -> None:
        self.status_code, self.headers, self.content = status, headers, content

    def raise_for_status(self) -> None:
        pass


class _FakeSession:
    def __init__(self, blob: bytes, etag: str = '"v1"') -> None:
        self.blob, self.etag = blob, etag

    def head(self, url: str) -> _FakeResponse:
        return _FakeResponse(200, {"Content-Length": str(len(self.blob)), "Accept-Ranges": "bytes", "ETag": self.etag})

    def get(self, url: str, headers: Dict[str, str]) -> _FakeResponse:
        start, end = headers["Range"].split("=")[1].split("-")
        return _FakeResponse(206, {}, self.blob[int(start) : int(end) + 1])


def test_http_datasource_round_trip() -> None:
    blob = json.dumps({"remote": [1, 2, 3]}).encode()
    data = pparse.HttpCachedData("https://example.invalid/m.json", chunk_size=16, session=_FakeSession(blob))
    extraction = pparse.BytesExtraction(name="m.json", reader=pparse.Range(data.open(), data.length))
    parse_with("thirdparty.pparse.lazy.json", extraction, "json")
    doc = pparse.save_xml_string(extraction)
    assert 'url="https://example.invalid/m.json"' in doc and 'etag="&quot;v1&quot;"' in doc

    with pytest.raises(pparse.XmlImportError, match="http_session"):
        pparse.load_xml(doc.encode())
    imported = pparse.load_xml(doc.encode(), http_session=_FakeSession(blob))
    assert unwrap(imported.results()["json"]) == {"remote": [1, 2, 3]}
    with pytest.raises(pparse.XmlVerifyError, match="ETag"):
        pparse.load_xml(doc.encode(), http_session=_FakeSession(blob, etag='"v2"'))


def test_streams_gzip_and_shim(tmp_path: Path) -> None:
    extraction = bytes_extraction(b'{"g": true}', "g.json")
    parse_with("thirdparty.pparse.lazy.json", extraction, "json")
    text = pparse.save_xml_string(extraction)

    gz = tmp_path / "s.xml.gz"
    pparse.save_xml(extraction, gz)
    assert gzip.open(gz, "rt").read() == text
    binary = io.BytesIO()
    pparse.save_xml(extraction, binary)
    assert binary.getvalue().decode() == text

    for src in (gz, str(gz), io.BytesIO(binary.getvalue()), io.StringIO(text), text.encode()):
        assert unwrap(pparse.load_xml(src).results()["json"]) == {"g": True}
    assert unwrap(pparse.PparseXml.from_xml(text).extraction.results()["json"]) == {"g": True}


# ----- R2 replay (§7) -----


def test_synthetic_node_replays_from_ancestor() -> None:
    extraction = bytes_extraction(pickle.dumps([collections.OrderedDict(a=1), {"b": 2}], protocol=2), "r.pkl")
    parse_with("thirdparty.pparse.lazy.pickle", extraction, "pkl")
    imported = pparse.load_xml(pparse.save_xml_string(extraction).encode())
    stream = imported.results()["pkl"].value[0]
    reduce_node = stream.value[-1][0]
    assert reduce_node.is_synthetic()

    reduce_node.unload()
    assert reduce_node._value is pparse.UNLOADED_VALUE
    assert dict(reduce_node.value["entries"]) == {"a": 1}  # replayed the stream, matched by offset


def test_unloaded_node_restarts_in_process() -> None:
    extraction = bytes_extraction(b'{"a": [1, 2], "b": "c"}', "u.json")
    root = parse_with("thirdparty.pparse.lazy.json", extraction, "json")
    obj = root.value
    obj.unload()
    assert unwrap(obj) == {"a": [1, 2], "b": "c"}


# ----- schema (§10) -----


def test_documents_validate_against_xsd(tmp_path: Path, pt_path: Path) -> None:
    etree = pytest.importorskip("lxml.etree")
    from importlib import resources

    from test_audit import FIXTURES

    xsd = resources.files("thirdparty.pparse.data") / "pparse-1.xsd"
    schema = etree.XMLSchema(etree.parse(str(xsd)))
    for name, build in FIXTURES.items():
        for fidelity in ("index", "values", "resume"):
            work = tmp_path / f"{name}-{fidelity}"
            work.mkdir()
            doc = pparse.save_xml_string(build(work), fidelity=fidelity)
            assert schema.validate(etree.fromstring(doc.encode())), (name, fidelity, schema.error_log.last_error)


def test_safetensors_bulk_tensor_data_left_for_reparse(tmp_path: Path) -> None:
    path = tmp_path / "big.safetensors"
    path.write_bytes(safetensors_bytes({"t": (128, 256)}))  # 128 KiB of float32
    extraction = file_extraction(path)
    root = parse_with("thirdparty.pparse.lazy.safetensors", extraction, "safetensors")
    root._value["tensors"]["t"].load()
    doc = pparse.save_xml_string(extraction)
    assert len(doc) < 40_000
    imported = pparse.load_xml(doc.encode())
    tensor = imported.results()["safetensors"].value["tensors"]["t"]
    assert tensor._value is pparse.UNLOADED_VALUE
    assert tensor.value == struct.pack("<32768f", *range(32768))
