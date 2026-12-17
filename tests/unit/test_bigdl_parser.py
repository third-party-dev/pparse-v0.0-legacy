"""BigDL protobuf, companion weights, graphs and progressive ranges."""

from __future__ import annotations

import argparse
import hashlib
import io
import json
import struct

import pytest

import thirdparty.pparse.lib as pparse
from pparse_fixtures import bytes_extraction, file_extraction, parse_with
from thirdparty.pparse.cli.pparse_bigdl import register_pparse_bigdl
from thirdparty.pparse.lazy.bigdl import probe
from thirdparty.pparse.lazy.bigdl.weights import probe as weight_probe
from thirdparty.pparse.lib.audit import audit
from thirdparty.pparse.lib.identify import ProbeInput, Rank
from thirdparty.pparse.scan import ScanConfig, Scanner
from thirdparty.pparse.view.bigdl import BigDL, BigDLWeights

MODEL = "thirdparty.pparse.lazy.bigdl"
WEIGHTS = MODEL + ".weights"


def _v(value):
    value &= (1 << 64) - 1
    data = bytearray()
    while value > 127:
        data.append((value & 127) | 128)
        value >>= 7
    return bytes(data) + bytes([value])


def _integer(no, value):
    return _v(no << 3) + _v(value)


def _field(no, data):
    if isinstance(data, str):
        data = data.encode()
    return _v(no << 3 | 2) + _v(len(data)) + data


def _module(name, type_, body=b"", predecessor=None):
    return (
        _field(1, name)
        + body
        + (_field(5, predecessor) if predecessor else b"")
        + _field(7, "com.intel.analytics.bigdl.nn." + type_)
        + _field(9, "0.5.0")
    )


def _tensor(storage, dtype=2, shape=(2,), stride=(1,), offset=2, count=2):
    return (
        _integer(1, dtype)
        + _field(2, b"".join(map(_v, shape)))
        + _field(3, b"".join(map(_v, stride)))
        + _integer(4, offset)
        + _integer(6, count)
        + _field(8, storage)
        + _integer(9, 50)
    )


def _attr(key, value):
    return _field(8, _field(1, key) + _field(2, value))


def _fixture(external=False):
    storage = _integer(1, 2) + _integer(9, 23)
    if not external:
        storage += _field(2, struct.pack("<2f", 1.0, 3.0)) + b"\x15" + struct.pack("<f", 4.0)
    inp = _module("in", "Input")
    out = _module("result", "Linear", _field(16, _tensor(storage)), predecessor="in")
    return _module(
        "model",
        "StaticGraph",
        _field(2, out)
        + _field(2, inp)
        + _attr("inputNames", _field(15, _field(7, "in")))
        + _attr("outputNames", _field(15, _field(7, "result"))),
    )


def _weight_fixture(records=()):
    data = struct.pack(">ii", 3721, len(records))
    for storage_id, dtype, count, raw in records:
        data += struct.pack(">iii", storage_id, dtype, count) + raw
    return data + struct.pack(">i", 16) + hashlib.md5(data, usedforsecurity=False).digest()


def _probe(func, name, raw, limit=65536):
    return func(ProbeInput(name=name, path=name, size=len(raw), head=raw[:limit], tail=raw[-32:]))


def test_bigdl_probes_and_competing_model_extensions():
    assert _probe(probe, "custom.model", _fixture()).rank == Rank.STRUCTURE
    assert _probe(probe, "module", _fixture()).reason.endswith("0.5.0")
    assert _probe(probe, "tokenizer.model", _field(1, _field(1, "word") + b"\x15\0\0\0\0")) is None
    assert _probe(probe, "x.model", b"binf" + bytes(16)) is None
    assert _probe(probe, "unknown.bigdl", b"").rank == Rank.EXTENSION
    assert _probe(weight_probe, "weight", _weight_fixture()).rank == Rank.STRUCTURE
    assert _probe(weight_probe, "weight", struct.pack(">ii", 3721, -1)) is None


def test_bigdl_inline_tensor_boundaries_graph_and_xml():
    raw = _fixture()
    outer = bytes_extraction(b"PREFIX" + raw + b"NEXT RECORD", "outer")
    extraction = pparse.BytesExtraction.child_of(outer, "inner", pparse.Range(outer.data().open(6), len(raw)))
    root = parse_with(MODEL, extraction, "bigdl")
    tensor = root.value["subModules"][0].value["parameters"][0].value
    payloads = tensor["storage"].value["float_data"]
    assert all(not part.is_loaded() for part in payloads)
    view = BigDL(extraction=extraction)
    assert view.metadata()["version"] == "0.5.0"
    (result,) = view.tensors()
    assert result.get_type() == "F32"
    assert result.get_shape() == [2]
    assert result.get_data_bytes() == struct.pack("<ff", 3.0, 4.0)
    graph = view.graph()
    (scope,) = graph["scopes"]
    assert scope["inputs"] == [{"name": "in", "index": 2}]
    assert scope["outputs"] == [{"name": "result", "index": 1}]
    assert [(edge["source"], edge["target"]) for edge in scope["edges"]] == [(2, 1)]
    assert graph["diagnostics"] == []
    assert view.coverage() == {"known": len(raw), "opaque": 0, "total": len(raw)}
    assert audit(outer).ok
    inline = BigDL(tolerant=False).from_bytesio(io.BytesIO(raw))
    for fidelity in ("index", "values", "resume"):
        xml = pparse.save_xml_string(inline._extraction, fidelity=fidelity)
        restored = BigDL(extraction=pparse.load_xml(xml.encode()))
        restored.root_node().load()
        (item,) = restored.tensors()
        assert item.get_data_bytes() == struct.pack("<ff", 3.0, 4.0)


def test_bigdl_missing_companion_and_strided_storage(tmp_path):
    path = tmp_path / "network.model"
    path.write_bytes(_fixture(external=True))
    weights = tmp_path / "separate.bin"
    view = BigDL(weights=str(weights), tolerant=False).open_fpath(str(path))
    (tensor,) = view.tensors()
    assert tensor.metadata["missing"]["kind"] == "missing"
    assert tensor.metadata["storage_id"] == 23

    payload = struct.pack(">fff", 1, 3, 4)
    weights.write_bytes(_weight_fixture([(23, 0, 3, payload)]))
    view.open_fpath(str(path))
    (tensor,) = view.tensors()
    assert tensor.metadata["storage_regions"] == [{"offset": 20, "length": 12}]
    assert tensor.get_data_bytes() == payload[4:]
    assert view.companion.verify_checksum()
    assert audit(view.companion._extraction).ok
    weights.write_bytes(_weight_fixture([(23, 0, 1, payload[:4])]))
    view.open_fpath(str(path))
    (tensor,) = view.tensors()
    with pytest.raises(ValueError, match="exceeds"):
        tensor.as_numpy()

    storage = _integer(1, 2) + _field(2, struct.pack("<4f", 1, 2, 3, 4))
    raw = _module("t", "Linear", _field(16, _tensor(storage, stride=(2,), offset=1)))
    (strided,) = BigDL(tolerant=False).from_bytesio(io.BytesIO(raw)).tensors()
    assert strided.get_data_bytes() == struct.pack("<2f", 1, 3)


def test_bigdl_ints_custom_any_and_unknown_fields():
    storage = _field(6, _v(-5) + _v(17))
    body = (
        _field(16, _tensor(storage, dtype=0, offset=1))
        + _attr("custom", _field(17, _field(1, "type.example/Test") + _field(2, b"custom")))
        + _field(100, b"opaque")
    )
    raw = _module("tensor", "Linear", body)
    model = BigDL(tolerant=False).from_bytesio(io.BytesIO(raw))
    (tensor,) = model.tensors()
    assert tensor.as_numpy().tolist() == [-5, 17]
    assert model.graph()["nodes"][0]["attributes"]["custom"]["customValue"]["type_url"] == "type.example/Test"
    assert model.coverage()["opaque"] >= 6
    assert model.regions()[0]["kind"] == "opaque"


@pytest.mark.parametrize(
    "kind,module,key,raw",
    [
        ("bigdl model", MODEL, "bigdl", _fixture()),
        ("bigdl weights", WEIGHTS, "bigdl_weights", _weight_fixture([(23, 0, 2, struct.pack(">ff", 1, 2))])),
        (
            "bigdl variable weights",
            WEIGHTS,
            "bigdl_weights",
            _weight_fixture(
                [
                    (5, 4, 2, struct.pack(">i", 3) + b"abc" + struct.pack(">i", 1) + b"d"),
                ]
            ),
        ),
    ],
)
def test_bigdl_resume_xml_after_append(kind, module, key, raw, tmp_path):
    path = tmp_path / "bytes"
    # A raw protobuf at an exact field boundary has no EOF marker, so choose
    # cuts within a tag or declared field.
    cuts = [2, len(raw) - 2] if module == MODEL else [3, 15, 23, len(raw) - 20, len(raw) - 1]
    for cut in cuts:
        path.write_bytes(raw[:cut])
        extraction = file_extraction(path)
        root = pparse.default_registry().parser(module)()(extraction, key).new_result_root()
        with pytest.raises(pparse.EndOfDataException):
            root.load()
        xml = pparse.save_xml_string(extraction, fidelity="resume")
        path.write_bytes(raw)
        resumed = pparse.load_xml(xml.encode(), allow_append=True)
        resumed.results()[key].load()
        assert resumed.results()[key].is_complete(), kind
        if module == WEIGHTS:
            (storage,) = resumed.results()[key].value["storages"].values()
            assert storage["data"].value == raw[20:-20]
        assert audit(resumed).ok


@pytest.mark.parametrize(
    "dtype,code,raw",
    [
        (1, "F64", struct.pack(">d", 1.5)),
        (2, "U16", struct.pack(">H", 0x4061)),
        (3, "BOOL", b"\1"),
        (4, "STRING", struct.pack(">i", 2) + b"ab"),
        (5, "I32", struct.pack(">i", -40)),
        (6, "I16", struct.pack(">h", -17)),
        (7, "I64", struct.pack(">q", -(2**40))),
        (8, "BYTES", struct.pack(">i", 3) + b"xyz"),
        (9, "I8", b"\xff"),
    ],
)
def test_bigdl_companion_storage_encodings(dtype, code, raw):
    view = BigDLWeights(tolerant=False).from_bytesio(io.BytesIO(_weight_fixture([(1, dtype, 1, raw)])))
    record = view.root_node().value["storages"][1]
    assert record["type"] == code
    assert not record["data"].is_loaded()
    assert record["data"].value == raw
    assert view.verify_checksum()


def test_bigdl_graph_attribute_storage_stays_a_range_when_loaded():
    storage = _integer(1, 2) + _field(2, struct.pack("<ff", 1, 2))
    raw = _module("x", "Linear", _attr("tensor", _field(10, _tensor(storage, offset=1))))
    view = BigDL(tolerant=False).from_bytesio(io.BytesIO(raw))
    graph = view.graph()
    (tensor,) = view.tensors()
    assert tensor.storage_bytes() == struct.pack("<ff", 1, 2)
    assert view.graph() == graph


def test_bigdl_hostile_inputs_and_checksum():
    malformed = _field(2, b"\x3a\x7fhello")
    with pytest.raises(pparse.UnsupportedFormatException, match="enclosing|beyond"):
        BigDL(tolerant=False).from_bytesio(io.BytesIO(malformed))
    with pytest.raises(pparse.UnsupportedFormatException, match="count"):
        BigDLWeights(tolerant=False).from_bytesio(io.BytesIO(struct.pack(">ii", 3721, -1)))
    with pytest.raises(pparse.UnsupportedFormatException, match="Negative"):
        BigDLWeights(tolerant=False).from_bytesio(io.BytesIO(_weight_fixture([(5, 4, 1, struct.pack(">i", -1))])))
    with pytest.raises(pparse.UnsupportedFormatException, match="storage ID"):
        BigDLWeights(tolerant=False).from_bytesio(io.BytesIO(_weight_fixture([(1, 0, 0, b""), (1, 0, 0, b"")])))
    mutable = bytearray(_weight_fixture([(23, 0, 1, b"abcd")]))
    mutable[20] ^= 1
    assert not BigDLWeights(tolerant=False).from_bytesio(io.BytesIO(mutable)).verify_checksum()


def test_bigdl_scanner_and_cli(tmp_path, capsys):
    model = tmp_path / "graph.model"
    model.write_bytes(_fixture(external=True))
    weights = tmp_path / "weight"
    weights.write_bytes(_weight_fixture([(23, 0, 3, struct.pack(">fff", 7, 8, 9))]))
    scanner = Scanner(ScanConfig(parsers=["bigdl", "bigdl.weights"]))
    results = scanner.scan(str(tmp_path)).extractions
    assert any("bigdl" in value.results() for value in results.values())
    assert any("bigdl_weights" in value.results() for value in results.values())
    cli = argparse.ArgumentParser()
    register_pparse_bigdl(cli.add_subparsers())
    for command, path, extra in (("graph", model, []), ("tensors", model, ["--weights", str(weights)])):
        args = cli.parse_args(["bigdl", command, *extra, str(path)])
        args.func(args)
        assert json.loads(capsys.readouterr().out)
    args = cli.parse_args(["bigdl", "verify-weights", str(weights)])
    args.func(args)
    assert "matches" in capsys.readouterr().out
