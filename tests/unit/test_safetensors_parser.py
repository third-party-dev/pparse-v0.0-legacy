"""Safetensors layout, progressive reads, shard resolution and entry points."""

from __future__ import annotations

import argparse
import hashlib
import io
import json
import struct
import zipfile

import pytest

import thirdparty.pparse.lib as pparse
from pparse_fixtures import bytes_extraction, file_extraction, parse_with, safetensors_bytes, zip_bytes
from thirdparty.pparse.cli.pparse_safetensors import register_pparse_safetensors
from thirdparty.pparse.lazy.safetensors import probe
from thirdparty.pparse.lazy.safetensors.index import probe as probe_index
from thirdparty.pparse.lazy.safetensors.meta import MAX_HEADER_SIZE
from thirdparty.pparse.lib import ProbeInput, Rank
from thirdparty.pparse.lib.audit import audit
from thirdparty.pparse.scan import ScanConfig, Scanner
from thirdparty.pparse.view.safetensors import SafeTensors, SafeTensorsIndex

MODULE = "thirdparty.pparse.lazy.safetensors"
INDEX = "model.safetensors.index.fp32.json"
WIDTHS = (
    ("BOOL", 8),
    ("I8", 8),
    ("U8", 8),
    ("I16", 16),
    ("U16", 16),
    ("I32", 32),
    ("U32", 32),
    ("I64", 64),
    ("U64", 64),
    ("F16", 16),
    ("F32", 32),
    ("F64", 64),
    ("BF16", 16),
    ("C64", 64),
    ("F4", 4),
    ("F6_E2M3", 6),
    ("F6_E3M2", 6),
    ("F8_E4M3", 8),
    ("F8_E5M2", 8),
    ("F8_E8M0", 8),
    ("F8_E4M3FNUZ", 8),
    ("F8_E5M2FNUZ", 8),
)


def _file(header: bytes | dict, payload: bytes = b"") -> bytes:
    if isinstance(header, dict):
        header = json.dumps(header).encode()
    return struct.pack("<Q", len(header)) + header + payload


def _descriptor(dtype, shape, start, end):
    return {"dtype": dtype, "shape": shape, "data_offsets": [start, end]}


def _sample(name, raw, head_size=64 * 1024):
    return ProbeInput(name=name, path=name, size=len(raw), head=raw[:head_size])


def test_complete_and_bounded_probes():
    assert (
        probe(_sample("weights.dat", _file(b' \t{"a":{"dtype":"U8","shape":[1],"data_offsets":[0,1}}', b"x"))) is None
    )
    valid = _file(b' \t{"a":{"dtype":"U8","shape":[1],"data_offsets":[0,1]}}', b"x")
    assert probe(_sample("weights.dat", valid)).rank == Rank.STRUCTURE
    assert probe(_sample("m.safetensors", _file({}))).rank == Rank.STRUCTURE
    assert probe(_sample("m.dat", _file({}))) is None
    assert probe(_sample("m.dat", _file({"arbitrary": True}))) is None
    assert probe(_sample("m.safetensors", b"version https://git-lfs.github.com/spec/v1")).rank == Rank.EXTENSION
    oversized = ProbeInput("m.dat", "m.dat", MAX_HEADER_SIZE + 9, struct.pack("<Q", MAX_HEADER_SIZE + 1) + b"{}")
    assert probe(oversized) is None
    large = _file(json.dumps({"a": _descriptor("U8", [1], 0, 1)}).encode() + b" " * 70_000, b"x")
    assert probe(_sample("weights.dat", large)).rank == Rank.STRUCTURE
    assert probe(_sample("original.bin", valid[:-1])) is None


@pytest.mark.parametrize("dtype,bits", WIDTHS)
def test_dtype_width_and_raw_access(dtype, bits):
    payload = bytes(range(bits))
    raw = _file({"x": _descriptor(dtype, [8], 0, bits)}, payload)
    view = SafeTensors(tolerant=False).from_bytesio(io.BytesIO(raw))
    root = view.root_node().value
    data = root["tensors"]["x"]
    assert not data.is_loaded()
    assert root["tensor_info"]["x"]["nbytes"] == bits
    assert view.tensor("x").get_data_bytes() == payload
    assert view.coverage() == {"total": len(raw), "known": len(raw), "padding": 0, "opaque": 0}


def test_scalar_empty_padding_metadata_and_native_conversions():
    # An empty tensor may share the starting offset of the next nonempty tensor.
    header = {
        "v": _descriptor("F16", [2], 8, 12),
        "e": _descriptor("F16", [0, 2], 8, 8),
        "": _descriptor("I64", [], 0, 8),
        "__metadata__": {"source": "fixture"},
    }
    header["v"]["extra"] = "allowed"
    raw = _file(json.dumps(header).encode() + b"   ", struct.pack("<qee", 7, 1.5, -2))
    view = SafeTensors(tolerant=False).from_bytesio(io.BytesIO(raw))
    assert view.metadata() == {"source": "fixture"}
    assert view.tensor("").as_numpy().item() == 7
    assert view.tensor("e").as_numpy().shape == (0, 2)
    assert view.tensor("v").as_array() == (1.5, -2.0)
    assert view.coverage() == {"total": len(raw), "known": len(raw) - 3, "padding": 3, "opaque": 0}
    assert view.root_node().value["regions"][0]["fill"] == 32
    for dtype, data, expected in (("BOOL", b"\1", True), ("C64", struct.pack("<ff", 2, -3), 2 - 3j)):
        view = SafeTensors(tolerant=False).from_bytesio(
            io.BytesIO(_file({"a": _descriptor(dtype, [], 0, len(data))}, data))
        )
        assert view.tensor("a").as_numpy().item() == expected


@pytest.mark.parametrize(
    "header,reason",
    [
        (b'{"x": {"dtype":"F16", "dtype":"F16"}}', "duplicate"),
        (b'{"x": {}, "\\u0078": {}}', "duplicate"),
        (b'{"__metadata__":{"same":"first","same":"last"}}', "duplicate"),
        (b'{"__metadata__":{"bad":1}}', "map strings to strings"),
        (b'{"__metadata__":{"bad":"\xff"}}', "utf-8"),
        (b'{"a":{},}', "JSON"),
        (b'{}{}', "JSON"),
        (b'[]', "JSON object"),
    ],
)
def test_rejects_bad_header_before_payload(header, reason):
    with pytest.raises(pparse.UnsupportedFormatException, match=reason):
        SafeTensors(tolerant=False).from_bytesio(io.BytesIO(_file(header, b"{}" * 4)))


def test_header_length_cap_and_null_metadata():
    for size in (0, 1, MAX_HEADER_SIZE + 1):
        raw = struct.pack("<Q", size) + b"{}"
        with pytest.raises(pparse.UnsupportedFormatException, match="header length"):
            SafeTensors(tolerant=False).from_bytesio(io.BytesIO(raw))
    view = SafeTensors(tolerant=False).from_bytesio(io.BytesIO(_file({"__metadata__": None})))
    assert view.metadata() == {}
    assert view.tensor_names() == []


@pytest.mark.parametrize(
    "record,reason",
    [
        (_descriptor("U8", [True], 0, 1), "shape"),
        (_descriptor("U8", [1], False, 1), "data_offsets"),
        (_descriptor("U8", [-1], 0, 1), "shape"),
        (_descriptor("U8", [2**62, 2**62], 0, 1), "shape product"),
        (_descriptor("U8", [1], 1, 0), "reversed"),
        (_descriptor("U8", [1], 0, 2**64), "data_offsets"),
        (_descriptor("F4", [1], 0, 1), "whole number"),
        (_descriptor("F6_E3M2", [3], 0, 1), "whole number"),
        (_descriptor("U8", [2], 0, 1), "imply 2 bytes"),
    ],
)
def test_invalid_descriptor_keeps_metadata_but_has_no_data(record, reason):
    view = SafeTensors(tolerant=False).from_bytesio(io.BytesIO(_file({"x": record}, b"x")))
    assert view.tensor_names() == ["x"]
    assert reason in view.root_node().value["tensor_info"]["x"]["error"]
    assert not view.root_node().value["tensors"]
    with pytest.raises(ValueError, match=reason):
        view.tensor("x").get_data_bytes()


def test_overlap_gap_unknown_dtype_and_trailing_bytes():
    raw = _file(
        {
            "a": _descriptor("U8", [2], 0, 2),
            "b": _descriptor("U8", [2], 1, 3),
            "c": _descriptor("U8", [1], 4, 5),
            "d": _descriptor("FUTURE", [1], 5, 6),
        },
        b"abcdef!",
    )
    view = SafeTensors(tolerant=False).from_bytesio(io.BytesIO(raw))
    assert view.tensor("c").get_data_bytes() == b"e"
    assert view.tensor("d").get_type() == "FUTURE"
    assert view.tensor("d").get_data_bytes() == b"f"
    with pytest.raises(ValueError, match="NumPy conversion"):
        view.tensor("d").as_numpy()
    root = view.root_node().value
    assert root["tensor_info"]["d"]["nbytes"] is None
    assert sorted(root["tensors"]) == ["c", "d"]
    assert sum(region["length"] for region in root["regions"]) == 6
    assert root["coverage"]["opaque"] == 6
    assert any("Gap" in error for error in root["diagnostics"])
    assert any("trailing" in error for error in root["diagnostics"])


def test_nested_short_file_cannot_read_next_member():
    raw = _file({"x": _descriptor("U8", [2], 0, 2)}, b"ab")
    parent = bytes_extraction(b"prefix" + raw + b"secret", "parent")
    for cut in (10, len(raw) - 1):
        child = pparse.BytesExtraction.child_of(parent, str(cut), pparse.Range(parent.data().open(6), cut))
        root = pparse.default_registry().parser(MODULE)()(child).new_result_root()
        with pytest.raises(pparse.EndOfDataException):
            root.load()
        assert "x" not in root.value.get("tensors", {})

    child = pparse.BytesExtraction.child_of(parent, "child", pparse.Range(parent.data().open(6), len(raw)))
    root = parse_with(MODULE, child, "safetensors").value
    assert root["tensors"]["x"].value == b"ab"


@pytest.mark.parametrize("cut_at", ["prefix", "header", "payload-start", "payload-end"])
def test_xml_resume_across_prefix_header_and_payload(cut_at, tmp_path):
    raw = safetensors_bytes({"a": (2,), "b": (3,)}, metadata={"format": "pt"})
    start = 8 + int.from_bytes(raw[:8], "little")
    cut = {"prefix": 5, "header": start - 1, "payload-start": start, "payload-end": len(raw) - 2}[cut_at]
    path = tmp_path / "m.safetensors"
    path.write_bytes(raw[:cut])
    extraction = file_extraction(path)
    root = pparse.default_registry().parser(MODULE)()(extraction).new_result_root()
    with pytest.raises(pparse.EndOfDataException):
        root.load()
    state = pparse.save_xml_string(extraction, fidelity="resume")
    path.write_bytes(raw)
    imported = pparse.load_xml(state.encode(), allow_append=True)
    imported.results()["safetensors"].load()
    view = SafeTensors(imported)
    assert view.metadata() == {"format": "pt"}
    assert view.tensor("a").get_data_bytes() == raw[start : start + 8]
    assert view.tensor("b").get_data_bytes() == raw[start + 8 :]
    assert view.coverage()["total"] == len(raw)
    assert audit(imported).ok


def test_payload_resumes_while_a_spliced_source_grows():
    raw = _file({"a": _descriptor("U8", [2], 0, 2)}, b"ab")
    backing = bytes_extraction(raw, "backing")
    data = pparse.SplicedData(backing.data())
    data.add(0, len(raw) - 1)
    extraction = pparse.BytesExtraction("m.safetensors", reader=pparse.Range.open_ended(data.open()))
    root = pparse.default_registry().parser(MODULE)()(extraction).new_result_root()

    with pytest.raises(pparse.EndOfDataException):
        root.load()
    assert "a" in root.value["tensor_info"] and not root.value["tensors"]
    assert root.value["coverage"]["total"] is None

    data.add(len(raw) - 1, 1)
    data.finalize()
    root.load()
    assert root.value["tensors"]["a"].value == b"ab"
    assert root.value["coverage"]["known"] == len(raw)


def test_index_uses_designated_shards_and_reports_missing(tmp_path):
    (tmp_path / "one.safetensors").write_bytes(safetensors_bytes({"a": (2,), "extra": (1,)}))
    (tmp_path / "two.safetensors").write_bytes(safetensors_bytes({"a": (1,), "b": (2,)}))
    path = tmp_path / INDEX
    mapping = {"a": "one.safetensors", "b": "one.safetensors", "c": "two.safetensors", "d": "gone.safetensors"}
    path.write_text(json.dumps({"metadata": {"total_size": 8}, "weight_map": mapping}))
    view = SafeTensorsIndex(tolerant=False).open_fpath(str(path))
    assert view.metadata() == {"total_size": 8}
    assert view.tensor_names() == list(mapping)
    assert view.tensor("a").get_shape() == [2]
    assert view.tensor("a").as_array() == (0.0, 1.0)
    root = view.root_node().value
    assert len(root["stfiles"]) == 2
    assert root["tensors"]["b"]["data"]["evidence"] == "tensor not found in its designated shard"
    assert root["tensors"]["d"]["data"]["name"] == "gone.safetensors"
    with pytest.raises(ValueError, match="missing"):
        view.tensor("d").get_data_bytes()
    assert audit(view._extraction).ok


@pytest.mark.parametrize(
    "raw",
    [
        b'{"weight_map":{}}',
        b'{"weight_map":{"a":"one.safetensors","b":"two.bin"}}',
        b'{"weight_map":{"a":"one.safetensors","a":"two.safetensors"}}',
        b'{"metadata":{"weight_map":{"a":"one.safetensors"}}}',
        b'{"weight_map":{"a":"../one.safetensors"}}',
        b'{"weight_map":{"a":"x\\\\one.safetensors"}}',
        b'{"weight_map":{"a":"/one.safetensors"}}',
    ],
)
def test_rejects_malformed_index_at_normal_entry_points(raw, tmp_path):
    assert probe_index(_sample("other.json", raw)) is None
    assert probe_index(_sample(INDEX, raw)).rank == Rank.EXTENSION
    path = tmp_path / INDEX
    path.write_bytes(raw)
    with pytest.raises(pparse.UnsupportedFormatException, match="index"):
        SafeTensorsIndex(tolerant=False).open_fpath(str(path))
    assert not Scanner(ScanConfig(parsers=["safetensors.index"])).scan(str(tmp_path)).groups


def test_explicit_index_does_not_follow_a_shard_outside_its_directory(tmp_path):
    (tmp_path / "outside.safetensors").write_bytes(safetensors_bytes({"a": (2,)}))
    repo = tmp_path / "repo"
    repo.mkdir()
    link = repo / "sibling.safetensors"
    try:
        link.symlink_to(tmp_path / "outside.safetensors")
    except (NotImplementedError, OSError):
        pytest.skip("symlinks are unavailable")
    path = repo / INDEX
    path.write_text('{"weight_map":{"a":"sibling.safetensors"}}')

    view = SafeTensorsIndex(tolerant=False).open_fpath(str(path))
    assert view.tensor_names() == ["a"]
    with pytest.raises(ValueError, match="missing"):
        view.tensor("a").get_data_bytes()


def test_variant_claim_reads_beyond_probe_budget(tmp_path):
    (tmp_path / "a.safetensors").write_bytes(safetensors_bytes({"a": (1,)}))
    doc = json.dumps({"metadata": {"note": "m" * 70_000}, "weight_map": {"a": "a.safetensors"}}).encode()
    assert probe_index(_sample(INDEX, doc)).rank == Rank.EXTENSION
    (tmp_path / INDEX).write_bytes(doc)
    (tmp_path / "other.bin").write_bytes(b"fake torch shard")
    (tmp_path / "pytorch_model.bin.index.json").write_text('{"weight_map":{"a":"other.bin"}}')

    result = Scanner(ScanConfig(parsers=["safetensors.index"])).scan(str(tmp_path))
    (group,) = result.groups.values()
    assert group.extraction.results()["safetensors_index"].value["tensors"]["a"]["data"].value == bytes(4)
    limited = Scanner(ScanConfig(parsers=["safetensors.index"], claim_read_max=64 * 1024)).scan(str(tmp_path))
    assert not limited.groups


@pytest.mark.parametrize("compression", [zipfile.ZIP_STORED, zipfile.ZIP_DEFLATED])
def test_index_group_inside_zip(tmp_path, compression):
    path = tmp_path / "checkpoints.zip"
    path.write_bytes(
        zip_bytes(
            {
                "model/" + INDEX: b'{"weight_map":{"a":"a.safetensors"}}',
                "model/a.safetensors": safetensors_bytes({"a": (2,)}),
            },
            compression=compression,
        )
    )
    result = Scanner(ScanConfig(parsers=["zip", "safetensors", "safetensors.index"])).scan(str(path))
    (group,) = result.groups.values()
    assert group.extraction.results()["safetensors_index"].value["tensors"]["a"]["data"].value == struct.pack(
        "<ff", 0, 1
    )


def test_header_cli_and_hash_use_the_validated_metadata(tmp_path, capsys):
    path = tmp_path / "m.safetensors"
    path.write_bytes(safetensors_bytes({"a": (2,)}))
    parser = argparse.ArgumentParser()
    parser.set_defaults(verbose=0, log_level=[])
    register_pparse_safetensors(parser.add_subparsers())
    args = parser.parse_args(["safetensors", "header", str(path)])
    args.func(args)
    assert json.loads(capsys.readouterr().out)["a"]["shape"] == [2]
    args = parser.parse_args(["safetensors", "hash", str(path)])
    args.func(args)
    assert capsys.readouterr().out.strip() == hashlib.sha256(b'{"a":{"dtype":"F32","shape":[2]}}').hexdigest()
    path.write_bytes(struct.pack("<Q", MAX_HEADER_SIZE + 1))
    args = parser.parse_args(["safetensors", "header", str(path)])
    with pytest.raises(pparse.UnsupportedFormatException, match="header length"):
        args.func(args)
