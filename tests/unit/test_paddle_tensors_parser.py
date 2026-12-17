"""Paddle DenseTensor streams (P2): lab oracle, tiling, truncation/resume, hostile input, probe (Beads yannt-l10 phase 2)."""

from __future__ import annotations

import hashlib
import json
import struct
import time
from pathlib import Path
from typing import Any, List, Tuple

import pytest

import thirdparty.pparse.lib as pparse
from fixtures_paddle import BOOL, FP32, INT64, f32, record, stream, three_records
from load_harness import fixed_extraction, new_root
from pparse_fixtures import deep, quiet
from thirdparty.pparse.lazy.paddle import meta
from thirdparty.pparse.lazy.paddle.tensors import probe
from thirdparty.pparse.lib.identify import ProbeInput, Rank
from thirdparty.pparse.lazy.protobuf.meta import PbImport

MODULE = "thirdparty.pparse.lazy.paddle.tensors"
SAMPLES = Path(__file__).resolve().parent.parent / "labs" / "paddle" / "samples"
P2_FILES = sorted(p for p in SAMPLES.rglob("*") if p.suffix in (".pdiparams", ".bin") and Path(str(p) + ".oracle.json").exists())


def _enum_codes() -> dict:
    from importlib import resources

    schema = PbImport(resources.files("thirdparty.pparse.data") / "proto/paddle_framework.pb")
    return {name: number for number, name in schema.enums[".paddle.framework.proto.VarType.Type"].items()}


def _load(data: bytes, name: str = "x.pdiparams") -> Tuple[Any, pparse.Node, str]:
    extraction = fixed_extraction(data, name)
    root = new_root(extraction, MODULE, "pt", {})
    try:
        with quiet():
            root.load()
        return extraction, root, "ok"
    except Exception as e:  # the kind of exception is what is being tested
        return extraction, root, type(e).__name__


def _records(root: pparse.Node) -> List[pparse.Node]:
    return root._value.get("records", [])


def test_lab_samples_exist() -> None:
    assert len(P2_FILES) >= 10


@pytest.mark.parametrize("path", P2_FILES, ids=lambda p: f"{p.parent.name}/{p.name}")
def test_every_lab_stream_matches_its_oracle(path: Path) -> None:
    oracle = json.loads(Path(str(path) + ".oracle.json").read_text())
    data = path.read_bytes()
    codes = _enum_codes()
    _extraction, root, outcome = _load(data, path.name)
    assert outcome == "ok"
    records = _records(root)
    assert len(records) == len(oracle["records"])
    for node, expected in zip(records, oracle["records"]):
        value = node._value
        assert value["index"] == expected["index"] and value["offset"] == expected["offset"]
        assert value["desc_offset"] == expected["desc_offset"] and value["desc_size"] == expected["desc_size"]
        assert value["dims"] == expected["dims"] and value["lod_level"] == expected["lod_level"]
        assert value["dtype_code"] == codes[expected["dtype"]]
        assert value["data_offset"] == expected["data_offset"] and value["nbytes"] == expected["nbytes"]
        assert value["nbytes"] == value["elem_count"] * meta.DTYPES[value["dtype_code"]][1]
        assert not value["data"].is_complete()  # payloads are never read during the parse
        assert hashlib.sha256(value["data"].value).hexdigest() == expected["sha256"]
    # The records tile the file (100% coverage).
    offsets = [r._value["offset"] for r in records]
    ends = [r._value["end"] for r in records]
    assert offsets[0] == 0 and offsets[1:] == ends[:-1] and ends[-1] == len(data) == root._value["end_offset"] == oracle["end"]


def test_the_synthetic_stream_has_lod_and_signed_dims() -> None:
    _e, root, outcome = _load(three_records())
    assert outcome == "ok"
    third = _records(root)[2]._value
    assert third["lod"] == [{"byte_size": 24, "offsets": [0, 1, 3]}] and third["dtype"] == "BOOL"
    assert _records(root)[1]._value["data"].value[8:16] == struct.pack("<q", -2)


def test_a_truncated_stream_only_asks_for_more_data() -> None:
    data = three_records()
    boundaries = {32, 90}  # a cut here is a whole stream
    wrong = []
    for cut in range(1, len(data)):
        _e, root, outcome = _load(data[:cut])
        expected = "ok" if cut in boundaries else "EndOfDataException"
        complete = [r for r in _records(root) if r.is_complete()]
        if outcome != expected or len(complete) != sum(1 for end in (32, 90, 149) if end <= cut):
            wrong.append((cut, outcome, len(complete)))
    assert wrong == []


def test_resume_from_saved_state_at_every_byte(tmp_path: Path) -> None:
    data = three_records()
    path = tmp_path / "t.pdiparams"

    def parse() -> Tuple[Any, pparse.Node]:
        file_data = pparse.FileData(path=str(path))
        extraction = pparse.BytesExtraction(name=path.name, reader=pparse.Range(file_data.open(), file_data.length))
        return extraction, pparse.default_registry().parser(MODULE)()(extraction, "pt").new_result_root()

    path.write_bytes(data)
    with quiet():
        _x, full = parse()
        full.load()
        expected = deep(full)
    wrong: List[Tuple[int, str]] = []
    for cut in range(1, len(data)):
        if cut in (32, 90):
            continue  # a cut between two records is a whole stream
        path.write_bytes(data[:cut])
        with quiet():
            extraction, root = parse()
            try:
                root.load()
                wrong.append((cut, "first load finished"))
                continue
            except pparse.EndOfDataException:
                pass
            state = pparse.save_xml_string(extraction, fidelity="resume")
            path.write_bytes(data)
            resumed = pparse.load_xml(state.encode(), allow_append=True).results()["pt"]
            try:
                resumed.load()
            except Exception as e:
                wrong.append((cut, f"resumed: {type(e).__name__}"))
                continue
            if deep(resumed) != expected:
                wrong.append((cut, "resumed tree differs"))
    assert not wrong, wrong[:12]


HOSTILE = {
    "lod_level 2^60": struct.pack("<IQ", 0, 1 << 60) + bytes(64),
    "lod byte_size past the end": struct.pack("<IQQ", 0, 1, 1 << 40) + bytes(64),
    "desc_size -1": struct.pack("<IQIi", 0, 0, 0, -1) + bytes(40),
    "desc_size 0": record(FP32, [1], f32(1.0), desc_size=0),
    "desc_size 2^31-1": record(FP32, [1], f32(1.0), desc_size=(1 << 31) - 1),
    "dims overflow": record(FP32, [1 << 40, 1 << 40, 1 << 40]),
    "unknown dtype": record(99, [1], bytes(4)),
    "dynamic dim": record(FP32, [-1, 3], bytes(12)),
    "too many dims": record(FP32, [1] * 70),
    "non-zero version": record(FP32, [1], f32(1.0), version=1),
    "non-zero tensor_version": record(FP32, [1], f32(1.0), tensor_version=7),
    "bytes of a different format": b"PK\x03\x04" * 64,
}


@pytest.mark.parametrize("name", sorted(HOSTILE))
def test_hostile_input_finishes_quickly_with_a_bounded_outcome(name: str) -> None:
    start = time.time()
    _e, _root, outcome = _load(HOSTILE[name])
    assert outcome in ("UnsupportedFormatException", "EndOfDataException"), outcome
    assert time.time() - start < 2


def test_garbage_after_the_last_record_keeps_the_earlier_records() -> None:
    good = stream(record(FP32, [2], f32(1.0, 2.0)), record(INT64, [1], struct.pack("<q", 5)))
    _e, root, outcome = _load(good + b"\x00\x00\x00\x00" + struct.pack("<Q", 99) + bytes(20))
    assert outcome == "UnsupportedFormatException"
    done = [r for r in _records(root) if r.is_complete()]
    assert [r._value["dtype"] for r in done] == ["F32", "I64"]


def test_a_huge_declared_tensor_does_not_allocate() -> None:
    # 2^30 float32 elements = 4 GiB declared, a few bytes present.
    _e, _root, outcome = _load(record(FP32, [1 << 30], b"\x00" * 8))
    assert outcome == "EndOfDataException"


# ----- identification -----


def _probe(name: str, data: bytes) -> Any:
    return probe(ProbeInput(name, name, len(data), data[:65536], read_at=lambda o, n: data[o : o + n]))


@pytest.mark.parametrize("path", P2_FILES, ids=lambda p: f"{p.parent.name}/{p.name}")
def test_probe_matches_every_lab_stream_by_structure(path: Path) -> None:
    match = _probe(path.name, path.read_bytes())
    assert match is not None and match.rank == Rank.STRUCTURE and "DenseTensor stream" in match.reason
    assert _probe("variable_without_extension", path.read_bytes()).rank == Rank.STRUCTURE  # any name


def test_probe_reason_names_the_first_record() -> None:
    assert "first record F32 [2]" in _probe("a.bin", three_records()).reason


def test_probe_needs_a_known_end_or_a_next_header() -> None:
    first = record(FP32, [2], f32(1.0, 2.0))
    assert _probe("a.bin", first).rank == Rank.STRUCTURE  # ends at the file end
    assert _probe("a.pdiparams", first + b"junk-after-it").rank == Rank.EXTENSION  # neither
    assert _probe("a.bin", first + b"junk-after-it") is None
    assert _probe("params", b"\0" * 64).rank == Rank.EXTENSION  # zeros: desc_size 0
    assert _probe("a.bin", b"\0" * 64) is None


@pytest.mark.parametrize("name", ["legacy/tiny.pdmodel", "pir/tiny.json", "sd/tiny_p4.pdparams", "sd/tiny.pdopt"])
def test_probe_rejects_other_paddle_files(name: str) -> None:
    assert _probe(Path(name).name, (SAMPLES / name).read_bytes()) is None


# ----- view and scanner -----


def test_the_view_gives_dtype_shape_data_and_numpy() -> None:
    import io

    from thirdparty.pparse.view.paddle import PaddleTensors

    with quiet():
        view = PaddleTensors().from_bytesio(io.BytesIO(three_records()), "t.pdiparams")
    assert view.errors == [] and view.status() == {"present": 3, "partial": False, "ended": True}
    tensor = view.tensor(1)
    assert (tensor.get_type(), tensor.get_shape(), tensor.get_offsets()) == ("I64", [2, 2], [58, 90])
    assert tensor.as_numpy().tolist() == [[1, -2], [3, 4]]
    assert [t.get_type() for t in view.tensors()] == ["F32", "I64", "BOOL"]
    assert view.coverage() == {"known": 149, "padding": 0, "opaque": 0, "size": 149}


def test_the_view_reports_partial_streams_and_an_opaque_tail() -> None:
    import io

    from thirdparty.pparse.view.paddle import PaddleTensors

    data = three_records()
    with quiet():
        cut = PaddleTensors().from_bytesio(io.BytesIO(data[:100]), "t.pdiparams")
    assert cut.status() == {"present": 2, "partial": True, "ended": False}
    assert cut.coverage()["known"] == 90
    with quiet():
        tail = PaddleTensors().from_bytesio(io.BytesIO(data[:90] + b"\x00" * 5), "t.pdiparams")
    assert tail.status()["present"] == 2 and not tail.complete
    assert tail.coverage() == {"known": 90, "padding": 0, "opaque": 5, "size": 95}


def test_bfloat16_and_fp8_are_raw_integers() -> None:
    import io

    from fixtures_paddle import BF16, record
    from thirdparty.pparse.view.paddle import PaddleTensors

    with quiet():
        view = PaddleTensors().from_bytesio(io.BytesIO(record(BF16, [2], b"\x80\x3f\x00\x40")), "t.bin")
    array = view.tensor(0).as_numpy()
    assert str(array.dtype) == "uint16" and array.tolist() == [0x3F80, 0x4000]


def test_the_scanner_finds_a_lone_tensor_stream_and_reads_no_payload(tmp_path: Path) -> None:
    from thirdparty.pparse.scan import ScanConfig, Scanner

    (tmp_path / "w.pdiparams").write_bytes(three_records())
    (tmp_path / "var_without_extension").write_bytes(three_records())
    (tmp_path / "other.pdiparams").write_bytes(b"not a tensor stream")
    result = Scanner(ScanConfig()).scan(str(tmp_path))
    rows = {r["path"].split("/", 1)[1]: r for r in result.report if "path" in r}
    assert rows["w.pdiparams"]["matches"][MODULE]["rank"] == "STRUCTURE"
    assert rows["var_without_extension"]["matches"][MODULE]["rank"] == "STRUCTURE"
    assert rows["other.pdiparams"]["matches"][MODULE]["rank"] == "EXTENSION"
    extraction = result.extractions[f"{tmp_path.name}/w.pdiparams"]
    records = extraction.results()["paddle_tensors"].value["records"]
    assert len(records) == 3 and not any(r.value["data"].is_complete() for r in records)
