"""SentencePiece ``.model``: probe, schema-driven parse, view, regions, truncation and hostile input."""

from __future__ import annotations

import io
import os
from pathlib import Path

import pytest

import thirdparty.pparse.lib as pparse
from fixtures_paddle import varint
from fixtures_sentencepiece import DEFAULT_PIECES, charsmap, field, model
from pparse_fixtures import bytes_extraction
from thirdparty.pparse.lazy.protobuf import SENTENCEPIECE_OPTIONS, probe
from thirdparty.pparse.lib.audit import audit
from thirdparty.pparse.lib.identify import ProbeInput, Rank
from thirdparty.pparse.view.sentencepiece import SentencePiece

PROTOBUF = "thirdparty.pparse.lazy.protobuf"
SAMPLES = [p for p in os.environ.get("PPARSE_SENTENCEPIECE_SAMPLES", "").split(os.pathsep) if p]


def _probe(data: bytes, name: str = "tokenizer.model", size=None):
    return probe(ProbeInput(name=name, path=name, size=len(data) if size is None else size, head=data[:65536]))


def _view(data: bytes, **kw) -> SentencePiece:
    return SentencePiece(tolerant=False).from_bytesio(io.BytesIO(data), "m.model", **kw)


# ----- identification -----


def test_probe_structure_with_options() -> None:
    match = _probe(model())
    assert match.rank == Rank.STRUCTURE and match.options == SENTENCEPIECE_OPTIONS
    assert "SentencePiece" in match.label


def test_probe_ignores_the_file_name() -> None:
    assert _probe(model(), "spiece").rank == Rank.STRUCTURE


def test_probe_old_writer_without_scores_or_types() -> None:
    pieces = [("<unk>", None, 2), ("<s>", None, 3), ("a", None, None)]
    assert _probe(model(pieces)).rank == Rank.STRUCTURE


def test_probe_tiny_file_with_one_piece_needs_the_whole_file() -> None:
    data = model([("a", 0.0, None)])
    assert _probe(data).rank == Rank.STRUCTURE
    assert _probe(data, size=10 * len(data)) is None  # a bigger file with one piece in the head is not enough


def test_probe_head_cut_inside_a_record_still_matches() -> None:
    data = model()
    assert _probe(data[: len(data) // 3]).rank == Rank.STRUCTURE


@pytest.mark.parametrize(
    "data",
    [
        b"",
        b"\x08\x07\x12\x03abc",  # ONNX-like: field 1 varint
        field(1, field(1, "x") + field(2, 1.0) + field(3, 9)) * 4,  # type 9 is not a SentencePiece.Type
        field(1, field(1, b"\xff\xfe")) * 4,  # not UTF-8
        field(1, field(1, "")) * 4,  # piece must not be empty
        field(1, field(2, 1.0)) * 4,  # first field is not the piece string
        field(1, field(1, "a") + field(4, 1)) * 4,  # trailing field inside a record
        field(1, field(1, "a")) * 3 + b"\x1a\x00",  # a non-piece top-level tag after the pieces
        b"\x0a\x80" * 10,  # unterminated varint
    ],
)
def test_probe_rejects(data: bytes) -> None:
    assert _probe(data) is None


def test_probe_leaves_other_protobuf_formats_alone() -> None:
    paddle = field(1, b"\x08\x00\x10\xff\xff\xff\xff\xff\xff\xff\xff\xff\x01") + field(4, b"\x08\x00")
    onnx = field(1, 7) + field(2, b"pparse-test") + field(7, field(2, b"g"))
    assert _probe(paddle, "m.pdmodel").label != "SentencePiece model (ModelProto)"
    assert _probe(onnx, "m.onnx").label == "ONNX model"


# ----- parse and view -----


def test_view_pieces_and_defaults() -> None:
    view = _view(model())
    assert view.complete
    assert [p["piece"] for p in view.pieces()] == ["<unk>", "<s>", "</s>", "▁the", "e"]
    first, last = list(view.pieces())[0], list(view.pieces())[-1]
    assert first == dict(id=0, piece="<unk>", score=0.0, type="UNKNOWN")
    assert last["type"] == "NORMAL" and last["score"] == pytest.approx(-4.5)
    assert view.type_counts() == {"UNKNOWN": 1, "CONTROL": 2, "NORMAL": 2}


def test_view_metadata_provenance_and_proto2_defaults() -> None:
    meta = _view(model(model_type=2, trainer_extra=field(40, 3) + field(41, -1) + field(35, 1))).metadata()
    assert meta["model_type_name"] == "BPE" and meta["vocab_size"] == 5 and meta["input"] == ["corpus.txt"]
    assert (meta["unk_id"], meta["bos_id"], meta["eos_id"], meta["pad_id"]) == (3, -1, 2, -1)
    assert meta["byte_fallback"] == 1 and meta["normalizer_spec"]["name"] == "nmt_nfkc"
    assert meta["piece_count"] == 5


def test_view_self_test_data_is_named_not_unknown() -> None:
    samples = field(1, field(1, "Hello") + field(2, "He llo")) * 2
    view = _view(model(extra_top=field(4, samples)))
    assert view.metadata()["self_test_samples"] == 2
    assert not [r for r in view.regions() if r["name"].startswith("unknown")]


def test_regions_split_the_charsmap_and_cover_the_rest() -> None:
    data = model(cmap=charsmap(512, b"ab\x00cd\x00"))
    view = _view(data)
    trie, pool = view.regions()
    assert (trie["kind"], trie["length"], pool["length"]) == ("opaque", 2048, 6)
    assert data[trie["offset"] - 4 : trie["offset"]] == (2048).to_bytes(4, "little")
    assert pool["offset"] == trie["offset"] + 2048 and data[pool["offset"] :][:6] == b"ab\x00cd\x00"
    cov = view.coverage()
    assert cov["size"] == len(data) and cov["opaque"] == 2054 and cov["known"] == len(data) - 2054


@pytest.mark.parametrize("cmap", [b"", b"\x01\x02", (1000).to_bytes(4, "little") + bytes(2000), (4096).to_bytes(4, "little") + bytes(16)])
def test_regions_with_a_bad_charsmap_stay_one_opaque_range(cmap: bytes) -> None:
    data = model(cmap=cmap)
    regions = _view(data).regions()
    assert len(regions) <= 1 and all(r["evidence"].startswith("E1") for r in regions)
    assert all(0 <= r["offset"] and r["offset"] + r["length"] <= len(data) for r in regions)


def test_unknown_fields_are_opaque_regions() -> None:
    data = model(extra_top=field(77, b"abcdefgh"))
    regions = _view(data).regions()
    unknown = [r for r in regions if r["name"] == "unknown field 77"]
    assert len(unknown) == 1 and data[unknown[0]["offset"] :][:8] == b"abcdefgh"


def test_large_charsmap_stays_unloaded() -> None:
    view = _view(model(cmap=charsmap(32 * 1024)))  # 128 KiB trie, above the default defer_bytes
    blob = view.normalizer_spec()["precompiled_charsmap"]
    assert not blob.is_complete()
    assert len(blob.value) == 4 + 32 * 1024 * 4 + 2


def test_audit_clean() -> None:
    report = audit(_view(model(cmap=charsmap(32 * 1024)))._extraction)
    assert report.ok, str(report)


# ----- truncation and hostile input -----


def test_truncation_never_raises_and_resumes_to_the_full_parse() -> None:
    data = model(cmap=charsmap(256))
    full = [p["piece"] for p in _view(data).pieces()]
    for cut in range(1, len(data), 37):
        view = SentencePiece(tolerant=True).from_bytesio(io.BytesIO(data[:cut]), "m.model")
        assert all(isinstance(e, pparse.EndOfDataException) for e in view.errors), (cut, view.errors)
        got = [p["piece"] for p in view.pieces()]
        assert got == full[: len(got)]
        for region in view.regions():  # regions of a partial parse stay inside the bytes seen so far
            assert region["offset"] + region["length"] <= cut, (cut, region)


@pytest.mark.parametrize(
    "data",
    [
        field(1, field(1, "a")) + varint(2 << 3 | 2) + varint(1 << 40),  # trainer_spec longer than the file
        field(1, field(1, "a")) * 3 + varint(3 << 3 | 2) + varint(2**63),  # absurd length
        field(1, field(1, "a")) * 3 + varint(3 << 3 | 2) + varint(5) + field(2, b"x"),  # charsmap cut off
        field(1, field(1, "a")) * 3 + field(3, field(2, (1 << 30).to_bytes(4, "little") + b"\x00")),  # trie size >> blob
        b"\x0a" * 2000,  # a 2000-deep run of empty-length records
    ],
)
def test_hostile_input_finishes_with_a_partial_tree_or_a_recorded_error(data: bytes) -> None:
    view = SentencePiece(tolerant=True).from_bytesio(io.BytesIO(data), "m.model")
    for region in view.regions():
        assert 0 <= region["offset"] and region["offset"] + region["length"] <= len(data)


# ----- XML round trip -----


def test_xml_round_trip(tmp_path: Path) -> None:
    data = model(cmap=charsmap(256))
    extraction = bytes_extraction(data, "m.model")
    parser = pparse.default_registry().parser(PROTOBUF)(**SENTENCEPIECE_OPTIONS)(extraction, "sp")
    parser.new_result_root().load()
    path = tmp_path / "m.xml"
    pparse.save_xml(extraction, path, fidelity="resume")
    imported = pparse.load_xml(path, allow_append=True)
    root = imported.results()["sp"]
    assert [n.value["piece"] for n in root.value["pieces"]] == [p[0] for p in DEFAULT_PIECES]


# ----- real samples (skipped when absent) -----


@pytest.mark.parametrize("path", SAMPLES or [pytest.param("", marks=pytest.mark.skip(reason="set PPARSE_SENTENCEPIECE_SAMPLES"))])
def test_real_sample(path: str) -> None:
    raw = Path(path).read_bytes()
    assert _probe(raw, Path(path).name, size=len(raw)).rank == Rank.STRUCTURE
    view = SentencePiece(tolerant=False).open_fpath(path)
    assert view.complete
    meta = view.metadata()
    cov = view.coverage()
    assert cov["size"] == len(raw) and cov["known"] + cov["opaque"] == len(raw)
    assert meta["piece_count"] == view.piece_count() > 0
    trie, pool = view.regions()[:2]
    assert trie["length"] % 1024 == 0 and raw[trie["offset"] + trie["length"] + pool["length"] - 1] == 0
    assert audit(view._extraction).ok
