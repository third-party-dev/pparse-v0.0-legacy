"""SentencePiece Lite ``.spm.fb`` (yannt-ql8): flatc-built samples with the shipped schema, see tests/labs/sentencepiece_lite."""

import struct
from pathlib import Path

import pytest
from pparse_fixtures import roundtrip

import thirdparty.pparse.lib as pparse
from thirdparty.pparse.lazy.flatbuffers import probe
from thirdparty.pparse.lib.audit import audit
from thirdparty.pparse.lib.identify import ProbeInput, Rank
from thirdparty.pparse.view.sentencepiece_lite import SentencePieceLite

LAB = Path(__file__).resolve().parent.parent / "labs" / "sentencepiece_lite"


def sample(name: str) -> bytes:
    return (LAB / f"{name}.spm.fb").read_bytes()


def view(name: str) -> SentencePieceLite:
    return SentencePieceLite(tolerant=False).open_fpath(str(LAB / f"{name}.spm.fb"))


def probe_bytes(data: bytes, name: str = "m.spm.fb", head: int = 1 << 16, read_at: bool = True):
    reader = (lambda at, n: data[at : at + n]) if read_at else None
    return probe(ProbeInput(name, name, len(data), data[:head], read_at=reader))


def test_there_is_no_file_identifier() -> None:
    data = sample("unigram")
    root = struct.unpack_from("<I", data)[0]
    assert data[4:8] == bytes(4) and root % 4 == 0  # four bytes of alignment where an identifier would be


@pytest.mark.parametrize("name", ["unigram", "bpe"])
def test_probe_needs_the_name_and_checks_the_parallel_vectors(name: str) -> None:
    data = sample(name)
    match = probe_bytes(data)
    assert match.rank == Rank.STRUCTURE and match.options["relative_path"] == "fbs/sentencepiece_lite/schema.json"
    assert probe_bytes(data, name="m.fb") is None  # no magic: the name is required
    assert probe_bytes(data, name="m.bin") is None


def test_probe_falls_back_to_the_root_table_when_the_vectors_are_out_of_reach() -> None:
    data = sample("unigram")
    root = struct.unpack_from("<I", data)[0]
    match = probe_bytes(data, head=root + 64, read_at=False)
    assert match.rank == Rank.MAGIC and "plausible root table" in match.reason


def test_probe_refuses_unequal_vectors_and_a_broken_root() -> None:
    data = bytearray(sample("unigram"))
    root = struct.unpack_from("<I", data)[0]
    vtable = root - struct.unpack_from("<i", data, root)[0]
    types_slot = struct.unpack_from("<H", data, vtable + 4 + 2 * 3)[0]
    at = root + types_slot
    count_at = at + struct.unpack_from("<I", data, at)[0]
    struct.pack_into("<I", data, count_at, 9)  # types now one short of pieces
    assert probe_bytes(bytes(data)) is None
    assert probe_bytes(b"\xff\xff\xff\xff" + bytes(sample("unigram")[4:])) is None


def test_unigram_vocabulary_and_defaults() -> None:
    v = view("unigram")
    pieces = list(v.pieces())
    assert [p["piece"] for p in pieces[:4]] == ["<unk>", "<s>", "</s>", "\u2581the"]
    assert pieces[3] == {"id": 3, "piece": "\u2581the", "score": -3.25, "type": "NORMAL"}
    assert v.type_counts() == {"UNKNOWN": 1, "CONTROL": 2, "NORMAL": 7}
    meta = v.metadata()
    # unk_id 0 and model_type UNIGRAM equal their defaults, so the builder left them out: the view supplies them
    assert "unk_id" not in v._model() and "model_type" not in v._model()
    assert (meta["unk_id"], meta["bos_id"], meta["eos_id"], meta["pad_id"]) == (0, 1, 2, -1)
    assert meta["model_type_name"] == "UNIGRAM" and meta["scores"] == "scores" and meta["unk_surface"] == " \u2047 "
    assert meta["normalizer_spec"] == {"name": "nmt_nfkc", "add_dummy_prefix": True, "remove_extra_whitespaces": True,
                                       "escape_whitespaces": True, "treat_whitespace_as_suffix": False,
                                       "precompiled_charsmap_bytes": 14}  # fmt: skip
    assert (meta["pieces_trie_blob_bytes"], meta["char_bigram_trie_blob_bytes"], meta["prefix_matcher_trie_blob_bytes"]) == (16, 8, None)
    assert v.problems() == []


def test_bpe_uses_integer_ranks() -> None:
    v = view("bpe")
    meta = v.metadata()
    assert meta["model_type_name"] == "BPE" and meta["scores"] == "int_scores" and meta["has_direct_mappings"] is True
    assert (meta["unk_id"], meta["bos_id"], meta["eos_id"], meta["pad_id"]) == (0, 1, 2, 3)
    assert [p["score"] for p in v.pieces()][4:7] == [-1, -2, -3]
    assert meta["normalizer_spec"]["add_dummy_prefix"] is False and meta["normalizer_spec"]["precompiled_charsmap_bytes"] is None
    assert v.problems() == []


@pytest.mark.parametrize("name", ["unigram", "bpe"])
def test_file_map_tiles_the_file_and_names_the_tries(name: str) -> None:
    data = sample(name)
    regions = view(name).file_map()
    pos = 0
    for region in regions:
        assert region["offset"] == pos
        pos += region["length"]
    assert pos == len(data)
    assert regions[0] == {"kind": "structure", "name": "root offset", "offset": 0, "length": 4, "evidence": "E5"}
    assert {r["kind"] for r in regions} <= {"structure", "data", "padding"}  # nothing opaque
    assert all(r["fill"] == 0 and r["length"] < 8 for r in regions if r["kind"] == "padding")
    names = {r["name"] for r in regions if r["kind"] == "data"}
    assert "ModelProto.pieces_trie_blob" in names
    trie = next(r for r in regions if r["name"] == "ModelProto.pieces_trie_blob")
    assert trie["offset"] % 8 == 0  # force_align: 8 on the trie bytes


def test_audit_and_roundtrip() -> None:
    v = view("unigram")
    v.metadata()
    assert audit(v._extraction).ok
    for fidelity in ("index", "values", "resume"):
        roundtrip(v._extraction, fidelity=fidelity)


def test_large_tries_are_sized_without_being_read() -> None:
    class Deferring(SentencePieceLite):
        PARSER_OPTIONS = dict(SentencePieceLite.PARSER_OPTIONS, defer_bytes=4)

    v = Deferring(tolerant=False).open_fpath(str(LAB / "unigram.spm.fb"))
    node = v._model()["pieces_trie_blob"]
    assert v.metadata()["pieces_trie_blob_bytes"] == 16
    assert node._value is pparse.UNLOADED_VALUE
