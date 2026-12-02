"""bzip2 parser (PLAN-bzip2 phases 1, 3, 4). Data comes from ``bz2.compress`` (creation only)."""

from __future__ import annotations

import bz2
import io
import random
from pathlib import Path
from typing import Any, List, Tuple

import pytest
from pparse_fixtures import bytes_extraction, deep, parse_with, roundtrip, unwrap

import thirdparty.pparse.lib as pparse
from thirdparty.pparse.lazy.bzip2 import meta, probe
from thirdparty.pparse.lib.audit import audit
from thirdparty.pparse.lib.identify import ProbeInput, Rank
from thirdparty.pparse.view.bzip2 import Bzip2

MODULE = "thirdparty.pparse.lazy.bzip2"


def _text(n: int, seed: int = 1) -> bytes:
    rng = random.Random(seed)
    words = [bytes(rng.choice(b"abcdefghij") for _ in range(rng.randrange(2, 9))) for _ in range(300)]
    out = bytearray()
    while len(out) < n:
        out += rng.choice(words) + b" "
    return bytes(out[:n])


def _random(n: int, seed: int = 2) -> bytes:
    rng = random.Random(seed)
    return bytes(rng.getrandbits(8) for _ in range(n))


def _runs(n: int) -> bytes:
    """Runs of 1-15 equal letters: the RLE1 stage shrinks them, so a block holds more than ``level`` x 100k of input."""
    rng = random.Random(3)
    out = bytearray()
    while len(out) < n:
        out += bytes([rng.randrange(97, 123)]) * rng.randrange(1, 16)
    return bytes(out[:n])


def _reference_block_bits(raw: bytes) -> List[int]:
    """Block-magic bit offsets by a plain bit-string search (independent of ``find_magics``)."""
    text = bin(int.from_bytes(raw, "big"))[2:].zfill(len(raw) * 8)
    magic = bin(meta.BLOCK_MAGIC)[2:].zfill(48)
    out, i = [], text.find(magic, 32)
    while i >= 0:
        out.append(i)
        i = text.find(magic, i + 1)
    return out


def _view(raw: bytes, name: str = "x.bz2") -> Bzip2:
    return Bzip2().from_bytesio(io.BytesIO(raw), name)


@pytest.mark.parametrize("level", [1, 2, 5, 9])
@pytest.mark.parametrize("kind", ["text", "random", "runs"])
def test_blocks_match_a_reference_scan_and_decode_alone(level: int, kind: str) -> None:
    n = {1: 380_000, 2: 700_000, 5: 1_600_000, 9: 2_400_000}[level]
    payload = {"text": _text, "random": _random, "runs": _runs}[kind](n)
    raw = bz2.compress(payload, level)
    v = _view(raw)
    blocks = v.blocks()
    scanned = [b.entry["bit_offset"] for b in blocks]
    assert scanned == _reference_block_bits(raw)
    assert all(b.entry["status"] == "complete" for b in blocks) and len(blocks) >= 2
    assert b"".join(b.decode() for b in blocks) == payload
    assert all(b.verify() for b in blocks)
    stream = v.streams()[0]
    assert stream["level"] == level and stream["eos"]["bit_offset"] == blocks[-1].entry["bit_offset"] + blocks[-1].entry["bit_length"]
    offsets = [b.out_range() for b in blocks]
    assert offsets[0][0] == 0 and sum(length for _, length in offsets) == len(payload)
    assert v.payload().peek(len(payload) + 5) == payload


def test_block_fields() -> None:
    raw = bz2.compress(_text(300_000), 1)
    (b0, *_) = _view(raw).blocks()
    bit = b0.entry["bit_offset"]
    assert meta.bits(raw, bit, 48) == meta.BLOCK_MAGIC
    assert b0.entry["crc"] == meta.bits(raw, bit + 48, 32) and b0.entry["randomised"] is False


def test_empty_and_tiny_inputs() -> None:
    for payload in (b"", b"x", b"hello" * 3):
        raw = bz2.compress(payload)
        v = _view(raw)
        assert v.status()["complete"] and v.payload().peek(100) == payload


def test_concatenated_streams_and_trailing_bytes() -> None:
    parts = [_text(150_000, 1), b"", _text(900, 2)]
    for pad, kind in ((b"", None), (bytes(40), "zero"), (b"junk here", "garbage")):
        raw = b"".join(bz2.compress(p, 1) for p in parts) + pad
        v = _view(raw)
        streams = v.streams()
        assert [s["index"] for s in streams] == [0, 1, 2] and all(s["eos"] for s in streams)
        assert streams[-1]["trailing_kind"] == kind and streams[-1]["trailing_bytes"] == len(pad)
        if kind != "garbage":  # the codec rejects non-zero bytes after the last stream
            assert v.payload().peek(10**7) == b"".join(parts)


def test_corrupt_block_raises_by_default_and_recover_skips_it() -> None:
    payload = _text(380_000)
    raw = bytearray(bz2.compress(payload, 1))
    v = _view(bytes(raw))
    blocks = v.blocks()
    victim = blocks[2].entry
    mid = victim["bit_offset"] + victim["bit_length"] // 2
    raw[mid // 8] ^= 0x10
    bad = _view(bytes(raw))
    outputs = dict(bad.recover_blocks())
    assert isinstance(outputs[2], pparse.UnsupportedFormatException)
    good = {i: o for i, o in outputs.items() if i != 2}
    assert all(isinstance(o, bytes) for o in good.values()) and len(outputs) == len(blocks)
    assert b"".join(good[i] for i in sorted(good)) == b"".join(b.decode() for i, b in enumerate(blocks) if i != 2)
    with pytest.raises(pparse.UnsupportedFormatException):
        bad.payload().peek(len(payload))
    assert bad.blocks()[2].verify() is False and bad.blocks()[1].verify() is True


def test_crc_corruption_is_detected() -> None:
    raw = bytearray(bz2.compress(_text(250_000), 1))
    pos = _view(bytes(raw)).blocks()[1].entry["bit_offset"] + 48
    raw[pos // 8] ^= 1 << (7 - pos % 8)
    assert _view(bytes(raw)).blocks()[1].verify() is False


def test_truncation_gives_only_end_of_data_and_the_complete_block_prefix() -> None:
    payload = _text(380_000)
    raw = bz2.compress(payload, 1)
    whole = _view(raw).blocks()
    rng = random.Random(4)
    cuts = sorted(set(range(0, len(raw), 4096)) | {rng.randrange(len(raw)) for _ in range(30)} | {4, 5, 10, len(raw) - 1})
    for cut in cuts:
        ex = bytes_extraction(raw[:cut], "x.bz2")
        try:
            root = parse_with(MODULE, ex, "bzip2")
        except pparse.EndOfDataException:
            assert cut < 4
            continue
        node = root.value["streams"][0].value["blocks"]
        try:
            node.load()
        except pparse.EndOfDataException:
            pass
        found = node._value
        complete = [b for b in found if b["status"] == "complete"]
        assert [b["bit_offset"] for b in found] == [b.entry["bit_offset"] for b in whole][: len(found)], cut
        assert all(b["bit_offset"] + b["bit_length"] <= cut * 8 for b in complete), cut
        # the payload: only EndOfDataException, and what is readable is a prefix of the output
        reader = ex.children()[0].open()
        try:
            got = reader.peek(len(payload) + 1)
        except pparse.EndOfDataException:
            got = reader.peek(reader.known_left())
        assert payload.startswith(got), cut


def test_resume_after_append(tmp_path: Path) -> None:
    raw = bz2.compress(_text(380_000), 1) + bz2.compress(_text(5000, 9), 9)
    path = tmp_path / "x.bz2"
    for cut in range(6, len(raw), len(raw) // 11):
        path.write_bytes(raw[:cut])
        data = pparse.FileData(path=str(path))
        ex = pparse.BytesExtraction(name="x.bz2", reader=pparse.Range(data.open(), data.length))
        root = pparse.default_registry().parser(MODULE)()(ex, "bzip2").new_result_root()
        try:
            root.load()
            root.value["streams"][0].value["blocks"].load()
        except pparse.EndOfDataException:
            pass
        state = pparse.save_xml_string(ex, fidelity="resume")
        path.write_bytes(raw)
        resumed = pparse.load_xml(state.encode(), allow_append=True).results()["bzip2"]
        resumed.load()
        node = resumed.value["streams"][0]
        while node is not None:
            node.value["blocks"].load()
            last = node.value
            node = last["next"]
        assert last["eos"] is not None and last["index"] == 1, cut


def test_magic_search_handles_every_alignment_and_window_edges() -> None:
    for shift in range(8):
        for lead in (0, 1, 7, 100):
            bitstring = ("1" * (lead * 8 + shift)) + bin(meta.BLOCK_MAGIC)[2:].zfill(48) + "0" * 40
            bitstring += "0" * (-len(bitstring) % 8)
            data = int(bitstring, 2).to_bytes(len(bitstring) // 8, "big")
            assert list(meta.find_magics(data)) == [(lead * 8 + shift, meta.BLOCK_MAGIC)]
            assert list(meta.find_magics(data, lead * 8 + shift + 1)) == []


def test_probe_container_and_scanner(tmp_path: Path) -> None:
    import json

    from thirdparty.pparse.lazy.bzip2.container import Bzip2Container
    from thirdparty.pparse.scan.scanner import ScanConfig, Scanner

    raw = bz2.compress(json.dumps({"k": [1, 2, 3]}).encode())

    def p(name: str, data: bytes) -> Any:
        return probe(ProbeInput(name, name, len(data), data[:4096]))

    assert p("a.bz2", raw).rank == Rank.STRUCTURE and p("a.bz2", raw[:4]).rank == Rank.MAGIC
    assert p("a.bz2", b"BZh0" + raw[4:]) is None and p("a.bz2", b"PK\x03\x04") is None
    assert p("a.bz2", bz2.compress(b"")).rank == Rank.STRUCTURE
    ex = bytes_extraction(raw, "d.json.bz2")
    c = Bzip2Container()
    (entry,) = list(c.entries(ex))
    assert entry.name == "d.json" and entry.size is None
    assert c.sample(ex, entry).head == json.dumps({"k": [1, 2, 3]}).encode()
    (tmp_path / "d.json.bz2").write_bytes(raw)
    (tmp_path / "t.tbz2").write_bytes(bz2.compress(__import__("fixtures_tar").tar_bytes([{"path": "in/d.json", "data": b'{"a": 1}'}])))
    result = Scanner(ScanConfig()).scan(str(tmp_path))
    names = list(result.extractions)
    js = next(result.extractions[n] for n in names if n.endswith("d.json.bz2/d.json"))
    assert unwrap(js.results()["json"]) == {"k": [1, 2, 3]}
    assert any(n.endswith("in/d.json") for n in names), names  # .tbz2 -> bzip2 -> tar -> member


def test_payload_names() -> None:
    assert meta.payload_name("a/m.tar.bz2") == "m.tar" and meta.payload_name("m.tbz2") == "m.tar"
    assert meta.payload_name("m.tbz") == "m.tar" and meta.payload_name("blob") == "blob.out"


@pytest.mark.parametrize("fidelity", ["index", "values", "resume"])
def test_xml_round_trip_and_audit(fidelity: str, tmp_path: Path) -> None:
    path = tmp_path / "x.bz2"
    path.write_bytes(bz2.compress(_text(380_000), 1) + bz2.compress(b"tail", 1))
    v = Bzip2().open_fpath(str(path))
    v.streams()
    ex = v._extraction
    ex.children()[0].open().peek(100)
    first, imported, second = roundtrip(ex, fidelity=fidelity)
    assert first == second
    assert {k: deep(x) for k, x in imported.results().items()} == {k: deep(x) for k, x in ex.results().items()}
    report = audit(ex)
    assert report.ok, str(report)
    assert imported.children()[0].open().peek(20) == _text(380_000)[:20]


def test_identify_style_load_reads_only_the_header() -> None:
    raw = bz2.compress(_text(380_000), 1)
    ex = bytes_extraction(raw, "x.bz2")
    seen: List[Tuple[int, int]] = []
    data = ex.data()
    real = data.peek
    data.peek = lambda cursor, n: (seen.append((cursor.tell(), n)), real(cursor, n))[1]  # type: ignore[method-assign]
    parse_with(MODULE, ex, "bzip2")
    assert all(off < 16 and n <= 64 for off, n in seen), seen
