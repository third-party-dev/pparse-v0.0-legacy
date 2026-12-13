"""xz / lzma parser (PLAN-xz phases 1, 2, 4, 5). Data comes from ``lzma`` and ``fixtures_xz`` (creation only)."""

from __future__ import annotations

import io
import lzma
import random
from pathlib import Path
from typing import Any, List

import pytest
from fixtures_xz import block, fake_block, stream_header, xz_bytes
from pparse_fixtures import bytes_extraction, deep, parse_with, roundtrip, unwrap

import thirdparty.pparse.lib as pparse
from thirdparty.pparse.lazy.xz import meta, probe
from thirdparty.pparse.lib.audit import audit
from thirdparty.pparse.lib.identify import ProbeInput, Rank
from thirdparty.pparse.view.xz import Xz

MODULE = "thirdparty.pparse.lazy.xz"
CHECKS = [0, 1, 4, 10]


def _text(n: int, seed: int = 1) -> bytes:
    rng = random.Random(seed)
    words = [bytes(rng.choice(b"abcdefghij") for _ in range(rng.randrange(2, 9))) for _ in range(300)]
    out = bytearray()
    while len(out) < n:
        out += rng.choice(words) + b" "
    return bytes(out[:n])


def _random(n: int, seed: int = 2) -> bytes:
    return random.Random(seed).randbytes(n)


PIECES = [_text(60_000, 1), _random(30_000), _text(80_000, 3), b"x"]


def _view(raw: bytes, name: str = "x.xz") -> Xz:
    return Xz().from_bytesio(io.BytesIO(raw), name)


@pytest.mark.parametrize("check", CHECKS)
@pytest.mark.parametrize("chain", ["lzma2", "bcj+lzma2", "delta+lzma2"])
@pytest.mark.parametrize("sizes", [False, True])
def test_walk_layout_matches_the_index_and_blocks_decode_alone(check: int, chain: str, sizes: bool) -> None:
    raw = xz_bytes(PIECES, check, chain, sizes)
    v = _view(raw)
    (stream,) = v.streams()
    assert stream["check_type"] == check and stream["index"] == {"records": 4, "crc_ok": True, "matches": True}
    assert stream["footer"]["flags_match"] and stream["footer"]["size_matches"] and stream["footer"]["crc_ok"]
    blocks = v.blocks()
    assert [b.entry["uncomp_size"] for b in blocks] == [len(p) for p in PIECES]
    assert [b.entry["out_offset"] for b in blocks] == [0, 60_000, 90_000, 170_000]
    assert [b.entry["check"]["type"] for b in blocks] == [meta.CHECK_NAMES[check]] * 4
    assert all(b.entry["status"] == "complete" for b in blocks)
    assert [b.decode() for b in blocks] == PIECES and all(b.verify() for b in blocks)
    assert v.payload().peek(10**7) == b"".join(PIECES) and v.layout_source() == "walk"
    last = blocks[-1].entry  # the index and footer follow the last block exactly
    assert last["offset"] + last["span"] + stream["footer"]["backward_size"] + 12 == len(raw)


@pytest.mark.parametrize("check", CHECKS)
def test_stdlib_compressed_single_block_files(check: int) -> None:
    payload = _text(500_000)
    for preset in (0, 6):
        raw = lzma.compress(payload, lzma.FORMAT_XZ, check=check, preset=preset)
        v = _view(raw)
        (b,) = v.blocks()
        assert b.entry["comp_size"] > 0 and b.entry["unpadded_size"] > b.entry["comp_size"]
        assert b.entry["uncomp_size"] == len(payload) and b.verify() and v.status()["index_matches"] == [True]
        assert v.payload().peek(len(payload) + 1) == payload


def test_chunk_walk_totals_and_dictionary_resets() -> None:
    payload = _text(1_500_000)
    raw = lzma.compress(payload, lzma.FORMAT_XZ, preset=1)
    h = meta.parse_block_header(raw[12:])
    comp, uncomp, chunks = meta.walk_lzma2(lambda o, n: raw[o : o + n], 12 + h["header_size"])
    assert uncomp == len(payload) and len(chunks) > 3
    assert chunks[0][2] is True and sum(1 for c in chunks if c[2]) >= 1
    # raw decoding from a dictionary-reset chunk reproduces the tail of the output
    in_off, out_off, reset = chunks[0]
    dec = lzma.LZMADecompressor(lzma.FORMAT_RAW, filters=meta.filter_chain(h["filters"]))
    start = 12 + h["header_size"] + in_off
    assert dec.decompress(raw[start : start + comp - in_off])[:1000] == payload[out_off : out_off + 1000]


def test_concatenated_streams_padding_and_trailing_bytes() -> None:
    parts = [PIECES[:2], [PIECES[2]], [b"z" * 100]]
    for tail, kind in ((b"", None), (bytes(12), "zero"), (b"garbage", "garbage")):
        raw = xz_bytes(parts[0], 1) + bytes(8) + xz_bytes(parts[1], 4) + bytes(4) + xz_bytes(parts[2], 10) + tail
        v = _view(raw)
        streams = v.streams()
        assert [s["number"] for s in streams] == [0, 1, 2] and [s["padding"] for s in streams] == [8, 4, len(tail) if kind == "zero" else 0]
        assert [s["check"] for s in streams] == ["CRC32", "CRC64", "SHA-256"]
        assert streams[-1]["trailing_kind"] == (None if kind == "zero" else kind)  # zeros after a stream are padding
        if kind != "garbage":
            assert v.payload().peek(10**7) == b"".join(b"".join(p) for p in parts)


def test_corrupt_check_and_corrupt_data_are_detected_per_block() -> None:
    raw = bytearray(xz_bytes(PIECES, 4))
    good = _view(bytes(raw)).blocks()
    victim = good[1].entry
    raw[victim["offset"] + victim["span"] - 1] ^= 1  # last byte of its CRC64
    bad = _view(bytes(raw))
    assert [b.verify() for b in bad.blocks()] == [True, False, True, True]
    outputs = dict(bad.recover_blocks())
    assert isinstance(outputs[1], pparse.UnsupportedFormatException) and outputs[0] == PIECES[0] and outputs[3] == PIECES[3]
    with pytest.raises(pparse.UnsupportedFormatException):
        bad.payload().peek(10**7)
    raw2 = bytearray(xz_bytes(PIECES, 1))
    raw2[good[2].entry["offset"] + good[2].entry["span"] // 2] ^= 0x40
    assert [b.verify() for b in _view(bytes(raw2)).blocks()] == [True, True, False, True]


def test_unsupported_filter_is_reported_not_fatal() -> None:
    raw = stream_header(4) + block(PIECES[0], 4) + fake_block(100, 4000, 4) + block(PIECES[1], 4)
    raw += b""  # no index: the front walk alone lays everything out
    v = _view(raw)
    blocks = v.blocks()
    assert [b.entry["status"] for b in blocks] == ["complete", "unsupported-filter", "complete"]
    assert blocks[1].entry["uncomp_size"] == 4000 and blocks[2].entry["out_offset"] == len(PIECES[0]) + 4000
    with pytest.raises(pparse.UnsupportedFormatException):
        blocks[1].decode()
    assert blocks[2].decode() == PIECES[1]


def test_truncation_gives_only_end_of_data_and_a_block_prefix() -> None:
    raw = xz_bytes(PIECES, 4)
    full = [b.entry for b in _view(raw).blocks()]
    rng = random.Random(5)
    cuts = sorted(set(range(0, len(raw), 4099)) | {rng.randrange(len(raw)) for _ in range(40)} | {5, 11, 12, 13, len(raw) - 1})
    for cut in cuts:
        ex = bytes_extraction(raw[:cut], "x.xz")
        try:
            root = parse_with(MODULE, ex, "xz")
        except pparse.EndOfDataException:
            assert cut < 12 or cut < 6
            continue
        node = root.value["streams"][0].value["blocks"] if root.value["streams"] else None
        if node is not None:
            try:
                node.load()
            except pparse.EndOfDataException:
                pass
            found = node._value
            assert [(b["offset"], b["uncomp_size"]) for b in found] == [(b["offset"], b["uncomp_size"]) for b in full][: len(found)], cut
            assert all(b["offset"] + b["span"] <= cut for b in found), cut
        reader = ex.children()[0].open()
        try:
            got = reader.peek(sum(map(len, PIECES)) + 1)
        except pparse.EndOfDataException:
            got = reader.peek(reader.known_left())
        assert b"".join(PIECES).startswith(got), cut


def test_resume_after_append(tmp_path: Path) -> None:
    raw = xz_bytes(PIECES, 4) + bytes(4) + xz_bytes([b"second"], 1)
    path = tmp_path / "x.xz"
    for cut in list(range(20, len(raw), len(raw) // 9)) + [len(raw) - 1]:
        path.write_bytes(raw[:cut])
        data = pparse.FileData(path=str(path))
        ex = pparse.BytesExtraction(name="x.xz", reader=pparse.Range(data.open(), data.length))
        root = pparse.default_registry().parser(MODULE)()(ex, "xz").new_result_root()
        try:
            root.load()
            root.value["streams"][0].value["blocks"].load()
        except pparse.EndOfDataException:
            pass
        state = pparse.save_xml_string(ex, fidelity="resume")
        path.write_bytes(raw)
        resumed = pparse.load_xml(state.encode(), allow_append=True).results()["xz"]
        resumed.load()
        node = resumed.value["streams"][0]
        while node is not None:
            node.value["blocks"].load()
            last = node.value
            node = last["next"]
        assert last["footer"] is not None and last["number"] == 1, cut


# ----- legacy .lzma -----


def test_lzma_alone() -> None:
    payload = _text(200_000)
    raw = lzma.compress(payload, lzma.FORMAT_ALONE)
    ex = bytes_extraction(raw, "d.bin.lzma")
    root = parse_with(MODULE, ex, "xz")
    v = root.value
    assert v["format"] == "lzma-alone" and v["props"]["lc"] == 3 and v["props"]["pb"] == 2 and v["streams"] == []
    child = ex.children()[0]
    assert child.name() == "d.bin" and child.open().peek(len(payload) + 1) == payload
    for cut in range(14, len(raw), 9973):  # truncated: only EndOfDataException, the output is a prefix
        part = bytes_extraction(raw[:cut], "d.lzma")
        parse_with(MODULE, part, "xz")
        r = part.children()[0].open()
        try:
            got = r.peek(len(payload))
        except pparse.EndOfDataException:
            got = r.peek(r.known_left())
        assert payload.startswith(got), cut
    with pytest.raises(pparse.UnsupportedFormatException):
        parse_with(MODULE, bytes_extraction(b"\xff" * 40, "junk.lzma"), "xz")


def test_probe_container_and_scanner(tmp_path: Path) -> None:
    import json

    from fixtures_tar import tar_bytes

    from thirdparty.pparse.lazy.xz.container import XzContainer
    from thirdparty.pparse.scan.scanner import ScanConfig, Scanner

    payload = json.dumps({"k": [1, 2, 3]}).encode()
    raw = lzma.compress(payload, lzma.FORMAT_XZ)
    alone = lzma.compress(payload, lzma.FORMAT_ALONE)

    def p(name: str, data: bytes) -> Any:
        return probe(ProbeInput(name, name, len(data), data[:4096]))

    assert p("a.xz", raw).rank == Rank.STRUCTURE
    # TASK-18.14 (deliberate change): an LZMA_Alone stream that decodes is STRUCTURE with any name;
    # the header and the suffix alone stay MAGIC; no suffix and no proof stays None.
    assert p("a.lzma", alone).rank == Rank.STRUCTURE and p("a.bin", alone).rank == Rank.STRUCTURE
    assert p("a.lzma", alone[:13] + bytes(range(1, 60))).rank == Rank.MAGIC
    assert p("a.bin", alone[:13] + bytes(range(1, 60))) is None and p("a.bin", alone[:-5]) is None
    assert p("a.xz", b"\xfd7zXZ\x00\x00\x04\x00\x00\x00\x00") is None
    assert p("a.xz", b"PK\x03\x04") is None
    ex = bytes_extraction(raw, "d.json.xz")
    c = XzContainer()
    (entry,) = list(c.entries(ex))
    assert entry.name == "d.json" and c.sample(ex, entry).head == payload
    assert c.read(ex, entry, 1 << 20) == payload
    (tmp_path / "d.json.xz").write_bytes(raw)
    (tmp_path / "t.txz").write_bytes(lzma.compress(tar_bytes([{"path": "in/d.json", "data": b'{"a": 1}'}])))
    result = Scanner(ScanConfig()).scan(str(tmp_path))
    names = list(result.extractions)
    js = next(result.extractions[n] for n in names if n.endswith("d.json.xz/d.json"))
    assert unwrap(js.results()["json"]) == {"k": [1, 2, 3]}
    assert any(n.endswith("in/d.json") for n in names), names  # .txz -> xz -> tar -> member


def test_payload_names() -> None:
    assert meta.payload_name("a/m.tar.xz") == "m.tar" and meta.payload_name("m.txz") == "m.tar"
    assert meta.payload_name("m.lzma") == "m" and meta.payload_name("m.tlz") == "m.tar" and meta.payload_name("blob") == "blob.out"


def test_vli_and_lzma2_dictionary_sizes() -> None:
    from fixtures_xz import vli

    for value in (0, 1, 127, 128, 16383, 16384, 2**32, 2**56 - 1):
        assert meta.read_vli(vli(value), 0) == (value, len(vli(value)))
    assert meta.read_vli(b"\x80", 0) is None
    assert [meta.lzma2_dict_size(i) for i in (0, 1, 2, 16, 40)] == [4096, 6144, 8192, 1 << 20, 0xFFFFFFFF]


@pytest.mark.parametrize("fidelity", ["index", "values", "resume"])
def test_xml_round_trip_and_audit(fidelity: str, tmp_path: Path) -> None:
    path = tmp_path / "x.xz"
    path.write_bytes(xz_bytes(PIECES, 4) + bytes(4) + xz_bytes([b"tail"], 1))
    v = Xz().open_fpath(str(path))
    v.streams()
    ex = v._extraction
    ex.children()[0].open().peek(100)
    first, imported, second = roundtrip(ex, fidelity=fidelity)
    assert first == second
    assert {k: deep(x) for k, x in imported.results().items()} == {k: deep(x) for k, x in ex.results().items()}
    report = audit(ex)
    assert report.ok, str(report)
    assert imported.children()[0].open().peek(20) == PIECES[0][:20]


def test_identify_style_load_reads_only_the_stream_header() -> None:
    ex = bytes_extraction(xz_bytes(PIECES, 4), "x.xz")
    seen: List[Any] = []
    data = ex.data()
    real = data.peek
    data.peek = lambda cursor, n: (seen.append((cursor.tell(), n)), real(cursor, n))[1]  # type: ignore[method-assign]
    parse_with(MODULE, ex, "xz")
    assert all(off < 16 and n <= 64 for off, n in seen), seen


# ----- TASK-18.14: lzma-alone without a .lzma name -----


def test_lzma_alone_probe_has_no_false_structure_matches() -> None:
    """20,000 random buffers behind a plausible LZMA_Alone header: none may decode."""
    import struct

    rng = random.Random(1814)
    hits = 0
    for _ in range(20_000):
        size = rng.choice([(1 << 64) - 1, rng.randrange(1, 1 << 20)])
        head = bytes([rng.choice([0x5D, 0x00, 0x2C, 0x5E])]) + struct.pack("<IQ", 1 << rng.randrange(16, 27), size)
        buf = head + bytes(rng.getrandbits(8) for _ in range(rng.choice((64, 512, 4096))))
        m = probe(ProbeInput("blob.bin", "blob.bin", len(buf) * 4, buf))
        hits += m is not None and m.rank == Rank.STRUCTURE
    assert hits == 0


def test_lzma_alone_without_suffix_is_scanned(tmp_path: Path) -> None:
    import pickle

    from fixtures_tar import tar_bytes

    from thirdparty.pparse.scan.scanner import ScanConfig, Scanner

    (tmp_path / "model.joblib").write_bytes(lzma.compress(pickle.dumps({"w": [1, 2]}, protocol=2), lzma.FORMAT_ALONE))
    (tmp_path / "bundle").write_bytes(lzma.compress(tar_bytes([{"path": "in/e.json", "data": b'{"a": 1}'}]), lzma.FORMAT_ALONE))
    result = Scanner(ScanConfig()).scan(str(tmp_path))
    names = list(result.extractions)
    pkl = next(result.extractions[n] for n in names if n.endswith("model.joblib/model.joblib.out"))
    assert "pkl" in pkl.results()  # the pickle parser's result key
    assert any(n.endswith("in/e.json") for n in names), names


@pytest.mark.parametrize("known_size", [True, False])
@pytest.mark.parametrize("tail,kind", [(b"", None), (bytes(40), "zero"), (b"junk here", "garbage")])
def test_lzma_alone_stream_end_records_trailing_bytes(known_size: bool, tail: bytes, kind: Any) -> None:
    payload = _text(50_000)
    raw = lzma.compress(payload, lzma.FORMAT_ALONE)
    if known_size:  # rewrite the size field: then the stream has no end marker requirement
        filt = [{"id": lzma.FILTER_LZMA1, "preset": 6}]
        comp = lzma.LZMACompressor(lzma.FORMAT_RAW, filters=filt)
        body = comp.compress(payload) + comp.flush()
        raw = raw[:5] + len(payload).to_bytes(8, "little") + body
    ex = bytes_extraction(raw + tail, "d.bin.lzma")
    root = parse_with(MODULE, ex, "xz")
    assert ex.children()[0].open().peek(len(payload) + 1) == payload
    node = root.value["stream_end"]
    node.load()
    end = unwrap(node)
    assert end["payload_length"] == len(payload) and end["stream_length"] == len(raw)
    assert end["trailing_bytes"] == len(tail) and end["trailing_kind"] == kind


def test_lzma_alone_stream_end_truncation_and_corruption() -> None:
    raw = lzma.compress(_text(20_000), lzma.FORMAT_ALONE)
    root = parse_with(MODULE, bytes_extraction(raw[: len(raw) // 2], "d.lzma"), "xz")
    with pytest.raises(pparse.EndOfDataException):
        root.value["stream_end"].load()
    bad = bytearray(raw)
    bad[40] ^= 0xFF
    root = parse_with(MODULE, bytes_extraction(bytes(bad), "d.lzma"), "xz")
    with pytest.raises(pparse.UnsupportedFormatException):
        root.value["stream_end"].load()


@pytest.mark.parametrize("fidelity", ["index", "values", "resume"])
def test_lzma_alone_xml_round_trip_and_audit(fidelity: str) -> None:
    from thirdparty.pparse.lib.audit import audit

    raw = lzma.compress(_text(30_000), lzma.FORMAT_ALONE) + b"tail"
    ex = bytes_extraction(raw, "d.bin")
    root = parse_with(MODULE, ex, "xz")
    root.value["stream_end"].load()
    ex.children()[0].open().peek(100)
    first, imported, second = roundtrip(ex, fidelity=fidelity)
    assert first == second
    assert {k: deep(x) for k, x in imported.results().items()} == {k: deep(x) for k, x in ex.results().items()}
    report = audit(ex)
    assert report.ok, str(report)


def test_lzma_alone_ratio_limits_bound_a_bomb() -> None:
    from thirdparty.pparse.lib import checkpoints

    raw = lzma.compress(bytes(8 << 20), lzma.FORMAT_ALONE)  # 8 MiB of zeros in about 1 KiB
    old = checkpoints.set_default_policy(checkpoints.CheckpointPolicy(max_ratio={"lzma-alone": 10}))
    try:
        ex = bytes_extraction(raw, "zeros.bin")
        root = parse_with(MODULE, ex, "xz")
        with pytest.raises(pparse.UnsupportedFormatException, match="ratio"):
            root.value["stream_end"].load()
        with pytest.raises(pparse.UnsupportedFormatException, match="10:1"):
            ex.children()[0].open().peek(8 << 20)
    finally:
        checkpoints.set_default_policy(old)
