"""Persistent block checkpoints of bzip2 (PLAN-bzip2 phase 2) and xz (PLAN-xz phase 3).

Streams are made with stdlib ``bz2`` / ``lzma`` (creation only) and the xz fixture writer; blocks are
found by the codec's own framing, which this file checks against independent block decoding.
"""

from __future__ import annotations

import bz2
import io
import random
from pathlib import Path
from typing import Any, List

import pytest
from pparse_fixtures import bytes_extraction

import thirdparty.pparse.lib as pparse
from thirdparty.pparse.codecs.bzip2 import blocks as bb
from thirdparty.pparse.lib.audit import audit
from thirdparty.pparse.codecs.bzip2.blockdec import Bzip2BlockDecoder
from thirdparty.pparse.lib.checkpoints import CheckpointPolicy
from thirdparty.pparse.lib.data import DerivedData

POLICY = CheckpointPolicy(persist=True, spacing=64 << 10, min_stream=0)


def _text(n: int, seed: int = 1) -> bytes:
    rng = random.Random(seed)
    words = [bytes(rng.choice(b"abcdefghij") for _ in range(rng.randrange(2, 9))) for _ in range(400)]
    out = bytearray()
    while len(out) < n:
        out += rng.choice(words) + b" "
    return bytes(out[:n])


TEXT = _text(1 << 20, 7)
BZ = bz2.compress(TEXT, 1)  # 100 kB blocks: about ten
BZ2STREAMS = bz2.compress(TEXT[:400_000], 1) + bz2.compress(TEXT[400_000:], 1)


def _derived(raw: bytes, policy: Any = POLICY, index: Any = None) -> DerivedData:
    return DerivedData(pparse.BytesIoData(io.BytesIO(raw)), "bzip2", 0, len(raw), None, index=index, policy=policy)


def _blocks_independent(raw: bytes) -> List[tuple]:
    """``(in_bit, out)`` of every block, found by an independent bit search and per-block decoding."""
    streams = [0]
    if raw is BZ2STREAMS:
        streams.append(len(bz2.compress(TEXT[:400_000], 1)))
    out, res = 0, []
    for stream_at in streams:
        data = raw[stream_at:]
        level = data[3] - 0x30
        starts = [p for p, _m in bb.find_magics(data)]
        for a, b in zip(starts, starts[1:]):
            if raw is BZ2STREAMS and stream_at == 0 and a >= 8 * streams[1]:
                break  # the second stream's blocks are searched from its own start
            res.append((stream_at * 8 + a, out))
            out += len(bb.decode_block(data, level, a, b))
    return res


# ----- the block decoder -----


def _drain(dec: Bzip2BlockDecoder, data: bytes) -> bytes:
    """Feed ``data`` (as one input), then take every output the decoder can produce."""
    out = bytearray(dec.decompress(data))
    while not dec.needs_input:
        out += dec.decompress(b"", 1 << 16)
    out += dec.end_input()
    return bytes(out)


@pytest.mark.parametrize("chunk", [1 << 20, 4097, 257])
def test_block_decoder_matches_and_reports_every_block(chunk: int) -> None:
    dec = Bzip2BlockDecoder()
    out = bytearray()
    for i in range(0, len(BZ), chunk):
        out += dec.decompress(BZ[i : i + chunk])
        while not dec.needs_input:
            out += dec.decompress(b"", 1 << 16)
    out += dec.end_input()
    assert bytes(out) == TEXT and dec.eof
    got = [(b, o) for b, o, *_ in dec.block_starts]
    assert got == _blocks_independent(BZ) and len(got) >= 8


def test_two_streams_and_padding() -> None:
    dec = Bzip2BlockDecoder()
    got = _drain(dec, BZ2STREAMS + b"\0\0\0\0\0")
    assert got == TEXT and dec.eof


def test_trailing_garbage_and_cut_streams() -> None:
    dec = Bzip2BlockDecoder()
    with pytest.raises(pparse.UnsupportedFormatException):
        _drain(dec, BZ + b"garbage!")
    for cut in (3, 30, len(BZ) // 2, len(BZ) - 3):
        dec = Bzip2BlockDecoder()
        got = _drain(dec, BZ[:cut])
        assert TEXT.startswith(got) and not dec.eof


def test_corrupt_block_raises() -> None:
    bad = bytearray(BZ)
    bad[len(bad) // 2] ^= 0x10
    dec = Bzip2BlockDecoder()
    with pytest.raises(pparse.UnsupportedFormatException):
        _drain(dec, bytes(bad))


# ----- indexes in DerivedData -----


def _walked(raw: bytes) -> Any:
    d = _derived(raw)
    assert d._bytes_at(0, len(TEXT) + 1) == TEXT
    return d, d.checkpoint_index()


def test_persist_records_every_block_without_windows() -> None:
    d, idx = _walked(BZ)
    assert idx.blockwise and idx.complete and idx.out_length == len(TEXT)
    assert [(c.in_bit, c.out) for c in idx.checkpoints] == _blocks_independent(BZ)
    assert all(not c.window and c.verify and c.extra["level"] == 1 for c in idx.checkpoints)
    assert not idx.boundaries and idx.frontier is not None
    assert cpmod_check(idx) == []


def cpmod_check(idx: Any) -> List[str]:
    from thirdparty.pparse.lib.checkpoints import check_index

    return check_index(idx)


@pytest.mark.parametrize("raw", [BZ, BZ2STREAMS], ids=["one-stream", "two-streams"])
def test_restore_at_every_block(raw: bytes) -> None:
    _d, idx = _walked(raw)
    assert len(idx.checkpoints) >= 8
    for cp in idx.checkpoints:
        d = _derived(raw, index=idx)
        assert d._bytes_at(cp.out + 5, 300_000) == TEXT[cp.out + 5 : cp.out + 300_005]
        assert d.stats()["persistent_restores"] == (1 if cp.out else 0) and d.stats()["restore_failures"] == 0


def test_restored_read_to_the_end_checks_the_combined_crc() -> None:
    _d, idx = _walked(BZ)
    cp = idx.checkpoints[3]
    d = _derived(BZ, index=idx)
    assert d._bytes_at(cp.out, len(TEXT)) == TEXT[cp.out :]
    assert d.length == len(TEXT)
    bad = bytearray(BZ)
    tail = len(BZ) - 2  # the combined CRC fills the last bytes (bar padding bits)
    bad[tail] ^= 0xFF
    d2 = _derived(bytes(bad), index=idx)
    with pytest.raises(pparse.UnsupportedFormatException):
        d2._bytes_at(cp.out, len(TEXT))


def test_changed_source_discards_the_checkpoint_and_falls_back() -> None:
    _d, idx = _walked(BZ)
    cp = idx.checkpoints[5]
    other = bz2.compress(_text(1 << 20, 99), 1)
    assert len(other) != len(BZ)
    d = _derived(other, index=idx)
    want = bz2.decompress(other)
    assert d._bytes_at(cp.out, 1000) == want[cp.out : cp.out + 1000]
    assert d.stats()["restore_failures"] + d.stats()["verify_failures"] >= 1


def test_persist_off_uses_the_plain_decoder() -> None:
    d = _derived(BZ, policy=CheckpointPolicy(persist=False))
    assert not isinstance(d.new_decoder(), Bzip2BlockDecoder)
    assert d._bytes_at(0, len(TEXT) + 1) == TEXT
    assert not d.checkpoint_index().checkpoints


def test_cut_stream_resumes_from_the_frontier(tmp_path: Path) -> None:
    path = tmp_path / "s.bz2"
    for cut in (len(BZ) // 3, len(BZ) // 2 + 77, len(BZ) - 40):
        path.write_bytes(BZ[:cut])
        data = pparse.FileData(path=str(path))
        root = pparse.BytesExtraction(name="s", reader=pparse.Range(data.open(), data.length))
        derived = DerivedData(data, "bzip2", 0, None, None, policy=POLICY)
        pparse.BytesExtraction.child_of(
            root, "out", pparse.Range.open_ended(derived.open()), provenance=pparse.Derived(root, "bzip2", 0, None)
        )
        with pytest.raises(pparse.EndOfDataException):
            derived._bytes_at(0, len(TEXT) + 1)
        state = pparse.save_xml_string(root, fidelity="resume", inline_buffer_max=0)
        assert "<frontier " in state
        path.write_bytes(BZ)
        out = pparse.load_xml(state.encode(), allow_append=True).children()[0].data()
        frontier = out.index.frontier
        assert frontier is not None and frontier.out > 0 and not frontier.window
        assert out._bytes_at(frontier.out, len(TEXT)) == TEXT[frontier.out :]
        assert out.stats()["decoded"] <= len(TEXT) - frontier.out + DerivedData.IN_CHUNK + (1 << 20)


# ----- XML -----


def _doc(raw: bytes) -> Any:
    root = bytes_extraction(raw, "s")
    derived = DerivedData(root.data(), "bzip2", 0, len(raw), None, policy=POLICY)
    pparse.BytesExtraction.child_of(
        root, "out", pparse.Range.open_ended(derived.open()), provenance=pparse.Derived(root, "bzip2", 0, len(raw))
    )
    assert derived._bytes_at(0, len(TEXT) + 1) == TEXT
    return root, derived


def test_xml_round_trip_keeps_block_checkpoints_and_restores() -> None:
    root, derived = _doc(BZ)
    text = pparse.save_xml_string(root, inline_buffer_max=len(BZ) + 10)
    assert "<checkpoints " in text and 'extra="' in text
    loaded = pparse.load_xml(text.encode())
    out = loaded.children()[0].data()
    a, b = derived.index, out.index
    assert [(c.in_bit, c.out, c.verify, c.extra) for c in b.checkpoints] == [(c.in_bit, c.out, c.verify, c.extra) for c in a.checkpoints]
    last = b.checkpoints[-1]
    assert out._bytes_at(last.out + 10, 500) == TEXT[last.out + 10 : last.out + 510]
    assert out.stats()["persistent_restores"] == 1
    assert audit(loaded).ok
    assert pparse.save_xml_string(loaded, inline_buffer_max=len(BZ) + 10) == text


def test_block_checkpoints_validate_against_the_xsd(tmp_path: Path) -> None:
    etree = pytest.importorskip("lxml.etree")
    from importlib import resources

    root, _d = _doc(BZ)
    path = tmp_path / "c.xml"
    pparse.save_xml(root, str(path), inline_buffer_max=len(BZ) + 10)
    schema = etree.XMLSchema(etree.parse(str(resources.files("thirdparty.pparse.data") / "pparse-1.xsd")))
    assert schema.validate(etree.parse(str(path))), schema.error_log


def test_max_windows_does_not_thin_block_checkpoints() -> None:
    root, derived = _doc(BZ)
    n = len(derived.index.checkpoints)
    policy = CheckpointPolicy(persist=True, spacing=64 << 10, min_stream=0, max_windows=2)
    derived.index.policy = policy
    from thirdparty.pparse.lib.checkpoints import save_plan

    plan = save_plan(derived.index, policy, "full", len(TEXT))
    assert plan is not None and len(plan.windows) == n


# ===== xz =====

import lzma  # noqa: E402
from fixtures_xz import xz_bytes  # noqa: E402

from thirdparty.pparse.codecs.xz.blockdec import XzBlockDecoder  # noqa: E402

PIECES = [TEXT[i : i + (128 << 10)] for i in range(0, len(TEXT), 128 << 10)]  # 8 blocks
XZ_ONE = xz_bytes(PIECES, check=4)


def _xz_derived(raw: bytes, policy: Any = POLICY, index: Any = None) -> DerivedData:
    return DerivedData(pparse.BytesIoData(io.BytesIO(raw)), "xz", 0, len(raw), None, index=index, policy=policy)


def _xz_starts(raw: bytes) -> List[tuple]:
    """``(in_bit, out)`` of every block of single-stream ``raw``: from the index, which the walk must agree with."""
    from thirdparty.pparse.lazy.xz import meta

    footer = meta.parse_footer(raw[-12:])
    index = raw[len(raw) - 12 - footer["backward_size"] : len(raw) - 12]
    records, _total, _ok = meta.parse_index(index)
    pos, out, res = 12, 0, []
    for unpadded, uncomp in records:
        res.append((pos * 8, out))
        pos += -(-unpadded // 4) * 4
        out += uncomp
    return res


def _xz_drain(dec: Any, data: bytes) -> bytes:
    out = bytearray(dec.decompress(data))
    while not dec.needs_input:
        out += dec.decompress(b"", 1 << 16)
    out += dec.end_input()
    return bytes(out)


@pytest.mark.parametrize("check", [0, 1, 4, 10])
@pytest.mark.parametrize("sizes", [False, True])
@pytest.mark.parametrize("chain", ["lzma2", "bcj+lzma2", "delta+lzma2"])
def test_xz_block_decoder_matches_and_reports_every_block(check: int, sizes: bool, chain: str) -> None:
    raw = xz_bytes(PIECES, check=check, chain=chain, sizes=sizes)
    dec = XzBlockDecoder()
    got = _xz_drain(dec, raw)
    assert got == TEXT and dec.eof
    assert [(b, o) for b, o, *_ in dec.block_starts] == _xz_starts(raw)


@pytest.mark.parametrize("chunk", [4099, 100_000])
def test_xz_block_decoder_in_small_chunks(chunk: int) -> None:
    dec = XzBlockDecoder()
    out = bytearray()
    for i in range(0, len(XZ_ONE), chunk):
        out += dec.decompress(XZ_ONE[i : i + chunk], 1 << 16)
        while not dec.needs_input:
            out += dec.decompress(b"", 1 << 16)
    out += dec.end_input()
    assert bytes(out) == TEXT and dec.eof
    assert [(b, o) for b, o, *_ in dec.block_starts] == _xz_starts(XZ_ONE)


def test_xz_two_streams_and_padding() -> None:
    raw = xz_bytes(PIECES[:3]) + bytes(8) + xz_bytes(PIECES[3:], check=1) + bytes(4)
    dec = XzBlockDecoder()
    assert _xz_drain(dec, raw) == TEXT and dec.eof


def test_xz_garbage_corruption_and_cuts() -> None:
    with pytest.raises(pparse.UnsupportedFormatException):
        _xz_drain(XzBlockDecoder(), XZ_ONE + b"garbage garbage")
    bad = bytearray(XZ_ONE)
    bad[len(bad) // 2] ^= 0x01
    with pytest.raises(pparse.UnsupportedFormatException):
        _xz_drain(XzBlockDecoder(), bytes(bad))
    for cut in (4, 20, len(XZ_ONE) // 2, len(XZ_ONE) - 20):
        dec = XzBlockDecoder()
        got = _xz_drain(dec, XZ_ONE[:cut])
        assert TEXT.startswith(got) and not dec.eof


def _xz_walked(raw: bytes) -> Any:
    d = _xz_derived(raw)
    assert d._bytes_at(0, len(TEXT) + 1) == TEXT
    return d, d.checkpoint_index()


@pytest.mark.parametrize("check", [1, 4, 10])
def test_xz_restore_at_every_block(check: int) -> None:
    raw = xz_bytes(PIECES, check=check, sizes=check == 4)
    _d, idx = _xz_walked(raw)
    assert [(c.in_bit, c.out) for c in idx.checkpoints] == _xz_starts(raw)
    assert all(not c.window and c.verify for c in idx.checkpoints)
    for cp in idx.checkpoints:
        d = _xz_derived(raw, index=idx)
        assert d._bytes_at(cp.out + 5, 150_000) == TEXT[cp.out + 5 : cp.out + 150_005]
        assert d.stats()["persistent_restores"] == (1 if cp.out else 0) and d.stats()["restore_failures"] == 0


def test_xz_restore_runs_to_the_end_and_skips_the_old_index() -> None:
    _d, idx = _xz_walked(XZ_ONE)
    cp = idx.checkpoints[4]
    d = _xz_derived(XZ_ONE, index=idx)
    assert d._bytes_at(cp.out, len(TEXT)) == TEXT[cp.out :]
    assert d.length == len(TEXT) and d.stats()["decoded"] <= len(TEXT) - cp.out + DerivedData.IN_CHUNK


def test_xz_restore_in_the_second_stream() -> None:
    raw = xz_bytes(PIECES[:3]) + xz_bytes(PIECES[3:], check=1)
    _d, idx = _xz_walked(raw)
    assert len(idx.checkpoints) == 8
    cp = idx.checkpoints[5]
    d = _xz_derived(raw, index=idx)
    assert d._bytes_at(cp.out, len(TEXT)) == TEXT[cp.out :] and d.length == len(TEXT)


def test_xz_changed_source_falls_back() -> None:
    _d, idx = _xz_walked(XZ_ONE)
    cp = idx.checkpoints[5]
    other_pieces = [bytes(reversed(p)) for p in PIECES]
    other = xz_bytes(other_pieces, check=4)
    d = _xz_derived(other, index=idx)
    want = b"".join(other_pieces)
    assert d._bytes_at(cp.out, 1000) == want[cp.out : cp.out + 1000]
    assert d.stats()["restore_failures"] + d.stats()["verify_failures"] >= 1


def test_xz_xml_round_trip_and_audit() -> None:
    root = bytes_extraction(XZ_ONE, "s")
    derived = DerivedData(root.data(), "xz", 0, len(XZ_ONE), None, policy=POLICY)
    pparse.BytesExtraction.child_of(
        root, "out", pparse.Range.open_ended(derived.open()), provenance=pparse.Derived(root, "xz", 0, len(XZ_ONE))
    )
    assert derived._bytes_at(0, len(TEXT) + 1) == TEXT
    text = pparse.save_xml_string(root, inline_buffer_max=len(XZ_ONE) + 10)
    loaded = pparse.load_xml(text.encode())
    out = loaded.children()[0].data()
    assert [(c.in_bit, c.out, c.extra) for c in out.index.checkpoints] == [(c.in_bit, c.out, c.extra) for c in derived.index.checkpoints]
    last = out.index.checkpoints[-1]
    assert out._bytes_at(last.out + 10, 500) == TEXT[last.out + 10 : last.out + 510]
    assert out.stats()["persistent_restores"] == 1 and audit(loaded).ok
    assert pparse.save_xml_string(loaded, inline_buffer_max=len(XZ_ONE) + 10) == text


def test_xz_cut_stream_resumes_from_the_frontier(tmp_path: Path) -> None:
    path = tmp_path / "s.xz"
    for cut in (len(XZ_ONE) // 3, len(XZ_ONE) // 2 + 77, len(XZ_ONE) - 60):
        path.write_bytes(XZ_ONE[:cut])
        data = pparse.FileData(path=str(path))
        root = pparse.BytesExtraction(name="s", reader=pparse.Range(data.open(), data.length))
        derived = DerivedData(data, "xz", 0, None, None, policy=POLICY)
        pparse.BytesExtraction.child_of(
            root, "out", pparse.Range.open_ended(derived.open()), provenance=pparse.Derived(root, "xz", 0, None)
        )
        with pytest.raises(pparse.EndOfDataException):
            derived._bytes_at(0, len(TEXT) + 1)
        state = pparse.save_xml_string(root, fidelity="resume", inline_buffer_max=0)
        assert "<frontier " in state
        path.write_bytes(XZ_ONE)
        out = pparse.load_xml(state.encode(), allow_append=True).children()[0].data()
        frontier = out.index.frontier
        assert frontier is not None and frontier.out > 0
        assert out._bytes_at(frontier.out, len(TEXT)) == TEXT[frontier.out :]


def test_xz_persist_off_uses_the_plain_decoder() -> None:
    d = _xz_derived(XZ_ONE, policy=CheckpointPolicy(persist=False))
    assert not isinstance(d.new_decoder(), XzBlockDecoder)
    assert d._bytes_at(0, len(TEXT) + 1) == TEXT and lzma.decompress(XZ_ONE) == TEXT


# ===== session F review regressions =====

BIG = bz2.compress(_text(3 << 20, 5), 1)


def test_bzip2_corrupt_block_is_corruption_not_truncation() -> None:
    """A corrupt block followed by more blocks (and a cut file) raises corruption, without buffering the rest."""
    starts = [p for p, m in bb.find_magics(BIG) if m == bb.BLOCK_MAGIC]
    bad = bytearray(BIG)
    bad[starts[1] // 8 + 2000] ^= 0x20  # inside block 1's data
    cut = bytes(bad[: len(bad) * 9 // 10])  # and the file is cut: before the fix this read as truncation
    dec = Bzip2BlockDecoder()
    fed = 0
    with pytest.raises(pparse.UnsupportedFormatException):
        for i in range(0, len(cut), 1 << 16):
            fed = i + (1 << 16)
            dec.decompress(cut[i : i + (1 << 16)])
            while not dec.needs_input:
                dec.decompress(b"", 1 << 16)
        dec.end_input()
    assert fed < starts[1] // 8 + 1_000_000, fed  # the bound on a block's size stops the search
    d = _derived(cut)
    with pytest.raises(pparse.UnsupportedFormatException):
        d._bytes_at(0, 1 << 30)


def test_xz_engine_error_in_the_first_restored_block_falls_back() -> None:
    _d, idx = _xz_walked(XZ_ONE)
    cp, nxt = idx.checkpoints[5], idx.checkpoints[6]
    bad = bytearray(XZ_ONE)
    bad[(cp.in_bit + nxt.in_bit) // 16] ^= 0x40  # inside block 5's LZMA2 data, its header intact
    d = _xz_derived(bytes(bad), index=idx)
    with pytest.raises(pparse.UnsupportedFormatException):
        d._bytes_at(cp.out + 10, 200_000)
    assert d.stats()["restore_failures"] == 1  # the restore was dropped, then the earlier decode met the damage


def test_block_checkpoint_without_its_extra_is_rejected_on_load() -> None:
    root, _derived_data = _doc(BZ)
    text = pparse.save_xml_string(root, inline_buffer_max=len(BZ) + 10)
    import re

    broken = re.sub(r' extra="[^"]*"', "", text, count=1)
    with pytest.raises(Exception, match="lacks"):
        pparse.load_xml(broken.encode())


def test_document_budget_keeps_block_checkpoints() -> None:
    from thirdparty.pparse.lib.checkpoints import apply_budget, save_plan

    _root, derived = _doc(BZ)
    plan = save_plan(derived.index, POLICY, "full", len(TEXT))
    n = len(plan.windows)
    apply_budget([plan], 0)
    assert len(plan.windows) == n and n >= 8
