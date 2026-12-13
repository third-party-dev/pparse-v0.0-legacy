"""DEFLATE boundary walker tests (PLAN-checkpoints-2-deflate, phase 2a)."""

from __future__ import annotations

import random
import time
import zlib
from typing import List, Optional, Tuple

import pytest

import thirdparty.pparse.lib as pparse
from thirdparty.pparse.codecs.deflate.walk import WINDOW, Boundary, DeflateWalker, RestoreShifter

STRATEGIES = {
    "default": zlib.Z_DEFAULT_STRATEGY,
    "filtered": zlib.Z_FILTERED,
    "huffman": zlib.Z_HUFFMAN_ONLY,
    "rle": zlib.Z_RLE,
    "fixed": zlib.Z_FIXED,
}


def _text(n: int, seed: int = 1, kind: str = "text") -> bytes:
    rng = random.Random(seed)
    if kind == "random":
        return bytes(rng.randrange(256) for _ in range(n))
    if kind == "repeat":
        unit = bytes(rng.randrange(256) for _ in range(37))
        return (unit * (n // 37 + 1))[:n]
    words = [bytes(rng.choice(b"abcdefghij") for _ in range(rng.randint(2, 9))) for _ in range(200)]
    out = bytearray()
    while len(out) < n:
        out += rng.choice(words) + b" "
    return bytes(out[:n])


def _deflate(data: bytes, level: int = 6, strategy: int = zlib.Z_DEFAULT_STRATEGY, flush: Optional[int] = None) -> bytes:
    c = zlib.compressobj(level, zlib.DEFLATED, -15, 9, strategy)
    if flush is None:
        return c.compress(data) + c.flush()
    out = b""
    for i in range(0, len(data), 3000):
        out += c.compress(data[i : i + 3000]) + c.flush(flush)
    return out + c.flush()


def _walk(raw: bytes, chunk: Optional[int] = None) -> Tuple[DeflateWalker, List[Boundary]]:
    w = DeflateWalker()
    found: List[Boundary] = []
    if chunk is None:
        found += w.feed(raw)
    else:
        for i in range(0, len(raw), chunk):
            found += w.feed(raw[i : i + chunk])
    return w, found


CASES = [
    (level, name, kind)
    for level in (0, 1, 6, 9)
    for name in STRATEGIES
    for kind in ("text", "random", "repeat")
]


@pytest.mark.parametrize("level,strategy,kind", CASES)
def test_walk_matches_stream(level: int, strategy: str, kind: str) -> None:
    text = _text(40000, kind=kind)
    raw = _deflate(text, level, STRATEGIES[strategy])
    w, found = _walk(raw)
    assert w.done and w.out == len(text)
    assert (w.in_bit + 7) // 8 == len(raw)
    assert found[0] == Boundary(0, 0) and found[-1] == Boundary(w.in_bit, len(text))
    assert [b.out for b in found] == sorted(b.out for b in found)
    assert [b.in_bit for b in found] == sorted(b.in_bit for b in found)


@pytest.mark.parametrize("flush", [zlib.Z_SYNC_FLUSH, zlib.Z_FULL_FLUSH])
def test_flush_points_give_many_blocks(flush: int) -> None:
    text = _text(30000)
    raw = _deflate(text, 6, flush=flush)
    w, found = _walk(raw)
    assert w.done and w.out == len(text) and len(found) > 10


@pytest.mark.parametrize("chunk", [1, 3, 64, 4096])
def test_chunked_feed_gives_same_boundaries(chunk: int) -> None:
    text = _text(6000 if chunk == 1 else 30000)
    raw = _deflate(text, 6, flush=zlib.Z_SYNC_FLUSH)
    _, whole = _walk(raw)
    _, chunked = _walk(raw, chunk)
    assert chunked == whole


@pytest.mark.parametrize("strategy", ["default", "fixed", "rle"])
def test_restore_from_every_boundary(strategy: str) -> None:
    """Resume at each block start with the 32 KiB window: output equals the rest (also the zdict spike)."""
    text = _text(70000)
    raw = _deflate(text, 6, STRATEGIES[strategy], flush=zlib.Z_SYNC_FLUSH)
    w, found = _walk(raw)
    assert w.done and len(found) > 5
    for b in found[:-1]:
        window = text[max(0, b.out - WINDOW) : b.out]
        shifted = RestoreShifter(b.in_bit).feed(raw[b.in_bit // 8 :], final=True)
        dec = zlib.decompressobj(-15, zdict=window) if window else zlib.decompressobj(-15)
        assert dec.decompress(shifted) == text[b.out :], b


def test_walker_resumed_midstream_with_history_agrees() -> None:
    text = _text(60000)
    raw = _deflate(text, 6, flush=zlib.Z_SYNC_FLUSH)
    _, found = _walk(raw)
    mid = found[len(found) // 2]
    w = DeflateWalker(mid.in_bit, mid.out)
    rest = w.feed(raw[mid.in_bit // 8 :])
    assert w.done and w.out == len(text) and rest == [b for b in found if b.in_bit > mid.in_bit]


@pytest.mark.parametrize("seed", range(3))
def test_state_save_and_resume_at_every_cut(seed: int) -> None:
    text = _text(9000, seed)
    raw = _deflate(text, 6 if seed else 9, STRATEGIES["default"], flush=zlib.Z_SYNC_FLUSH if seed else None)
    _, full = _walk(raw)
    for cut in range(0, len(raw), max(1, len(raw) // 60)):
        w = DeflateWalker()
        first = w.feed(raw[:cut])
        st = w.state()
        w2 = DeflateWalker.from_state(st)
        second = w2.feed(raw[st["in_bit"] // 8 :])
        assert w2.done and first + second == full, cut


def test_truncated_input_never_raises_and_never_finishes() -> None:
    text = _text(8000)
    raw = _deflate(text)
    for cut in range(len(raw)):
        w = DeflateWalker()
        w.feed(raw[:cut])
        assert not w.done


def test_distance_too_far_back_is_rejected() -> None:
    # A stream that starts with a back-reference into a preset dictionary.
    c = zlib.compressobj(9, zlib.DEFLATED, -15, 9, zlib.Z_FIXED, b"abcabc")
    raw = c.compress(b"abcabc") + c.flush()
    with pytest.raises(pparse.UnsupportedFormatException):
        DeflateWalker().feed(raw)  # no history: the reference reaches before the start
    ok = DeflateWalker(history=6)
    ok.feed(raw)
    assert ok.done and ok.out == 6


@pytest.mark.parametrize("seed", range(40))
def test_bit_flips_never_hang_or_crash(seed: int) -> None:
    rng = random.Random(seed)
    raw = bytearray(_deflate(_text(5000, seed), 6))
    for _ in range(rng.randint(1, 4)):
        raw[rng.randrange(len(raw))] ^= 1 << rng.randrange(8)
    w = DeflateWalker()
    try:
        w.feed(bytes(raw))
    except pparse.UnsupportedFormatException:
        pass


def test_invalid_block_type_and_stored_length() -> None:
    with pytest.raises(pparse.UnsupportedFormatException):
        DeflateWalker().feed(b"\x07" + b"\0" * 8)  # BFINAL=1, BTYPE=3
    with pytest.raises(pparse.UnsupportedFormatException):
        DeflateWalker().feed(b"\x01\x05\x00\x00\x00hello")  # stored, LEN != ~NLEN


def test_throughput() -> None:
    """Records walker speed (the number is quoted in PLAN-checkpoints-2-deflate §2)."""
    text = _text(4_000_000, kind="text")
    raw = _deflate(text, 6)
    t = time.perf_counter()
    w, _ = _walk(raw, 1 << 20)
    dt = time.perf_counter() - t
    assert w.done and w.out == len(text)
    print(f"\nwalker: {len(raw) / dt / 1e6:.2f} MB/s compressed in, {len(text) / dt / 1e6:.2f} MB/s out")
    assert len(raw) / dt > 0.2e6  # sanity floor only


# ----- session B review fixes -----


def _bits_to_bytes(bits: str) -> bytes:
    """Pack a string of '0'/'1' (in stream order, LSB-first per byte) into bytes."""
    bits += "0" * (-len(bits) % 8)
    return bytes(int(bits[i : i + 8][::-1], 2) for i in range(0, len(bits), 8))


def _lsb(value: int, n: int) -> str:
    return format(value, f"0{n}b")[::-1]


def _single_code_block(lit_symbol: int) -> bytes:
    """A final dynamic block whose only literal/length code (1 bit) is ``lit_symbol``.

    HLIT=257, HDIST=1, HCLEN=18 entries; code-length codes: 1 -> length 1 and
    0 -> length 1 (the only two lengths used), so each code length costs one bit.
    """
    order = (16, 17, 18, 0, 8, 7, 9, 6, 10, 5, 11, 4, 12, 3, 13, 2, 14, 1, 15)
    clen = {0: 1, 1: 1}
    bits = "1" + _lsb(2, 2) + _lsb(0, 5) + _lsb(0, 5) + _lsb(14, 4)
    bits += "".join(_lsb(clen.get(sym, 0), 3) for sym in order[:18])
    # canonical codes: symbol 0 -> "0", symbol 1 -> "1"
    lengths = [1 if i == lit_symbol else 0 for i in range(257)] + [0]
    bits += "".join("1" if n else "0" for n in lengths)
    bits += "0"  # the one end-of-block (or other) symbol
    return _bits_to_bytes(bits)


def test_end_of_block_only_block_matches_zlib() -> None:
    """zlib accepts an incomplete literal code whose longest code is 1 bit (review finding)."""
    raw = _single_code_block(256)
    dec = zlib.decompressobj(-15)
    assert dec.decompress(raw) == b"" and dec.eof
    w = DeflateWalker()
    w.feed(raw)
    assert w.done and w.out == 0


def test_missing_end_of_block_code_is_rejected() -> None:
    raw = _single_code_block(65)
    with pytest.raises(zlib.error):
        zlib.decompressobj(-15).decompress(raw)
    with pytest.raises(pparse.UnsupportedFormatException):
        DeflateWalker().feed(raw)


def test_feed_after_done_keeps_nothing() -> None:
    w, _ = _walk(_deflate(_text(10_000)))
    assert w.done
    assert w.feed(b"\0" * 100_000) == [] and len(w._buf) < 8
