"""BitShifter / BitShiftReader tests (rollout session A)."""

from __future__ import annotations

import io
import random
import zlib

import pytest

import thirdparty.pparse.lib as pparse
from thirdparty.pparse.lib.bits import BitShiftReader, BitShifter


def _shift_left_lsb(data: bytes, k: int, junk: int = 0) -> bytes:
    """Prepend ``k`` junk bits (LSB-first stream order)."""
    value = (int.from_bytes(data, "little") << k) | junk
    return value.to_bytes(len(data) + 1, "little")


def _drop_ref(data: bytes, skip: int, msb: bool) -> bytes:
    bits = "".join(format(b, "08b")[:: 1 if msb else -1] for b in data)[skip:]
    bits += "0" * (-len(bits) % 8)
    return bytes(int(bits[i : i + 8][:: 1 if msb else -1], 2) for i in range(0, len(bits), 8))


@pytest.mark.parametrize("msb", [False, True])
@pytest.mark.parametrize("skip", [0, 1, 3, 7, 8, 13, 24])
def test_matches_bit_by_bit_reference(skip: int, msb: bool) -> None:
    rng = random.Random(skip)
    data = bytes(rng.randrange(256) for _ in range(40))
    expected = _drop_ref(data, skip, msb)
    for chunk in (1, 3, 7, 40):
        sh = BitShifter(skip, msb)
        out = b"".join(sh.feed(data[i : i + chunk]) for i in range(0, len(data), chunk)) + sh.feed(b"", final=True)
        # the reference pads the last byte to a whole byte; so does final
        assert out[: len(expected)] == expected, (skip, msb, chunk)


@pytest.mark.parametrize("k", range(8))
def test_midstream_deflate_restore(k: int) -> None:
    rng = random.Random(7)
    text = bytes(rng.choice(b"abcdef ") for _ in range(20000))
    comp = zlib.compressobj(wbits=-15)
    raw = comp.compress(text) + comp.flush()
    # a stream that starts k bits into the data, preceded by junk bits
    bitwise = _shift_left_lsb(raw, k, junk=(1 << k) - 1)
    src = pparse.BytesIoData(io.BytesIO(bitwise))
    shifted = BitShiftReader(src, k).read_all()
    assert zlib.decompressobj(-15).decompress(shifted) == text


def test_reader_respects_end_and_chunk_size() -> None:
    data = bytes(range(100))
    src = pparse.BytesIoData(io.BytesIO(data))
    r = BitShiftReader(src, 8 * 10 + 4, end=60)
    out = b""
    while True:
        part = r.read(7)
        if not part:
            break
        out += part
    assert out[: 49] == BitShiftReader(src, 8 * 10 + 4, end=60).read_all()[:49]
    assert len(out) == 50


def test_negative_skip_rejected() -> None:
    with pytest.raises(ValueError):
        BitShifter(-1)
