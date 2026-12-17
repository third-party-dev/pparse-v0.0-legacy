"""Synthetic SentencePiece ``.model`` files for the unit tests (FORMAT-sentencepiece.md)."""

from __future__ import annotations

import struct
from typing import Optional, Sequence, Tuple

from fixtures_paddle import varint


def field(number: int, payload) -> bytes:
    """One protobuf field: ints as varints, floats as fixed32, str/bytes length-delimited."""
    if isinstance(payload, float):
        return varint(number << 3 | 5) + struct.pack("<f", payload)
    if isinstance(payload, int):
        return varint(number << 3) + varint(payload & ((1 << 64) - 1))
    if isinstance(payload, str):
        payload = payload.encode()
    return varint(number << 3 | 2) + varint(len(payload)) + payload


def piece(text: str, score: Optional[float] = 0.0, kind: Optional[int] = None) -> bytes:
    """``ModelProto.SentencePiece``; ``score``/``kind`` ``None`` are left out (older writers omit them)."""
    return field(1, text) + (field(2, score) if score is not None else b"") + (field(3, kind) if kind else b"")


def charsmap(trie_units: int = 256, pool: bytes = b"a\x00") -> bytes:
    """``precompiled_charsmap``: u32 trie size (a multiple of 1024), the trie, then a NUL-terminated pool."""
    trie = trie_units * 4
    assert trie % 1024 == 0
    return struct.pack("<I", trie) + bytes(range(256)) * (trie // 256) + pool


DEFAULT_PIECES: Sequence[Tuple[str, Optional[float], Optional[int]]] = (
    ("<unk>", 0.0, 2), ("<s>", 0.0, 3), ("</s>", 0.0, 3), ("▁the", -3.25, None), ("e", -4.5, None),
)  # fmt: skip


def model(pieces=DEFAULT_PIECES, vocab_size: Optional[int] = None, model_type: int = 1, cmap: Optional[bytes] = None,
          extra_top: bytes = b"", trainer_extra: bytes = b"", normalizer: bool = True) -> bytes:  # fmt: skip
    """A ``ModelProto``: pieces, ``trainer_spec``, ``normalizer_spec`` (writer order), then ``extra_top``."""
    out = b"".join(field(1, piece(*p)) for p in pieces)
    out += field(2, field(1, "corpus.txt") + field(3, model_type) + field(4, vocab_size or len(pieces)) + trainer_extra)
    if normalizer:
        out += field(3, field(1, "nmt_nfkc") + field(2, charsmap() if cmap is None else cmap) + field(3, 1) + field(4, 1))
    return out + extra_top
