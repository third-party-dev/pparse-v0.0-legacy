"""``tokenizer.model``: a small SentencePiece model (standard library only, deterministic)."""

import struct
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(Path(__file__).resolve().parent))
from snappy import varint  # noqa: E402


def field(number, value):
    if isinstance(value, float):
        return varint(number << 3 | 5) + struct.pack("<f", value)
    if isinstance(value, int):
        return varint(number << 3) + varint(value)
    value = value.encode() if isinstance(value, str) else value
    return varint(number << 3 | 2) + varint(len(value)) + value


PIECES = [("<unk>", 0.0, 2), ("<s>", 0.0, 3), ("</s>", 0.0, 3), ("\u2581the", -3.25, 1), ("e", -4.5, 1)]


def model():
    out = b"".join(field(1, field(1, text) + field(2, score) + (field(3, kind) if kind != 1 else b"")) for text, score, kind in PIECES)
    out += field(2, field(1, "corpus.txt") + field(3, 1) + field(4, len(PIECES)))
    trie = bytes(range(256)) * 4
    return out + field(3, field(1, "nmt_nfkc") + field(2, struct.pack("<I", len(trie)) + trie + b"a\0") + field(3, 1))


if __name__ == "__main__":
    (ROOT / "tokenizer.model").write_bytes(model())
