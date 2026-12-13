"""zlib stream helpers (RFC 1950): header check and payload names.

A zlib stream is a 2-byte header (CMF, FLG), an optional 4-byte preset dictionary id when FLG
bit 5 (FDICT) is set, DEFLATE data and a big-endian Adler-32 of the decoded data. CMF holds the
method (low nibble, 8 = DEFLATE) and the window size (CINFO, high nibble, at most 7 = 32 KiB);
``(CMF * 256 + FLG) % 31 == 0``.
"""

from __future__ import annotations

import zlib
from typing import Any, Optional, Tuple

import thirdparty.pparse.lib as pparse

HEADER_LEN = 2
CM_DEFLATE = 8
CINFO_MAX = 7
FDICT = 0x20
EXTENSIONS = (".z", ".zz", ".zlib")
CHUNK = 1 << 20
MIN_CONFIRM = 4096  # sample bytes that must all decode when the stream does not end inside the sample


def looks_like_header(head: bytes) -> bool:
    """Whether ``head`` starts with a valid zlib header (any window size, preset dictionary or not)."""
    if len(head) < HEADER_LEN:
        return False
    cmf, flg = head[0], head[1]
    return cmf & 0x0F == CM_DEFLATE and cmf >> 4 <= CINFO_MAX and (cmf << 8 | flg) % 31 == 0


def needs_dictionary(head: bytes) -> bool:
    """Whether the header sets FDICT (the stream needs a preset dictionary we do not have)."""
    return len(head) >= HEADER_LEN and bool(head[1] & FDICT)


def payload_name(archive_name: str) -> str:
    """Name of the decompressed payload: the archive name without ``.z``/``.zz``/``.zlib``, else ``<name>.out``."""
    base = archive_name.replace("\\", "/").rsplit("/", 1)[-1]
    low = base.lower()
    for ext in EXTENSIONS:
        if low.endswith(ext) and len(base) > len(ext):
            return base[: -len(ext)]
    return (base or "payload") + ".out"


def head_decodes(head: bytes, whole: bool, max_out: int = 1 << 20) -> Optional[bool]:
    """Trial-decode a sample of a zlib stream (identification).

    Args:
        head: The first bytes of the stream.
        whole: Whether ``head`` is the whole file.
        max_out: Output after which decoding stops (and counts as success).

    Returns:
        ``True`` when the stream ends inside ``head`` (Adler-32 verified by zlib), or when ``head``
        is a cut of a larger file at least ``MIN_CONFIRM`` bytes long and all of it decodes;
        ``None`` when it decodes but proves nothing (a short cut, or a whole file whose stream
        does not end); ``False`` on any decoding error.

    Random bytes after a valid header can decode as fixed-Huffman DEFLATE for a while (one
    buffer in 20,000 gave more than 1024 bytes before an error), so the whole sample must decode.
    """
    dec = zlib.decompressobj()
    data = bytes(head)
    produced = 0
    try:
        while data and not dec.eof and produced < max_out:
            produced += len(dec.decompress(data, CHUNK))
            data = dec.unconsumed_tail
    except zlib.error:
        return False
    if dec.eof or produced >= max_out:
        return True
    if not whole and len(head) >= MIN_CONFIRM:
        return True
    return None


def stream_extent(data: Any, offset: int, end: Optional[int]) -> Tuple[int, int]:
    """Find where the zlib stream starting at ``offset`` ends, discarding its output.

    zlib checks the Adler-32 trailer itself.

    Returns:
        ``(stream_length, output_length)``: header, DEFLATE data and trailer; decoded bytes.

    Raises:
        EndOfDataException: If the data ends before the stream does.
        UnsupportedFormatException: If the stream is corrupt (Adler-32 mismatch included).
    """
    from thirdparty.pparse.lib.checkpoints import default_policy

    policy = default_policy()
    limit = policy.ratio_limit("zlib")
    dec = zlib.decompressobj()
    pos = offset
    size = 0
    pending = b""
    while not dec.eof:
        if pending:
            chunk = pending
        else:
            want = CHUNK if end is None else min(CHUNK, end - pos)
            chunk = bytes(data.open(pos).peek(want)) if want > 0 else b""
            if not chunk:
                raise pparse.EndOfDataException("zlib stream ends early", offset=pos)
            pos += len(chunk)
        try:
            out = dec.decompress(chunk, CHUNK)
        except zlib.error as e:
            raise pparse.UnsupportedFormatException(f"corrupt zlib data ({e})", offset=offset) from None
        pending = dec.unconsumed_tail
        size += len(out)
        used = pos - len(pending) - offset
        if limit and size > policy.ratio_grace and size > limit * max(1, used):
            raise pparse.UnsupportedFormatException(f"zlib stream exceeds the {limit}:1 ratio limit (suspected bomb)", offset=offset)
    return pos - len(dec.unused_data) - offset, size
