"""Streaming decoder of LZ4 frames (pure Python).

Written from the LZ4 frame format description
(https://github.com/lz4/lz4/blob/dev/doc/lz4_Frame_format.md). A frame is:

- magic ``04 22 4D 18`` (u32 LE ``0x184D2204``);
- the frame descriptor: FLG (bits 7-6 version, must be ``01``; bit 5 block independence;
  bit 4 block checksum; bit 3 content size; bit 2 content checksum; bit 1 reserved, 0;
  bit 0 dictionary id), BD (bit 7 reserved; bits 6-4 block maximum size id 4-7 = 64 KiB,
  256 KiB, 1 MiB, 4 MiB; bits 3-0 reserved), an optional u64 LE content size, an optional u32
  LE dictionary id, and a header checksum byte (``(xxh32(descriptor) >> 8) & 0xFF``, the
  descriptor being FLG up to the last optional field);
- blocks: a u32 LE size (high bit set: the block is stored uncompressed), the data, and an
  optional u32 xxh32 of the data as stored; a size of 0 is the end mark;
- an optional u32 xxh32 of the frame's whole decoded content.

Frames may be concatenated, and skippable frames (magic ``0x184D2A50``-``0x184D2A5F``, u32 LE
size, then that many bytes) may sit between them. The legacy frame format (magic
``0x184C2102``) and frames that need an external dictionary are reported as unsupported.

The decoder keeps the zlib ``decompressobj`` interface that ``DerivedData`` uses
(``decompress(data, max_length)``, ``unconsumed_tail``, ``eof``, ``needs_input``, ``copy()``,
see ``lib/codecs.py``). It buffers input internally until a whole unit (header, block with
its checksum) is present, so ``unconsumed_tail`` is always empty; at most one block (4 MiB plus
8 bytes) and the last input chunk are buffered. All buffers are immutable ``bytes``, so
``copy()`` shares them.
"""

from __future__ import annotations

import struct
from typing import List, Optional

from thirdparty.pparse.lib.exceptions import UnsupportedFormatException

from .block import decode_block
from .xxh32 import Xxh32, xxh32

MAGIC = 0x184D2204
MAGIC_BYTES = b"\x04\x22\x4d\x18"
LEGACY_MAGIC = 0x184C2102
SKIPPABLE_MIN = 0x184D2A50
SKIPPABLE_MAX = 0x184D2A5F
BLOCK_MAX = {4: 64 << 10, 5: 256 << 10, 6: 1 << 20, 7: 4 << 20}
WINDOW = 64 << 10  # matches reach back at most 65,535 bytes

# Flag bits of FLG.
FLG_VERSION_SHIFT = 6
FLG_INDEPENDENT = 0x20
FLG_BLOCK_CHECKSUM = 0x10
FLG_CONTENT_SIZE = 0x08
FLG_CONTENT_CHECKSUM = 0x04
FLG_RESERVED = 0x02
FLG_DICT_ID = 0x01
BD_RESERVED = 0x8F

_MAGIC, _SKIP, _DESCRIPTOR, _BLOCK, _CHECKSUM = "magic", "skip", "descriptor", "block", "checksum"


def _bad(why: str) -> UnsupportedFormatException:
    return UnsupportedFormatException(f"corrupt lz4 data ({why})")


class Lz4FrameDecoder:
    """Streaming decoder of one or more concatenated LZ4 frames (see the module docstring)."""


    def __init__(self) -> None:
        self._in = b""  # buffered input; ``_pos`` is the next unread byte
        self._pos = 0
        self._out = b""  # decoded output not returned yet (``max_length``)
        self._state = _MAGIC
        self._stalled = True  # the last step stopped for lack of input
        self._frames = 0  # finished frames, skippable ones included
        self._skip_left = 0
        self._flg = 0
        self._block_max = 0
        self._content_size: Optional[int] = None
        self._window = b""
        self._hash: Optional[Xxh32] = None
        self._frame_out = 0
        self.unconsumed_tail = b""
        self.unused_data = b""


    # ----- the zlib-like interface -----
    @property
    def eof(self) -> bool:
        """Whether the input so far ends exactly between frames (after at least one)."""
        return self._frames > 0 and self._state == _MAGIC and self._pos == len(self._in) and not self._out


    @property
    def needs_input(self) -> bool:
        return not self._out and self._stalled


    def copy(self) -> Lz4FrameDecoder:
        other = Lz4FrameDecoder.__new__(Lz4FrameDecoder)
        other.__dict__.update(self.__dict__)
        if self._hash is not None:
            other._hash = self._hash.copy()
        return other


    def decompress(self, data: bytes, max_length: int = 0) -> bytes:
        if data:
            self._in = self._in[self._pos :] + bytes(data)
            self._pos = 0
        parts: List[bytes] = []
        produced = 0
        while True:
            if self._out:
                room = max_length - produced if max_length else len(self._out)
                take, self._out = self._out[:room], self._out[room:]
                parts.append(take)
                produced += len(take)
                if max_length and produced >= max_length:
                    self._stalled = False
                    break
            if not self._step():
                self._stalled = True
                break
        return b"".join(parts)


    # ----- parsing, one unit per step -----
    def _avail(self) -> int:
        return len(self._in) - self._pos


    def _step(self) -> bool:
        """Parse one unit if it is all buffered; ``False`` when more input is needed."""
        if self._state == _MAGIC:
            return self._magic()
        if self._state == _SKIP:
            return self._skip()
        if self._state == _DESCRIPTOR:
            return self._descriptor()
        if self._state == _BLOCK:
            return self._block()
        return self._content_checksum()


    def _magic(self) -> bool:
        if self._avail() < 4:
            return False
        (magic,) = struct.unpack_from("<I", self._in, self._pos)
        if magic == MAGIC:
            self._pos += 4
            self._state = _DESCRIPTOR
            return True
        if SKIPPABLE_MIN <= magic <= SKIPPABLE_MAX:
            if self._avail() < 8:
                return False
            (self._skip_left,) = struct.unpack_from("<I", self._in, self._pos + 4)
            self._pos += 8
            self._state = _SKIP
            return True
        if magic == LEGACY_MAGIC:
            raise UnsupportedFormatException("lz4 legacy frame format is not supported")
        if self._frames:
            raise UnsupportedFormatException("data after lz4 frame")
        raise UnsupportedFormatException("not an lz4 frame (bad magic)")


    def _skip(self) -> bool:
        n = min(self._avail(), self._skip_left)
        self._pos += n
        self._skip_left -= n
        if self._skip_left:
            return n > 0
        self._frames += 1
        self._state = _MAGIC
        return True


    def _descriptor(self) -> bool:
        if self._avail() < 2:
            return False
        p = self._pos
        flg, bd = self._in[p], self._in[p + 1]
        size = 2 + (8 if flg & FLG_CONTENT_SIZE else 0) + (4 if flg & FLG_DICT_ID else 0)
        if self._avail() < size + 1:
            return False
        if flg >> FLG_VERSION_SHIFT != 1:
            raise _bad(f"frame version {flg >> FLG_VERSION_SHIFT}, expected 1")
        if flg & FLG_RESERVED or bd & BD_RESERVED:
            raise _bad("reserved descriptor bits are set")
        bsid = (bd >> 4) & 7
        if bsid not in BLOCK_MAX:
            raise _bad(f"block maximum size id {bsid}")
        desc = self._in[p : p + size]
        if (xxh32(desc) >> 8) & 0xFF != self._in[p + size]:
            raise _bad("frame header checksum mismatch")
        q = 2
        self._content_size = None
        if flg & FLG_CONTENT_SIZE:
            (self._content_size,) = struct.unpack_from("<Q", desc, q)
            q += 8
        if flg & FLG_DICT_ID:
            (dict_id,) = struct.unpack_from("<I", desc, q)
            raise UnsupportedFormatException(f"lz4 frame needs dictionary {dict_id:#x}, which is not available")
        self._flg = flg
        self._block_max = BLOCK_MAX[bsid]
        self._window = b""
        self._hash = Xxh32() if flg & FLG_CONTENT_CHECKSUM else None
        self._frame_out = 0
        self._pos = p + size + 1
        self._state = _BLOCK
        return True


    def _block(self) -> bool:
        if self._avail() < 4:
            return False
        p = self._pos
        (value,) = struct.unpack_from("<I", self._in, p)
        if value == 0:  # end mark
            self._pos = p + 4
            if self._hash is not None:
                self._state = _CHECKSUM
            else:
                self._end_frame()
            return True
        stored = bool(value & 0x80000000)
        size = value & 0x7FFFFFFF
        if size > self._block_max:
            raise _bad(f"block of {size} bytes exceeds the frame's maximum of {self._block_max}")
        checked = bool(self._flg & FLG_BLOCK_CHECKSUM)
        need = 4 + size + (4 if checked else 0)
        if self._avail() < need:
            return False
        raw = self._in[p + 4 : p + 4 + size]
        if checked:
            (want,) = struct.unpack_from("<I", self._in, p + 4 + size)
            if xxh32(raw) != want:
                raise _bad("block checksum mismatch")
        if stored:
            out = raw
        else:
            linked = not self._flg & FLG_INDEPENDENT
            out = decode_block(raw, self._window if linked else b"", self._block_max)
        if self._content_size is not None and self._frame_out + len(out) > self._content_size:
            raise _bad(f"frame decodes to more than its content size {self._content_size}")
        self._pos = p + need
        if self._hash is not None:
            self._hash.update(out)
        self._frame_out += len(out)
        if not self._flg & FLG_INDEPENDENT:
            self._window = (self._window + out)[-WINDOW:]
        self._out += out
        return True


    def _content_checksum(self) -> bool:
        if self._avail() < 4:
            return False
        (want,) = struct.unpack_from("<I", self._in, self._pos)
        assert self._hash is not None
        if self._hash.digest() != want:
            raise _bad("content checksum mismatch")
        self._pos += 4
        self._end_frame()
        return True


    def _end_frame(self) -> None:
        if self._content_size is not None and self._frame_out != self._content_size:
            raise _bad(f"frame decoded to {self._frame_out} bytes, its content size says {self._content_size}")
        self._frames += 1
        self._state = _MAGIC
        self._window = b""
        self._hash = None
        if self._pos == len(self._in):
            self._in, self._pos = b"", 0
