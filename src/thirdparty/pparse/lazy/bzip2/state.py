"""bzip2 parser states (PLAN-bzip2 §7).

Root: ``Start`` creates stream 0, ``Payload`` the decoded payload (a child extraction). Each stream
has a lazily loaded ``blocks`` node: ``BlockScan`` finds the block magics bit by bit (C-speed
``bytes.find``), records every block's bit offset and CRC, then the end-of-stream record, and
chains to the next stream (or the trailing bytes). Blocks are never decoded while scanning.
"""

from __future__ import annotations

import logging
from typing import Optional

import thirdparty.pparse.lib as pparse
from thirdparty.pparse.lazy.bzip2 import meta
from thirdparty.pparse.lib.derive import SourceWindow, derive_payload
from thirdparty.pparse.lib.node import UNLOADED_VALUE

log = logging.getLogger(__name__)

WINDOW = 1 << 20
BLOCK_HEADER_BITS = meta.MAGIC_BITS + meta.CRC_BITS + 1 + 24  # magic, crc, randomised, origPtr
EOS_BITS = meta.MAGIC_BITS + meta.CRC_BITS


class Bzip2ParsingState(pparse.State):
    """Base class of bzip2 parser states."""


class Bzip2ParsingComplete(Bzip2ParsingState, pparse.CompleteState):
    """Terminal state: the node is complete."""


class Bzip2ParsingStart(Bzip2ParsingState):
    def parse_data(self, node: pparse.Node) -> int:
        ctx = node.ctx()
        first = ctx.parser().new_node(node, value={"index": 0}, state=Bzip2ParsingStreamHeader, queue=True)
        node._value.update({"streams": [first], "payload_name": None})
        ctx._next_state(Bzip2ParsingPayload)
        return pparse.AGAIN


class Bzip2ParsingPayload(Bzip2ParsingState):
    def parse_data(self, node: pparse.Node) -> int:
        ctx = node.ctx()
        name = meta.payload_name(ctx.parser().source().name())
        derive_payload(ctx.parser().source(), name, "bzip2")
        node._value["payload_name"] = name
        ctx._next_state(Bzip2ParsingComplete)
        return pparse.AGAIN


class Bzip2ParsingStreamHeader(Bzip2ParsingState):
    def parse_data(self, node: pparse.Node) -> int:
        ctx = node.ctx()
        head = ctx.peek_exact(meta.HEADER_LEN, "bzip2 stream header")
        if head[:3] != b"BZh" or not 0x31 <= head[3] <= 0x39:
            raise pparse.UnsupportedFormatException(f"bad bzip2 header {bytes(head)!r}", offset=node.tell())
        ctx.skip(meta.HEADER_LEN)
        node._value.update(
            {
                "offset": node.tell(),
                "level": head[3] - 0x30,
                "blocks": ctx.parser().new_node(node, state=Bzip2ParsingBlockScan),
                "eos": None,
                "next": None,
                "trailing_bytes": None,
                "trailing_kind": None,
            }
        )
        ctx.finish(node)
        ctx._next_state(Bzip2ParsingComplete)
        return pparse.ASCEND


class Bzip2ParsingBlockScan(Bzip2ParsingState):
    """Find every block and the end-of-stream record; resumable at ``scan_bit``."""

    XML_FIELDS = ("scan_bit",)


    def __init__(self) -> None:
        self.scan_bit: Optional[int] = None


    def parse_data(self, node: pparse.Node) -> int:
        ctx = node.ctx()
        stream = ctx.parent()._value
        if node._value is UNLOADED_VALUE:
            node._value = []
        blocks = node._value
        if self.scan_bit is None:
            self.scan_bit = (stream["offset"] + meta.HEADER_LEN) * 8
        win = SourceWindow(ctx.parser().source())
        if stream["eos"] is not None:
            return self._end_of_stream(node, stream, (self.scan_bit + 7) // 8, win)  # resumed after the record
        while True:
            base = self.scan_bit // 8
            buf = win.read(base, WINDOW)
            full = len(buf) == WINDOW
            progress = None
            for pos, magic in meta.find_magics(buf, self.scan_bit - base * 8):
                abs_pos = base * 8 + pos
                need = BLOCK_HEADER_BITS if magic == meta.BLOCK_MAGIC else EOS_BITS
                if pos + need > len(buf) * 8:
                    progress = abs_pos  # not enough bits after the magic in this window
                    break
                self._close_previous(blocks, abs_pos)
                if magic == meta.EOS_MAGIC:
                    crc = meta.bits(buf, pos + meta.MAGIC_BITS, meta.CRC_BITS)
                    stream["eos"] = {"bit_offset": abs_pos, "combined_crc": crc, "crc_ok": None}
                    self.scan_bit = abs_pos + EOS_BITS
                    return self._end_of_stream(node, stream, (self.scan_bit + 7) // 8, win)
                blocks.append(
                    {
                        "index": len(blocks),
                        "bit_offset": abs_pos,
                        "bit_length": None,
                        "crc": meta.bits(buf, pos + meta.MAGIC_BITS, meta.CRC_BITS),
                        "randomised": bool(meta.bits(buf, pos + meta.MAGIC_BITS + meta.CRC_BITS, 1)),
                        "out_offset": None,
                        "out_length": None,
                        "status": "partial",
                    }
                )
                self.scan_bit = abs_pos + meta.MAGIC_BITS
            if progress is not None:
                if not full:
                    raise ctx.not_enough(need // 8 + 1, len(buf) - progress // 8 + base, "bzip2 block header")
                self.scan_bit = progress
                continue
            if not full:
                self.scan_bit = max(self.scan_bit, base * 8 + max(0, len(buf) - 6) * 8)
                raise ctx.not_enough(1, 0, "bzip2 block or end-of-stream magic")
            self.scan_bit = base * 8 + (len(buf) - 6) * 8  # keep a 6-byte overlap for a magic across windows


    @staticmethod
    def _close_previous(blocks: list, at_bit: int) -> None:
        if blocks and blocks[-1]["bit_length"] is None:
            blocks[-1]["bit_length"] = at_bit - blocks[-1]["bit_offset"]
            blocks[-1]["status"] = "complete"


    def _end_of_stream(self, node: pparse.Node, stream: dict, end_byte: int, win: SourceWindow) -> int:
        ctx = node.ctx()
        head = win.read(end_byte, meta.HEADER_LEN)
        if head[:3] == b"BZh" and len(head) == meta.HEADER_LEN and 0x31 <= head[3] <= 0x39:
            ctx.seek(end_byte)
            stream["next"] = ctx.parser().new_node(node, value={"index": stream["index"] + 1}, state=Bzip2ParsingStreamHeader, queue=True)
        elif len(head) < meta.HEADER_LEN and b"BZh".startswith(head[:3]) and (head or not win.ends_at(end_byte)):
            # A cut next stream header, or nothing yet where more may come: not the end.
            raise ctx.not_enough(meta.HEADER_LEN, len(head), "bzip2 stream header or end of data")
        else:
            remaining = win.remaining(end_byte)
            sample = win.read(end_byte, min(remaining if remaining is not None else 4096, 1 << 20))
            stream["trailing_bytes"] = remaining if remaining is not None else len(sample)
            if stream["trailing_bytes"]:
                stream["trailing_kind"] = "zero" if not sample.strip(b"\0") else "garbage"
        ctx._next_state(Bzip2ParsingComplete)
        return pparse.AGAIN
