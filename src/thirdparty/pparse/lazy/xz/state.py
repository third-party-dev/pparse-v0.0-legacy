"""xz / lzma-alone parser states (PLAN-xz §7).

Every format is read from start to finish (a truncated file yields what it can): the layout
comes from a **front walk** of block headers, with the LZMA2 chunk headers giving a block's end
(and sizes) when its header carries none. The index and footer, when present, only verify the
walk. Blocks are never decoded while walking.
"""

from __future__ import annotations

import logging
from typing import Any, Dict, Optional

import thirdparty.pparse.lib as pparse
from thirdparty.pparse.lazy.xz import meta
from thirdparty.pparse.lib.derive import SourceWindow, derive_payload
from thirdparty.pparse.lib.node import UNLOADED_VALUE

log = logging.getLogger(__name__)

WINDOW = 1 << 16


class XzParsingState(pparse.State):
    """Base class of xz parser states."""


class XzParsingComplete(XzParsingState, pparse.CompleteState):
    """Terminal state: the node is complete."""


class XzParsingStart(XzParsingState):
    """Detect xz versus legacy ``.lzma`` and begin."""


    def parse_data(self, node: pparse.Node) -> int:
        ctx = node.ctx()
        head = ctx.peek_exact(6, "xz or lzma header")
        root = node._value
        root.update({"format": None, "streams": [], "payload_name": None, "layout_source": "walk"})
        if head == meta.MAGIC:
            root["format"] = "xz"
            first = ctx.parser().new_node(node, value={"number": 0}, state=XzParsingStreamHeader, queue=True)
            root["streams"].append(first)
            ctx._next_state(XzParsingPayload)
        else:
            ctx._next_state(XzParsingAloneHeader)
        return pparse.AGAIN


class XzParsingAloneHeader(XzParsingState):
    def parse_data(self, node: pparse.Node) -> int:
        ctx = node.ctx()
        raw = ctx.peek_exact(13, "lzma header")
        header = meta.alone_header(raw)
        if header is None:
            raise pparse.UnsupportedFormatException("not an xz or lzma file", offset=node.tell())
        ctx.skip(13)
        node._value.update({"format": "lzma-alone", **header})
        # Loaded on demand: the lzma-alone codec stops at the stream's end silently, so what follows
        # would otherwise be unaccounted for (TASK-18.14).
        node._value["stream_end"] = ctx.parser().new_node(node, state=XzParsingAloneEnd)
        ctx._next_state(XzParsingPayload)
        return pparse.AGAIN


class XzParsingAloneEnd(XzParsingState):
    """Find where the LZMA_Alone stream ends and record the bytes after it (loaded on demand)."""


    def parse_data(self, node: pparse.Node) -> int:
        ctx = node.ctx()
        if node._value is UNLOADED_VALUE:
            node._value = {}
        win = SourceWindow(ctx.parser().source())
        stream_length, out_length = meta.alone_extent(win.data, win.start, win.end())
        at = win.start + stream_length
        remaining = win.remaining(at)
        sample = win.read(at, min(remaining if remaining is not None else 4096, 1 << 20))
        trailing = remaining if remaining is not None else len(sample)
        node._value.update(
            {
                "stream_length": stream_length,
                "payload_length": out_length,
                "trailing_bytes": trailing,
                "trailing_kind": None if not trailing else ("zero" if not sample.strip(b"\0") else "garbage"),
            }
        )
        ctx.seek(at)
        ctx._next_state(XzParsingComplete)
        return pparse.AGAIN


class XzParsingPayload(XzParsingState):
    def parse_data(self, node: pparse.Node) -> int:
        ctx = node.ctx()
        root = node._value
        name = meta.payload_name(ctx.parser().source().name())
        derive_payload(ctx.parser().source(), name, "xz" if root["format"] == "xz" else "lzma-alone")
        root["payload_name"] = name
        ctx._next_state(XzParsingComplete)
        return pparse.AGAIN


class XzParsingStreamHeader(XzParsingState):
    def parse_data(self, node: pparse.Node) -> int:
        ctx = node.ctx()
        raw = ctx.peek_exact(meta.STREAM_HEADER_LEN, "xz stream header")
        info = meta.parse_stream_header(raw)
        ctx.skip(meta.STREAM_HEADER_LEN)
        node._value.update(
            {
                "offset": node.tell(),
                "check_type": info["check_type"],
                "check": meta.CHECK_NAMES.get(info["check_type"], f"reserved-{info['check_type']}"),
                "flags": info["flags"],
                "blocks": ctx.parser().new_node(node, state=XzParsingBlockWalk),
                "index": None,
                "footer": None,
                "padding": 0,
                "padding_ok": None,
                "next": None,
                "trailing_bytes": None,
                "trailing_kind": None,
            }
        )
        ctx.finish(node)
        ctx._next_state(XzParsingComplete)
        return pparse.ASCEND


class XzParsingBlockWalk(XzParsingState):
    """Walk block headers from the front: one block entry per block, then the index and footer."""

    XML_FIELDS = ("pos",)


    def __init__(self) -> None:
        self.pos: Optional[int] = None


    def parse_data(self, node: pparse.Node) -> int:
        ctx = node.ctx()
        stream = ctx.parent()._value
        if node._value is UNLOADED_VALUE:
            node._value = []
        blocks = node._value
        win = SourceWindow(ctx.parser().source())
        if self.pos is None:
            self.pos = stream["offset"] + meta.STREAM_HEADER_LEN
        if stream["footer"] is not None:
            return self._after_footer(node, stream, win)  # resumed while looking past the footer
        read = win.read
        while True:
            first = read(self.pos, 1)
            if not first:
                raise ctx.not_enough(1, 0, "xz block header or index")
            if first[0] == 0:
                return self._index_and_footer(node, stream, blocks, win)
            block = self._block(stream, blocks, read)
            blocks.append(block)
            if block["span"] is None:
                ctx._next_state(XzParsingComplete)  # no sizes and no LZMA2 to walk: the layout cannot continue
                return pparse.AGAIN
            self.pos += block["span"]
            block["out_offset"] = sum(b["uncomp_size"] for b in blocks[:-1])


    def _block(self, stream: Dict[str, Any], blocks: list, read: Any) -> Dict[str, Any]:
        pos = self.pos
        size = (read(pos, 1)[0] + 1) * 4
        raw = read(pos, size)
        header = meta.parse_block_header(raw)
        if header is None:
            raise pparse.EndOfDataException("xz block header cut short", offset=pos, needed=size, available=len(raw))
        check_len = meta.check_size(stream["check_type"])
        entry: Dict[str, Any] = {
            "index": len(blocks),
            "offset": pos,
            "header_size": header["header_size"],
            "filters": header["filters"],
            "comp_size": header["comp_size"],
            "uncomp_size": header["uncomp_size"],
            "unpadded_size": None,
            "out_offset": None,
            "check": {"type": stream["check"], "ok": None},
            "span": None,
            "status": "complete",
        }
        comp, uncomp = header["comp_size"], header["uncomp_size"]
        if comp is None or uncomp is None:
            if header["filters"][-1]["id"] != meta.LZMA2_ID:
                entry["status"] = "unsupported-filter"  # no chunk walk without LZMA2 last, and no sizes
                return entry
            walked_comp, walked_uncomp, _chunks = meta.walk_lzma2(read, pos + header["header_size"])
            comp = walked_comp if comp is None else comp
            uncomp = walked_uncomp if uncomp is None else uncomp
        if any(f["id"] not in meta.FILTER_NAMES for f in header["filters"]):
            entry["status"] = "unsupported-filter"  # layout is known, decoding is not
        entry.update(
            {
                "comp_size": comp,
                "uncomp_size": uncomp,
                "unpadded_size": header["header_size"] + comp + check_len,
                "span": -(-(header["header_size"] + comp) // 4) * 4 + check_len,
            }
        )
        # The block is only complete when its padding and check are present too.
        end = pos + entry["span"]
        if not read(end - 1, 1):
            raise pparse.EndOfDataException("xz block ends early", offset=end - 1, needed=1, available=0)
        return entry


    def _index_and_footer(self, node: pparse.Node, stream: Dict[str, Any], blocks: list, win: SourceWindow) -> int:
        ctx = node.ctx()
        read = win.read
        # indicator, count, at most two 9-byte VLIs per walked block, padding, CRC32
        limit = 1 + 9 + 18 * len(blocks) + 3 + 4
        window = WINDOW
        while True:
            buf = read(self.pos, window)
            parsed = meta.parse_index(buf)
            if parsed is not None:
                break
            if len(buf) >= limit:
                raise pparse.UnsupportedFormatException(
                    f"xz index is longer than {len(blocks)} blocks allow", offset=self.pos
                )
            if len(buf) < window:
                raise ctx.not_enough(window, len(buf), "xz index")
            window *= 4
        records, total, crc_ok = parsed
        walked = [(b["unpadded_size"], b["uncomp_size"]) for b in blocks]
        stream["index"] = {"records": len(records), "crc_ok": crc_ok, "matches": records == walked}
        footer_raw = read(self.pos + total, meta.FOOTER_LEN)
        if len(footer_raw) < meta.FOOTER_LEN:
            raise ctx.not_enough(meta.FOOTER_LEN, len(footer_raw), "xz stream footer")
        footer = meta.parse_footer(footer_raw)
        stream["footer"] = {
            "backward_size": footer["backward_size"],
            "flags_match": footer["flags"] == stream["flags"],
            "crc_ok": footer["crc_ok"],
            "size_matches": footer["backward_size"] == total,
        }
        self.pos = self.pos + total + meta.FOOTER_LEN
        return self._after_footer(node, stream, win)


    def _after_footer(self, node: pparse.Node, stream: Dict[str, Any], win: SourceWindow) -> int:
        """Stream padding (zeros, a multiple of 4 bytes), then the next stream or trailing bytes."""
        ctx = node.ctx()
        end = self.pos
        pad = 0
        while True:
            chunk = win.read(end + pad, 4096)
            z = len(chunk) - len(chunk.lstrip(b"\0"))
            pad += z
            if z < len(chunk) or not chunk:
                break
        stream["padding"] = pad
        stream["padding_ok"] = pad % 4 == 0
        at = end + pad
        nxt = win.read(at, len(meta.MAGIC))
        if nxt == meta.MAGIC:
            ctx.seek(at)
            stream["next"] = ctx.parser().new_node(
                node, value={"number": stream["number"] + 1}, state=XzParsingStreamHeader, queue=True
            )
        elif len(nxt) < len(meta.MAGIC) and meta.MAGIC.startswith(nxt) and (nxt or not win.ends_at(at)):
            # A cut next stream header, or more padding may follow: not yet the end.
            raise ctx.not_enough(len(meta.MAGIC), len(nxt), "xz stream header or end of data")
        else:
            remaining = win.remaining(at)
            sample = win.read(at, min(remaining if remaining is not None else 4096, 1 << 20))
            stream["trailing_bytes"] = remaining if remaining is not None else len(sample)
            if stream["trailing_bytes"]:
                stream["trailing_kind"] = "zero" if not sample.strip(b"\0") else "garbage"
        ctx._next_state(XzParsingComplete)
        return pparse.AGAIN

