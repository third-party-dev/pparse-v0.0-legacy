"""gzip parser states (PLAN-gzip §6).

Root: ``Start`` creates member 0 (header states), ``Payload`` then creates the
decompressed payload as a child extraction. Each member has a lazily loaded
``next`` node: ``MemberEnd`` finds where the member's DEFLATE data ends,
``Trailer`` reads CRC-32/ISIZE, ``AfterMember`` creates the following member
(or records the trailing bytes). Nothing is decompressed unless a member's end
has to be found (BGZF members carry their size).
"""

from __future__ import annotations

import logging
import struct

import thirdparty.pparse.lib as pparse
from thirdparty.pparse.lazy.gzip import meta
from thirdparty.pparse.lazy.gzip.container import derive_payload
from thirdparty.pparse.lib.derive import SourceWindow
from thirdparty.pparse.lib.derive import source_window as _window
from thirdparty.pparse.lib.node import UNLOADED_VALUE

log = logging.getLogger(__name__)


class GzipParsingState(pparse.State):
    """Base class of gzip parser states."""


class GzipParsingComplete(GzipParsingState, pparse.CompleteState):
    """Terminal state: the node is complete."""


# ----- root -----


class GzipParsingStart(GzipParsingState):
    def parse_data(self, node: pparse.Node) -> int:
        ctx = node.ctx()
        # Required: GzipParsingPayload reads the first member's name and BGZF field.
        first = ctx.parser().new_node(
            node, value={"index": 0, "out_offset": 0}, state=GzipParsingMemberHeader, queue=True, required=True
        )
        node._value.update({"members": [first], "bgzf": False, "payload_name": None})
        ctx._next_state(GzipParsingPayload)
        return pparse.AGAIN


class GzipParsingPayload(GzipParsingState):
    def parse_data(self, node: pparse.Node) -> int:
        ctx = node.ctx()
        first = node._value["members"][0].value
        name = meta.payload_name(ctx.parser().source().name(), first.get("name"))
        derive_payload(ctx.parser().source(), name)
        node._value["bgzf"] = first.get("bsize") is not None
        node._value["payload_name"] = name
        ctx._next_state(GzipParsingComplete)
        return pparse.AGAIN


# ----- member header -----


def _after_header_field(node: pparse.Node, flags: int, after: int) -> int:
    """Move to the first optional-field state after stage ``after`` that ``flags`` asks for."""
    ctx = node.ctx()
    for stage, flag, state in (
        (1, meta.FEXTRA, GzipParsingExtra),
        (2, meta.FNAME, GzipParsingName),
        (3, meta.FCOMMENT, GzipParsingComment),
        (4, meta.FHCRC, GzipParsingHeaderCrc),
    ):
        if stage > after and flags & flag:
            ctx._next_state(state)
            return pparse.AGAIN
    ctx._next_state(GzipParsingMemberDone)
    return pparse.AGAIN


class GzipParsingMemberHeader(GzipParsingState):
    def parse_data(self, node: pparse.Node) -> int:
        ctx = node.ctx()
        raw = ctx.peek_exact(meta.FIXED_LEN, "gzip member header")
        if raw[:3] != meta.MAGIC:
            raise pparse.UnsupportedFormatException(f"bad gzip magic {raw[:3]!r}", offset=node.tell())
        flags, mtime, xfl, os_id = struct.unpack_from("<BIBB", raw, 3)
        if flags & meta.RESERVED:
            raise pparse.UnsupportedFormatException(f"reserved gzip flag bits set ({flags:#x})", offset=node.tell())
        ctx.skip(meta.FIXED_LEN)
        node._value.update(
            {
                "offset": node.tell(),
                "flags": flags,
                "mtime": mtime,
                "xfl": xfl,
                "os": os_id,
                "os_name": meta.OS_NAMES.get(os_id, "unknown"),
                "extra": [],
                "bsize": None,
                "name": None,
                "comment": None,
                "header_crc16": None,
                "header_crc_ok": None,
                "data_offset": None,
                "comp_length": None,
                "out_length": None,
                "crc32": None,
                "isize": None,
                "crc_ok": None,
                "next": None,
            }
        )
        return _after_header_field(node, flags, 0)


class GzipParsingExtra(GzipParsingState):
    def parse_data(self, node: pparse.Node) -> int:
        ctx = node.ctx()
        (xlen,) = ctx.peek_unpack("<H", "gzip extra length")
        raw = ctx.peek_exact(2 + xlen, "gzip extra field")
        ctx.skip(2 + xlen)
        subfields = meta.split_extra(raw[2:])
        node._value["extra"] = subfields
        node._value["bsize"] = meta.bgzf_bsize(subfields)
        return _after_header_field(node, node._value["flags"], 1)


class GzipParsingName(GzipParsingState):
    def parse_data(self, node: pparse.Node) -> int:
        node._value["name"] = node.ctx().read_cstring(meta.MAX_STRING, "latin-1")
        return _after_header_field(node, node._value["flags"], 2)


class GzipParsingComment(GzipParsingState):
    def parse_data(self, node: pparse.Node) -> int:
        node._value["comment"] = node.ctx().read_cstring(meta.MAX_STRING, "latin-1")
        return _after_header_field(node, node._value["flags"], 3)


class GzipParsingHeaderCrc(GzipParsingState):
    def parse_data(self, node: pparse.Node) -> int:
        ctx = node.ctx()
        (stored,) = ctx.peek_unpack("<H", "gzip header crc")
        header = bytes(ctx.parser().source().data().open(node.tell()).peek(ctx.tell() - node.tell()))
        ctx.skip(2)
        node._value["header_crc16"] = stored
        node._value["header_crc_ok"] = stored == meta.header_crc16(header)
        return _after_header_field(node, node._value["flags"], 4)


class GzipParsingMemberDone(GzipParsingState):
    """Header complete: record where the DEFLATE data starts, create ``next``, finish the member."""


    def parse_data(self, node: pparse.Node) -> int:
        ctx = node.ctx()
        v = node._value
        v["data_offset"] = ctx.tell()
        v["next"] = ctx.parser().new_node(node, state=GzipParsingMemberEnd)
        _register_member(ctx.parser().source(), v)
        ctx.finish(node)
        ctx._next_state(GzipParsingComplete)
        return pparse.ASCEND


def _register_member(source: pparse.Extraction, member: dict) -> None:
    """A member start is a free checkpoint of the payload (PLAN-gzip phase 4): decoding can start
    there with a fresh member decoder. With BGZF the whole chain is known without inflating."""
    if not member["index"] or member.get("out_offset") is None:
        return  # member 0 is the stream start
    for child in source.children():
        data = child.data()
        if getattr(child.provenance(), "recipe", None) == "gzip" and hasattr(data, "add_member_start"):
            data.add_member_start(member["index"], member["offset"] - data.offset, member["out_offset"])


# ----- member chain (lazily loaded) -----


class GzipParsingMemberEnd(GzipParsingState):
    """Find the end of this member's DEFLATE data (BGZF: from BSIZE; else by inflating, discarding output)."""


    def parse_data(self, node: pparse.Node) -> int:
        ctx = node.ctx()
        member = ctx.parent()._value
        if node._value is UNLOADED_VALUE:
            node._value = {"member": None, "trailing_bytes": None, "trailing_kind": None}
        data_offset = member["data_offset"]
        if member["bsize"] is not None:
            comp = member["bsize"] - (data_offset - member["offset"]) - meta.TRAILER_LEN
            if comp < 0:
                raise pparse.UnsupportedFormatException("BGZF BSIZE smaller than the header", offset=member["offset"])
            member["comp_length"], crc = comp, None
        else:
            source_data, start, size = _window(ctx.parser().source())
            end = None if size is None else start + size
            comp, out_length, crc = meta.inflate_extent(source_data, data_offset, end)
            member["comp_length"], member["out_length"] = comp, out_length
        node._value["crc_calc"] = crc
        ctx._next_state(GzipParsingTrailer)
        return pparse.AGAIN


class GzipParsingTrailer(GzipParsingState):
    def parse_data(self, node: pparse.Node) -> int:
        ctx = node.ctx()
        member = ctx.parent()._value
        ctx.seek(member["data_offset"] + member["comp_length"])
        crc, isize = ctx.peek_unpack("<II", "gzip trailer")
        ctx.skip(meta.TRAILER_LEN)
        member["crc32"], member["isize"] = crc, isize
        calc = node._value.pop("crc_calc")
        if calc is None:  # BGZF: not decompressed, so the output size is ISIZE and nothing is verified
            member["out_length"] = isize
        else:
            member["crc_ok"] = crc == calc and isize == member["out_length"] & 0xFFFFFFFF
        ctx._next_state(GzipParsingAfterMember)
        return pparse.AGAIN


class GzipParsingAfterMember(GzipParsingState):
    def parse_data(self, node: pparse.Node) -> int:
        ctx = node.ctx()
        member = ctx.parent()._value
        head = bytes(ctx.peek(2))
        win = SourceWindow(ctx.parser().source())
        at = ctx.tell()
        if head == meta.MAGIC[:2]:
            nxt = {"index": member["index"] + 1, "out_offset": member["out_offset"] + member["out_length"]}
            node._value["member"] = ctx.parser().new_node(node, value=nxt, state=GzipParsingMemberHeader, queue=True)
        elif len(head) < 2 and meta.MAGIC.startswith(head) and (head or not win.ends_at(at)):
            # A cut next member header, or nothing yet where more may come: not the end.
            raise ctx.not_enough(2, len(head), "gzip member header or end of data")
        else:
            remaining = win.remaining(at)
            sample = bytes(ctx.peek(min(remaining if remaining is not None else 4096, 1 << 20)))
            node._value["trailing_bytes"] = remaining if remaining is not None else len(sample)
            if node._value["trailing_bytes"]:
                node._value["trailing_kind"] = "zero" if not sample.strip(b"\0") else "garbage"
        ctx._next_state(GzipParsingComplete)
        return pparse.AGAIN
