"""Espresso states: JSON documents are delegated; the weights file is a u64 blob table plus back-to-back blobs."""

from __future__ import annotations

import thirdparty.pparse.lib as pparse
from thirdparty.pparse.lazy.json import configure_pparser as json_parser
from thirdparty.pparse.lib.derive import SourceWindow

MAX_BLOBS = 1 << 20


class EspressoState(pparse.State):
    """Base class of Espresso parser states."""


class Complete(EspressoState, pparse.CompleteState):
    """Terminal state."""


class Document(EspressoState):
    def parse_data(self, node: pparse.Node) -> object:
        ctx = node.ctx()
        head = bytes(ctx.peek_at_least(1, 64, "Espresso JSON")).lstrip()
        if head and head[:1] != b"{":
            raise pparse.UnsupportedFormatException("Espresso description is not a JSON object")
        document = json_parser()(ctx.parser().source()).new_result_root(parent=node)
        node._value["json"] = document
        ctx.queue(document, required=True)
        ctx._next_state(Complete)
        return pparse.ASCEND


class Compressed(EspressoState):
    """``pbze``: an LZFSE stream. No LZFSE codec exists here, so the whole file is opaque."""

    def parse_data(self, node: pparse.Node) -> object:
        ctx = node.ctx()
        window = SourceWindow(ctx.parser().source())
        length = window.remaining(ctx.tell())
        if length is None:
            raise ctx.not_enough(1, 0, "Espresso pbze length")
        node._value["regions"].append(
            dict(kind="opaque", name="pbze LZFSE net", offset=0, length=length, evidence="magic pbze; no LZFSE codec")
        )
        ctx._next_state(Complete)
        return pparse.ASCEND


class WeightsHeader(EspressoState):
    def parse_data(self, node: pparse.Node) -> object:
        ctx = node.ctx()
        window = SourceWindow(ctx.parser().source())
        count = ctx.peek_int("u64")
        room = window.remaining(ctx.tell())
        if count > MAX_BLOBS or (room is not None and not count and room > 8):
            raise pparse.UnsupportedFormatException(f"implausible Espresso blob count {count}")
        ctx.skip(8)
        node._value.update(count=count, blobs=[], data_start=8 + 16 * count, next_offset=8 + 16 * count, loaded=0)
        ctx._next_state(TableEntry)
        return pparse.AGAIN


class TableEntry(EspressoState):
    def parse_data(self, node: pparse.Node) -> object:
        ctx = node.ctx()
        value = node._value
        if len(value["blobs"]) == value["count"]:
            ctx._next_state(Blob)
            return pparse.AGAIN
        key, size = ctx.unpack("<QQ", "Espresso blob table entry")
        if size >= 1 << 48 or value["next_offset"] + size >= 1 << 48:
            raise pparse.UnsupportedFormatException("impossible Espresso blob size")
        value["blobs"].append(dict(key=key, offset=value["next_offset"], size=size))
        value["next_offset"] += size
        return pparse.AGAIN


class Blob(EspressoState):
    """One unloaded data node per blob; the context sits where the next blob starts."""

    def parse_data(self, node: pparse.Node) -> object:
        ctx = node.ctx()
        value = node._value
        window = SourceWindow(ctx.parser().source())
        if value["loaded"] == value["count"]:
            ctx._next_state(Trailing)
            return pparse.AGAIN
        blob = value["blobs"][value["loaded"]]
        size = blob["size"]
        position = ctx.tell()
        if size and not window.read(position + size - 1, 1):
            raise ctx.not_enough(size, window.remaining(position) or 0, "Espresso blob")
        blob["data"] = ctx.parser().new_node(
            node, reader=window.data.open(position), length=size, state=BlobData
        )
        ctx.skip(size)
        value["loaded"] += 1
        return pparse.AGAIN


class BlobData(EspressoState):
    def parse_data(self, node: pparse.Node) -> object:
        ctx = node.ctx()
        node._value = ctx.read_exact(ctx.left(), "Espresso blob")
        ctx._next_state(Complete)
        return pparse.ASCEND


class Trailing(EspressoState):
    def parse_data(self, node: pparse.Node) -> object:
        ctx = node.ctx()
        value = node._value
        window = SourceWindow(ctx.parser().source())
        length = window.remaining(ctx.tell())
        if length:
            value["regions"].append(
                dict(
                    kind="opaque", name="trailing bytes", offset=ctx.tell() - window.start, length=length,
                    evidence="after the last blob of the table",
                )
            )
        for key in ("next_offset", "loaded"):
            value.pop(key)
        ctx._next_state(Complete)
        return pparse.ASCEND
