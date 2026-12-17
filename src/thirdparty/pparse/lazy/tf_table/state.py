"""Footer-first table traversal with independent, validated block ranges."""

from __future__ import annotations

import struct

import thirdparty.pparse.lib as pparse
from thirdparty.pparse.codecs.snappy import preamble
from thirdparty.pparse.lazy.tf_table import layout
from thirdparty.pparse.lib.codecs import UnknownCodecError
from thirdparty.pparse.lib.crc32c import crc32c, mask_crc32c
from thirdparty.pparse.lib.derive import SourceWindow


class TfTableState(pparse.State):
    """Base class for table parser states."""


class TfTableComplete(TfTableState, pparse.CompleteState):
    """Terminal state."""


def _done(ctx: pparse.NodeContext) -> int:
    ctx._next_state(TfTableComplete)
    return pparse.ASCEND


def _read_exact(window: SourceWindow, offset: int, length: int) -> bytes:
    data = window.read(offset, length)
    if len(data) != length:
        raise pparse.EndOfDataException("truncated table range", offset=offset, needed=length, available=len(data))
    return data


def _region(name: str, offset: int, length: int, evidence: str, kind: str = "opaque") -> dict:
    return dict(name=name, offset=offset, length=length, evidence=evidence, kind=kind)


def _block(node: pparse.Node, name: str, handle: list[int], required: bool = False) -> pparse.Node:
    offset, size = handle
    parser = node.ctx().parser()
    window = SourceWindow(parser.source())
    reader = window.data.open(window.start + offset)
    return parser.new_node(
        node, value=dict(name=name, offset=offset, size=size), reader=pparse.Range(reader, size + layout.TRAILER),
        state=TfTableBlock, queue=True, required=required,
    )


class TfTableFooter(TfTableState):
    def parse_data(self, node: pparse.Node) -> int:
        ctx = node.ctx()
        window = SourceWindow(ctx.parser().source())
        end = window.end()
        if end is None or end - window.start < layout.FOOTER:
            raise pparse.EndOfDataException("TF table requires a complete bounded footer")
        size = end - window.start
        raw = _read_exact(window, end - layout.FOOTER, layout.FOOTER)
        try:
            metaindex, index, padding = layout.footer(raw, size)
        except ValueError as error:
            raise pparse.UnsupportedFormatException(str(error), offset=end - layout.FOOTER) from error
        offset = size - layout.FOOTER
        node._value.update(
            size=size, footer={"offset": offset, "length": layout.FOOTER},
            padding=_region("footer padding", offset + padding, 40 - padding, "footer layout", "padding"),
            metaindex=_block(node, "metaindex", metaindex, required=True),
            index=_block(node, "index", index, required=True),
        )
        ctx._next_state(TfTableLinks)
        return pparse.AGAIN


class TfTableLinks(TfTableState):
    def parse_data(self, node: pparse.Node) -> int:
        ctx = node.ctx()
        root = node._value
        items = []
        for name in ("index", "metaindex"):
            block = root[name]._value
            items.append((block["offset"], block["size"] + layout.TRAILER, None))
            body = block.get("body")
            if body is None or body._value.get("error"):
                continue
            reader = body.ctx().reader().dup()
            for entry in body._value["entries"]:
                span = entry["value"]
                if span["length"] > 20:
                    root["diagnostics"].append("oversize block handle in " + name)
                    continue
                reader.seek(reader.start() + span["offset"] - body._value["offset"])
                try:
                    handle, used = layout.varints(reader.peek(span["length"]), 2, 64)
                    if used != span["length"] or sum(handle) + layout.TRAILER > root["footer"]["offset"]:
                        raise ValueError("invalid referenced block extent")
                except ValueError as error:
                    root["diagnostics"].append(f"{name}: {error}")
                    continue
                span["block_handle"] = True
                items.append((handle[0], handle[1] + layout.TRAILER, name))
        ordered = sorted(items, key=lambda item: item[0])
        previous_end = 0
        accepted = set()
        for i, (offset, length, owner) in enumerate(ordered):
            end = offset + length
            overlaps = offset < previous_end or (i + 1 < len(ordered) and end > ordered[i + 1][0])
            previous_end = max(previous_end, end)
            if owner is None:
                continue
            if overlaps:
                root["diagnostics"].append(f"overlapping {owner} block handle at {offset}")
                continue
            accepted.add((offset, length, owner))
        for offset, length, owner in items:
            if (offset, length, owner) in accepted:
                name = "data" if owner == "index" else "metadata"
                root["blocks"].append(_block(node, name, [offset, length - layout.TRAILER]))
        return _done(ctx)


class TfTableBlock(TfTableState):
    def parse_data(self, node: pparse.Node) -> int:
        ctx = node.ctx()
        parser = ctx.parser()
        window = SourceWindow(parser.source())
        block = node._value
        offset, size = block["offset"], block["size"]
        start = window.start + offset
        trailer = _read_exact(window, start + size, layout.TRAILER)
        compression, stored = struct.unpack("<BI", trailer)
        block.update(codec=compression, crc32c=stored, checksum="unverified")
        if size > parser.max_block_bytes:
            return self._opaque(node, "stored block exceeds byte limit")
        crc = 0
        for cursor in range(0, size, layout.CHUNK):
            crc = crc32c(_read_exact(window, start + cursor, min(layout.CHUNK, size - cursor)), crc)
        good = mask_crc32c(crc32c(trailer[:1], crc)) == stored
        block["checksum"] = "verified" if good else "mismatch"
        if not good:
            return self._opaque(node, "stored block CRC32C mismatch")
        if block["name"] == "metadata":
            return self._opaque(node, "application-specific metadata block")
        reader = pparse.Range(window.data.open(start), size)
        if compression == 1:
            try:
                decoded, _ = preamble(reader.peek(5))
                if decoded > parser.max_block_bytes:
                    return self._opaque(node, "decoded block exceeds byte limit")
                data = pparse.DerivedData(window.data, "snappy-raw", start, size, decoded)
                data.buffer()
                reader = pparse.Range(data.open(), decoded)
                name = f"snappy-{offset:x}"
                pparse.BytesExtraction.child_of(
                    parser.source(), name, reader, provenance=pparse.Derived(parser.source(), "snappy-raw", start, size),
                )
            except UnknownCodecError:
                return self._opaque(node, "raw Snappy codec unavailable")
            except (ValueError, pparse.UnsupportedFormatException, pparse.EndOfDataException) as error:
                return self._opaque(node, f"invalid Snappy block: {error}")
            coordinate = {"decoded": name, "offset": 0}
        elif compression == 0:
            coordinate = {"decoded": None, "offset": offset}
        else:
            return self._opaque(node, f"unsupported compression type {compression}")
        block["body"] = parser.new_node(
            node, value=dict(coordinate, entries=[], key_bytes=0),
            reader=reader, state=TfTableRestarts, queue=True, required=True,
        )
        return _done(ctx)

    @staticmethod
    def _opaque(node: pparse.Node, evidence: str) -> int:
        block = node._value
        block["opaque"] = _region("stored block body", block["offset"], block["size"], evidence)
        return _done(node.ctx())


class TfTableRestarts(TfTableState):
    def parse_data(self, node: pparse.Node) -> int:
        ctx = node.ctx()
        reader = ctx.reader()
        start = reader.start()

        def read(offset: int, length: int) -> bytes:
            return reader.data().open(start + offset).peek(length)

        try:
            end, restarts = layout.restarts(read, reader.length())
        except (ValueError, struct.error) as error:
            node._value["error"] = str(error)
            return _done(ctx)
        node._value.update(restart_offset=end, restarts=restarts)
        ctx._next_state(TfTableEntry)
        return pparse.AGAIN


class TfTableEntry(TfTableState):
    XML_FIELDS = ("restart_index",)

    def __init__(self) -> None:
        self.restart_index = 0

    def parse_data(self, node: pparse.Node) -> int:
        ctx = node.ctx()
        body = node._value
        relative = ctx.tell() - ctx.reader().start()
        end = body["restart_offset"]
        restarts = body["restarts"]
        if relative == end:
            return _done(ctx)
        entries = body["entries"]
        if len(entries) >= layout.ENTRY_LIMIT:
            body["error"] = "block exceeds entry count limit"
            return _done(ctx)
        previous = entries[-1]["key"] if entries else b""
        try:
            (shared, suffix, length), header = layout.varints(ctx.peek(min(15, end - relative)), 3, 32)
            extent = relative + header + suffix + length
            if shared > len(previous) or extent > end or shared + suffix > layout.CHUNK:
                raise ValueError("invalid key prefix or entry extent")
            if body["key_bytes"] + shared + suffix > 16 << 20:
                raise ValueError("block exceeds reconstructed key byte limit")
            restart = self.restart_index < len(restarts) and relative == restarts[self.restart_index]
            if restart and shared != 0:
                raise ValueError("restart entry has a shared prefix")
            index = self.restart_index + int(restart)
            if index < len(restarts) and extent > restarts[index]:
                raise ValueError("restart offset lies inside an entry")
            key = previous[:shared] + bytes(ctx.peek_exact(header + suffix, "table key")[header:])
        except ValueError as error:
            body["error"] = str(error)
            return _done(ctx)
        offset = body["offset"] + relative
        entries.append(
            dict(
                key=key, offset=offset, length=extent - relative,
                value=dict(offset=offset + header + suffix, length=length),
            )
        )
        body["key_bytes"] += len(key)
        self.restart_index = index
        ctx.skip(extent - relative)
        return pparse.AGAIN
