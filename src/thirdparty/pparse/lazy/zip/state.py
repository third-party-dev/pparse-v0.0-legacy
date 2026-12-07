#!/usr/bin/env python3

from __future__ import annotations

import io
import logging
import struct
import zlib
from typing import Any

log = logging.getLogger(__name__)

import thirdparty.pparse.lib as pparse
from thirdparty.pparse.lazy.zip.meta import Zip, zip64_extra_values


class ZipParsingState(pparse.State):
    """Base class of zip parser states."""


class ZipParsingComplete(ZipParsingState, pparse.CompleteState):
    """Terminal state: the node is complete."""


class ZipParsingFinishDecompress(ZipParsingState):


    def parse_data(self, node: pparse.Node) -> int:
        # breakpoint()
        ctx = node.ctx()
        ctx.finish(node)

        return pparse.ASCEND


# ! UNTESTED
class ZipParsingDataDescFooter(ZipParsingState):


    def parse_data(self, node: pparse.Node) -> int:
        ctx = node.ctx()
        # parser = ctx.parser()

        meta = ctx.parent()._value
        # A zip64 entry's descriptor carries 8-byte sizes.
        footer_len, fmt = (Zip.FOOTER64_LEN, "<IIQQ") if meta.get("zip64") else (Zip.FOOTER_LEN, "<IIII")
        data = ctx.peek_exact(footer_len, "data desc footer")

        desc = {}
        (desc["sig"], desc["crc32"], desc["comp_size"], desc["uncomp_size"]) = struct.unpack(fmt, data[:footer_len])

        if meta["crc32"] != 0 and meta["crc32"] != desc["crc32"]:
            return pparse.ASCEND

        ctx.skip(footer_len)
        meta["zip_desc"] = desc
        # Since we moved the position, we update the parent before ASCEND.
        ctx.parent().ctx().seek(ctx.tell())
        return pparse.ASCEND


class ZipParsingContinueDecompress(ZipParsingState):
    # Format version 1 (kept so older documents load): entries were inflated into a
    # BytesIO during the parse. Version 2 uses ZipParsingEntryData.
    # The live zlib decompressor cannot be serialized. When saved mid-way, this
    # state restarts from the start of the entry's compressed data (the node's
    # start offset) with the partially decompressed value discarded.
    xml_resumable = False
    xml_restart_state = "ZipParsingContinueDecompress"
    XML_FIELDS = ("_has_desc",)
    XML_TRANSIENT = ("decompressor",)


    def __init__(self) -> None:
        self.decompressor: Any = zlib.decompressobj(-zlib.MAX_WBITS)
        self._has_desc: bool = False


    def _found_desc(self, ctx: pparse.NodeContext) -> bool:
        return ctx.peek(4).find(Zip.DATA_DESC_SIG) != -1


    def _compare_crc32(self, given: int, data: bytes) -> bool:
        return zlib.crc32(data) & 0xFFFFFFFF == given


    def _stored_until_descriptor(self, node: pparse.Node, data: bytes) -> tuple:
        """Copy a stored entry of unknown size up to its (signed) data descriptor.

        A stored entry written with flag 0x08 has no size in its local header
        and no end marker, so its end is the first ``PK\\x07\\x08`` that starts a
        descriptor matching the data before it: CRC-32 and both sizes equal.
        The signature bytes may also occur inside the data; such candidates
        fail the check and are kept as data. The central directory is not
        needed.

        Returns:
            ``(used, unused, eof)`` like ``decompress_data``.
        """
        ctx = node.ctx()
        meta = ctx.parent()._value
        buffer = node._value
        desc_len, fmt = (Zip.FOOTER64_LEN, "<IQQ") if meta.get("zip64") else (Zip.FOOTER_LEN, "<III")
        sig = Zip.DATA_DESC_SIG
        if len(data) < len(sig):
            raise ctx.not_enough(len(sig), len(data), "zip stored data with descriptor")
        done = buffer.tell()
        pos = 0
        while True:
            p = data.find(sig, pos)
            if p < 0:
                break
            if len(data) - p < desc_len:
                # A candidate we cannot check yet: keep it for the next round.
                buffer.write(data[:p])
                if p == 0:
                    raise ctx.not_enough(desc_len, len(data), "zip data descriptor")
                return (p, len(data) - p, False)
            crc, comp, size = struct.unpack_from(fmt, data, p + len(sig))
            total = done + p
            if comp == total and size == total:
                with buffer.getbuffer() as view:
                    have = zlib.crc32(view)
                if zlib.crc32(data[:p], have) & 0xFFFFFFFF == crc:
                    buffer.write(data[:p])
                    return (p, len(data) - p, True)
            pos = p + 1
        # No descriptor yet: keep the last bytes, which may begin a signature.
        keep = len(sig) - 1
        buffer.write(data[: len(data) - keep])
        return (len(data) - keep, keep, False)


    def parse_data(self, node: pparse.Node) -> int:
        ctx = node.ctx()

        data = ctx.peek_exact(4, "continue decompression")

        # TODO: This should be able to handle anything between 4-N bytes, but
        # TODO: we should consider how we will chunk out very large buffers.

        meta = ctx.parent()._value
        if node._value == pparse.UNLOADED_VALUE:
            # Ask for room for the whole decompressed entry up front (PLAN-scanner §9.3).
            pparse.memory.admit(meta["uncomp_size"] or 0, "zip entry")
            node._value = io.BytesIO()
        buffer = node._value

        # TODO: Is this a MemoryView or copy?
        # breakpoint()
        data = ctx.peek(ctx.left())
        log.debug(f"Looking at {meta['fname']} data. Length: {len(data)}")
        (used, unused, eof) = self.decompress_data(node, data)
        log.debug(f"Decompress data results: used {used} unused {unused} eof {eof}")

        ctx.skip(used)
        if eof:
            if meta["compression"] == 8:
                buffer.write(self.decompressor.flush())

            # flags & 0x08 == true means we explicitly have a data desc
            # it is possible for a data desc to show up without the flags too
            # (both for stored and deflated entries).
            if self._has_desc or (ctx.left() >= 4 and self._found_desc(ctx)):
                ctx.finish(node)
                ctx._next_state(ZipParsingDataDescFooter)
                log.debug(f"End Of File Compression via footer desc (length {node.length()})")
                return pparse.AGAIN

            # No descriptor: the sizes came from the local header (or its zip64 extra field).
            # Update parent context with current context offset.
            ctx.finish(node)
            return pparse.ASCEND

        return pparse.AGAIN


    def _decompress_data(self, node: pparse.Node, comp_data: bytes) -> tuple[int, int, bool]:
        # eof = False
        buffer = node._value
        dedata = self.decompressor.decompress(comp_data)
        buffer.write(dedata)
        unused = len(self.decompressor.unused_data)
        used = len(comp_data) - unused
        return (used, unused, self.decompressor.eof)


    def decompress_data(self, node: pparse.Node, compressed_data: bytes) -> tuple[int, int, bool]:
        ctx = node.ctx()
        meta = ctx.parent()._value
        buffer = node._value

        # Be pesimistic
        used = 0
        unused = len(compressed_data)

        if meta["flags"] & 0x08:
            self._has_desc = True

        if meta["compression"] == 0:
            if meta["fname"].endswith("/"):
                return (0, 0, True)

            # Size 0 means "unknown, see the data descriptor" only with flag 0x08.
            if meta["uncomp_size"] != 0 or not self._has_desc:
                whats_left = meta["uncomp_size"] - buffer.tell()
                if whats_left > 0:
                    if whats_left > len(compressed_data):
                        whats_left = len(compressed_data)
                    buffer.write(compressed_data[:whats_left])
                return (
                    whats_left,
                    len(compressed_data) - whats_left,
                    buffer.tell() == meta["uncomp_size"],
                )

            else:
                return self._stored_until_descriptor(node, compressed_data)

        elif meta["compression"] == 8:
            if not self._has_desc and meta["uncomp_size"] == buffer.tell():
                return (meta["comp_size"], 0, True)
            return self._decompress_data(node, compressed_data)
        elif meta["compression"] == 12:
            raise Exception("BZIP2 Compression not currently supported.")
        elif meta["compression"] == 14:
            raise Exception("LZMA Compression not currently supported.")
        else:
            raise Exception(f"Compression not supported. {meta['compression']}")

        return (used, unused, False)


class ZipParsingStartDecompress(ZipParsingState):
    """The entry's data starts here: continue with ``ZipParsingEntryData`` (D6)."""


    def parse_data(self, node: pparse.Node) -> int:
        node._value.setdefault("data_offset", node.ctx().tell())
        node.ctx()._next_state(ZipParsingEntryData)
        return pparse.AGAIN


class ZipParsingEntryData(ZipParsingState):
    """Link the entry's bytes as a child extraction and find where the entry ends (PLAN-checkpoints-3-paths §7).

    Nothing is inflated into memory here. The entry's bytes are a child extraction
    of the archive: a ``Slice`` (stored) or ``Derived`` ``zip-inflate`` data
    (deflated), decoded only when read. ``decomp_data`` is a leaf node over that
    child that loads a ``BytesIO`` on ``.value`` (what the pytorch parser and views
    read). The entry's end comes from its sizes; when only the data descriptor has
    them, a stored entry is scanned for a matching descriptor and a deflated one is
    decoded through its ``DerivedData``, so a save midway resumes from the stream's
    checkpoints (part 2) instead of from the entry's start.

    Resumable at any point: progress is in the entry value (``data_offset``,
    ``data_child``, ``comp_len``).
    """


    def parse_data(self, node: pparse.Node) -> int:
        from thirdparty.pparse.lazy.zip.container import _Truncated, _deflate_end, _stored_end
        from thirdparty.pparse.lib.derive import SourceWindow

        ctx = node.ctx()
        meta = node._value
        source = ctx.parser().source()
        win = SourceWindow(source)
        off = meta["data_offset"]
        method = meta["compression"]
        if method not in (0, 8):
            raise pparse.UnsupportedFormatException(f"zip compression method {method} is not supported yet", offset=off)
        sizes_in_descriptor = bool(meta["flags"] & 0x08) and (meta["comp_size"] if method == 8 else meta["uncomp_size"]) == 0
        if meta.get("data_child") is None:
            if method == 0:
                if sizes_in_descriptor and not meta["fname"].endswith("/"):
                    try:
                        comp = _stored_end(win.data, off, win.end(), bool(meta.get("zip64")))[0]
                    except _Truncated:
                        raise ctx.not_enough(1, 0, "zip stored entry data descriptor") from None
                else:
                    comp = meta["uncomp_size"]
                meta["comp_len"] = comp
            else:
                meta["comp_len"] = None if sizes_in_descriptor else meta["comp_size"]
            meta["data_child"] = _entry_child(source, meta, win)
            child = source.children()[meta["data_child"]]
            meta["decomp_data"] = ctx.parser().new_node(node, reader=child.open(), state=ZipParsingEntryBytes)
        if meta["comp_len"] is None:  # deflated, sizes only in the descriptor: decode to the end
            child = source.children()[meta["data_child"]]
            derived = child.data()
            derived.resolve()  # EndOfDataException: resumes here, from the stream's checkpoints
            used = derived.source_used
            if used is None:
                try:
                    used = _deflate_end(win.data, off, win.end())[0]
                except _Truncated:
                    raise ctx.not_enough(1, 0, "zip deflate entry") from None
            meta["comp_len"] = used
            derived.source_length = used  # now known: the saved provenance needs no pending length
            child.provenance().length = used
        end = off + meta["comp_len"]
        if meta["comp_len"] and not win.read(end - 1, 1):
            raise ctx.not_enough(meta["comp_len"], 0, "zip entry data")  # cut inside the entry
        ctx.seek(end)
        if meta["flags"] & 0x08 or ctx.peek(4) == Zip.DATA_DESC_SIG:
            ctx._next_state(ZipParsingEntryDescriptor)
            return pparse.AGAIN
        ctx.finish(node)
        ctx._next_state(ZipParsingComplete)
        return pparse.ASCEND


class ZipParsingEntryDescriptor(ZipParsingState):
    """The data descriptor after an entry (signature optional); a CRC that disagrees means it is not one."""


    def parse_data(self, node: pparse.Node) -> int:
        ctx = node.ctx()
        meta = node._value
        zip64 = bool(meta.get("zip64"))
        signed = ctx.peek(4) == Zip.DATA_DESC_SIG
        body_len, fmt = (20, "<IQQ") if zip64 else (12, "<III")
        raw = ctx.peek_exact((4 if signed else 0) + body_len, "zip data descriptor")
        crc, comp, size = struct.unpack_from(fmt, raw, 4 if signed else 0)
        if not (meta["crc32"] and meta["crc32"] != crc):
            ctx.skip(len(raw))
            meta["zip_desc"] = {"sig": 0x08074B50 if signed else None, "crc32": crc, "comp_size": comp, "uncomp_size": size}
        ctx.finish(node)
        ctx._next_state(ZipParsingComplete)
        return pparse.ASCEND


class ZipParsingEntryBytes(ZipParsingState):
    """``decomp_data``: the entry's decoded bytes, loaded as a ``BytesIO`` from its own range (a self-loading leaf)."""


    def parse_data(self, node: pparse.Node) -> int:
        ctx = node.ctx()
        size = ctx.left()
        pparse.memory.admit(size, "zip entry")
        node._value = io.BytesIO(bytes(ctx.read_exact(size, "zip entry data")) if size else b"")
        ctx._next_state(ZipParsingComplete)
        return pparse.ASCEND


def _entry_child(source: pparse.Extraction, meta: dict, win: Any) -> int:
    """Link (or find) the child extraction holding an entry's bytes; return its child index."""
    off, comp = meta["data_offset"], meta["comp_len"]
    recipe = pparse.provenance.RECIPE_ZIP_STORED if meta["compression"] == 0 else pparse.provenance.RECIPE_ZIP_INFLATE
    for i, child in enumerate(source.children()):
        prov = child.provenance()
        same_kind = isinstance(prov, pparse.Slice) if meta["compression"] == 0 else getattr(prov, "recipe", None) == recipe
        if same_kind and getattr(prov, "offset", None) == off:
            return i  # e.g. opened earlier through the zip container
    index = len(source.children())
    name = meta["fname"]
    if meta["compression"] == 0:
        pparse.BytesExtraction.child_of(
            source, name, pparse.Range(win.data.open(off), comp), provenance=pparse.Slice(source, off, comp)
        )
        return index
    crc = meta.get("crc32") or None
    if comp is None:  # the end is found by decoding: the input runs to the end of the archive
        rest = win.remaining(off)
        derived = pparse.DerivedData(win.data, recipe, off, rest, None)
        reader = pparse.Range.open_ended(derived.open())
    else:
        derived = pparse.DerivedData(win.data, recipe, off, comp, meta["uncomp_size"], crc)
        reader = pparse.Range(derived.open(), meta["uncomp_size"])
    pparse.BytesExtraction.child_of(source, name, reader, provenance=pparse.Derived(source, recipe, off, comp, crc))
    return index


def _apply_zip64(node: pparse.Node) -> None:
    """Replace 0xFFFFFFFF size placeholders with the zip64 extra field's 8-byte sizes.

    Sets ``zip64`` on the entry when the extra field is present (its data
    descriptor, if any, then has 8-byte sizes). The spec requires a local
    header's zip64 field to hold both sizes; some writers include only the
    ones marked, so both layouts are accepted.
    """
    meta = node._value
    values = zip64_extra_values(meta["extra"])
    if values is None:
        if Zip.ZIP64_MARKER in (meta["comp_size"], meta["uncomp_size"]):
            pparse.unexpected("zip64 size marker without a zip64 extra field", node)
        return
    meta["zip64"] = True
    marked = [key for key in ("uncomp_size", "comp_size") if meta[key] == Zip.ZIP64_MARKER]
    if len(values) >= 2:
        sizes = {"uncomp_size": values[0], "comp_size": values[1]}
        for key in marked:
            meta[key] = sizes[key]
    else:
        for key, value in zip(marked, values):
            meta[key] = value


class ZipParsingEntryExtra(ZipParsingState):


    def parse_data(self, node: pparse.Node) -> int:
        ctx = node.ctx()
        # parser = ctx.parser()

        extra_len = node._value["extra_len"]
        data = ctx.peek_exact(extra_len, "entry extra")

        ctx.skip(extra_len)
        node._value["extra"] = data[:extra_len]
        _apply_zip64(node)

        log.debug(f"Done getting extra data for: {node._value['fname']}")

        # TODO: Determine if we generate node and defer the decompression or continue to decompress.
        ctx._next_state(ZipParsingStartDecompress)

        return pparse.AGAIN


class ZipParsingEntryFilename(ZipParsingState):


    def parse_data(self, node: pparse.Node) -> int:
        ctx = node.ctx()
        # parser = ctx.parser()

        fname_len = node._value["fname_len"]
        data = ctx.peek_exact(fname_len, "file name")

        ctx.skip(fname_len)
        node._value["fname"] = data[:fname_len].decode("utf-8")

        log.debug(f"Done getting filename for new file: {node._value['fname']}")
        ctx._next_state(ZipParsingEntryExtra)
        return pparse.AGAIN


class ZipParsingEntryHeader(ZipParsingState):


    def parse_data(self, node: pparse.Node) -> int:
        ctx = node.ctx()
        # parser = ctx.parser()

        data = ctx.peek_exact(Zip.HEADER_LEN, "zip entry header")

        ctx.skip(Zip.HEADER_LEN)
        (
            node._value["version"],
            node._value["flags"],
            node._value["compression"],
            node._value["mod_time"],
            node._value["mod_date"],
            node._value["crc32"],
            node._value["comp_size"],
            node._value["uncomp_size"],
            node._value["fname_len"],
            node._value["extra_len"],
        ) = struct.unpack("<HHHHHIIIHH", data[: Zip.HEADER_LEN])

        log.debug("Done getting header for new file")
        ctx._next_state(ZipParsingEntryFilename)
        return pparse.AGAIN


class ZipParsingMagic(ZipParsingState):


    def parse_data(self, node: pparse.Node) -> int:
        ctx = node.ctx()
        parser = ctx.parser()

        data = ctx.peek_exact(4, "detect zip magic")

        ctx.skip(4)
        if data[0:4] == Zip.DIR_SIG:
            # TODO: Try to parse it?
            ctx._next_state(ZipParsingComplete)
            return pparse.ASCEND

        if data[0:4] == Zip.ZIP64_EOCD_SIG:
            # An empty zip64 archive starts with its zip64 end record.
            ctx._next_state(ZipParsingComplete)
            return pparse.ASCEND

        if data[0:4] == Zip.LOCAL_FILE_HEADER:
            # TODO: Try to parse it?
            ctx._next_state(ZipParsingComplete)
            return pparse.ASCEND

        if data[0:4] == Zip.SIGNATURE:
            new_map = parser.new_map_node(node)
            new_map.ctx()._next_state(ZipParsingEntryHeader)
            node._value.append(new_map)
            # Let Node.load() drive.
            node.ctx().queue(new_map, required=True)
            # Note: this ctx state remains ZipParsingMagic
            return pparse.AGAIN

        pparse.unexpected("invalid zip record signature", node, data)
