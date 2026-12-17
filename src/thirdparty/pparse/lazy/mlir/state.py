"""Resumable states for MLIR bytecode and the MLIR text form.

Layout and evidence: ``docs/formats/FORMAT-mlir.md``. The root walks the
section stream one section per step. Once every section is present it queues
one node per table section, then the attr/type entries, then the IR section.
Isolated regions (bytecode v2+) are length-delimited sections and become
unloaded children. Other regions are sequential, required children.
References between attributes, types, strings and values stay indices: the
view resolves them.
"""

from __future__ import annotations

from typing import Any, Callable, Dict, List, Optional, Tuple

import thirdparty.pparse.lib as pparse
from thirdparty.pparse.lazy.mlir import meta
from thirdparty.pparse.lazy.mlir.meta import Cursor, Short
from thirdparty.pparse.lib.derive import source_window

MAX_REGIONS = 4096  # opaque regions listed one by one; the coverage sums count them all
SMALL_RAW = 256  # raw bytes kept inline for properties entries and dialect versions


def region(kind: str, name: str, offset: int, length: Optional[int], evidence: str, **extra: Any) -> dict:
    return dict(kind=kind, name=name, offset=offset, length=length, evidence=evidence, **extra)


def available_end(reader: pparse.Range) -> int:
    end = reader.start() + reader.known_length()
    if reader.is_pending():
        return max(end, reader.data().length or 0)
    return end


def origin_of(node: pparse.Node) -> int:
    """Absolute offset of the extraction start (offsets in values are relative to it)."""
    return source_window(node.ctx().parser().source())[1]


def reader_at(node: pparse.Node, offset: int) -> pparse.Reader:
    """A reader at extraction offset ``offset``, bounded by the extraction (not by the node)."""
    data, base, size = source_window(node.ctx().parser().source())
    reader = data.open(base + offset)
    if size is None:
        return reader
    return pparse.Range(reader, max(0, size - offset))


class MlirContext(pparse.NodeContext):
    XML_FIELDS = (
        "version", "isolated", "lazy", "num_blocks", "cur_block", "ops_left", "regions_left",
        "region_isolated", "next_entry", "phase", "aux_offset", "aux_length",
    )
    version = 0
    isolated = False
    lazy = False
    num_blocks = 0
    cur_block = 0
    ops_left = 0
    regions_left = 0
    region_isolated = False
    next_entry = 0
    phase = "types"
    aux_offset = 0
    aux_length = 0


class MlirState(pparse.State):
    """Base class of MLIR parser states."""


class MlirComplete(MlirState, pparse.CompleteState):
    """Terminal state."""


def _complete(node: pparse.Node, advance_parent: bool = False) -> int:
    ctx = node.ctx()
    ctx.finish(node, advance_parent=advance_parent)
    ctx._next_state(MlirComplete)
    return pparse.ASCEND


# ----- root: header, section walk -----


class MlirHeader(MlirState):
    def parse_data(self, node: pparse.Node) -> int:
        ctx = node.ctx()
        head = ctx.peek(4 + 9 + meta.MAX_PRODUCER)
        if len(head) < 4:
            raise ctx.not_enough(4, len(head), "MLIR magic")
        if head[:4] != meta.MAGIC:
            if not looks_like_text(head):
                raise pparse.UnsupportedFormatException("not MLIR bytecode or MLIR text")
            ctx._next_state(MlirText)
            return pparse.AGAIN
        try:
            version, pos = meta.decode_varint(head, 4)
        except Short:
            raise ctx.not_enough(len(head) + 1, len(head), "MLIR bytecode version")
        nul = head.find(b"\0", pos, pos + meta.MAX_PRODUCER)
        if nul < 0:
            if len(head) >= pos + meta.MAX_PRODUCER:
                raise pparse.UnsupportedFormatException("MLIR producer string is not terminated")
            raise ctx.not_enough(len(head) + 1, len(head), "MLIR producer string")
        value = node._value
        value.update(form="bytecode", version=version, producer=head[pos:nul].decode("utf-8", "replace"))
        value["header"] = dict(offset=0, length=nul + 1)
        if version > meta.MAX_VERSION:
            value["diagnostics"].append(f"bytecode version {version} is newer than {meta.MAX_VERSION}: tables left opaque")
        ctx.skip(nul + 1)
        ctx._next_state(MlirSectionHeader)
        return pparse.AGAIN


def looks_like_text(head: bytes) -> bool:
    sample = head[:4096]
    if b"\0" in sample:
        return False
    try:
        sample.decode("utf-8")
    except UnicodeDecodeError:
        try:
            sample[:-3].decode("utf-8")  # a multi-byte character cut by the window
        except UnicodeDecodeError:
            return False
    return True


def _section_header(buf: bytes, pos: int, at: int) -> Tuple[int, bool, int, Optional[int], int, int]:
    """Decode a section header at ``buf[pos]``, at extraction offset ``at``.

    Returns ``(id, has_align, length, align, pad, header_length)``. Alignment is
    relative to the extraction start (FORMAT §Primitive encodings).
    """
    c = Cursor(buf, pos)
    ident = c.byte()
    length = c.varint()
    align = None
    pad = 0
    if ident & 0x80:
        align = c.varint()
        if align == 0 or align & (align - 1) or align > meta.MAX_ALIGNMENT:
            raise ValueError(f"bad section alignment {align}")
        pad = (-(at + c.pos - pos)) % align
    return ident & 0x7F, bool(ident & 0x80), length, align, pad, c.pos - pos


class MlirSectionHeader(MlirState):
    def parse_data(self, node: pparse.Node) -> int:
        ctx = node.ctx()
        reader = ctx.reader()
        origin = reader.start()
        pos = reader.tell() - origin
        final = reader.final_length()
        value = node._value
        value["pending"] = None
        head = ctx.peek(1 + 9 + 9)
        if not head:
            # A complete module has every required section: if one is still missing at
            # the end of the data, the file is cut (and may grow), so stay resumable.
            if final is None or missing_sections(value):
                value["pending"] = region("opaque", "next section", pos, 0, "incomplete input")
                raise ctx.not_enough(1, 0, "MLIR section header")
            ctx._next_state(MlirTables)
            return pparse.AGAIN
        try:
            sid, _, length, align, pad, hlen = _section_header(head, 0, pos)
        except Short:
            # Truncation stays resumable even when the length is final (the file may grow).
            value["pending"] = region("opaque", "partial section header", pos, len(head), "incomplete input")
            raise ctx.not_enough(len(head) + 1, len(head), "MLIR section header")
        except ValueError as exc:
            return self._stop(node, pos, final, str(exc))
        if sid >= meta.NUM_SECTIONS:
            return self._stop(node, pos, final, f"unknown section id {sid}")
        if length > meta.MAX_SECTION:
            return self._stop(node, pos, final, f"section {sid} length {length} exceeds limit")
        end = pos + hlen + pad + length
        available = available_end(reader) - origin
        if end > available:
            value["pending"] = region("opaque", "partial section", pos, available - pos, "incomplete input")
            raise ctx.not_enough(end - pos, available - pos, "MLIR section")
        if pad:
            fill = ctx.peek_exact(hlen + pad, "MLIR section padding")[hlen:]
            if fill.count(meta.PAD_BYTE) != pad:
                return self._stop(node, pos, final, "section padding is not 0xCB")
            value["regions"].append(
                region("padding", "section alignment", pos + hlen, pad, "0xCB fill", align=align, fill=meta.PAD_BYTE)
            )
        info = dict(
            id=sid, name=meta.SECTION_NAMES[sid], header_offset=pos, offset=pos + hlen + pad,
            length=length, align=align, pad=pad,
        )
        if any(s["id"] == sid for s in value["sections"]):
            info["duplicate"] = True
            value["diagnostics"].append(f"duplicate section {sid} at {pos}: the first one is decoded")
        value["sections"].append(info)
        ctx.skip(end - pos)
        return pparse.AGAIN

    @staticmethod
    def _stop(node: pparse.Node, pos: int, final: Optional[int], reason: str) -> int:
        value = node._value
        value["diagnostics"].append(reason)
        value["regions"].append(region("opaque", "unparsed suffix", pos, None if final is None else final - pos, reason))
        node.ctx()._next_state(MlirTables)
        return pparse.AGAIN


# ----- root: queue the table nodes -----

TABLES = (
    (meta.STRING, "strings"),
    (meta.DIALECT, "dialects"),
    (meta.ATTR_TYPE_OFFSET, "attr_index"),
    (meta.RESOURCE_OFFSET, "resources"),
    (meta.PROPERTIES, "properties"),
)


def first_sections(value: dict) -> Dict[int, dict]:
    out: Dict[int, dict] = {}
    for info in value["sections"]:
        out.setdefault(info["id"], info)
    return out


def missing_sections(value: dict) -> List[int]:
    """Required section ids not seen yet (FORMAT §File map); none for unknown versions."""
    version = value["version"]
    if version > meta.MAX_VERSION:
        return []
    required = [meta.STRING, meta.DIALECT, meta.ATTR_TYPE, meta.ATTR_TYPE_OFFSET, meta.IR]
    if version >= meta.V_NATIVE_PROPERTIES:
        required.append(meta.PROPERTIES)
    seen = {info["id"] for info in value["sections"]}
    return [sid for sid in required if sid not in seen]


class MlirTables(MlirState):
    def parse_data(self, node: pparse.Node) -> int:
        ctx = node.ctx()
        value = node._value
        version = value["version"]
        sections = first_sections(value)
        if version > meta.MAX_VERSION:
            for info in value["sections"]:
                value["regions"].append(region(
                    "opaque", f"{info['name']} section", info["offset"], info["length"],
                    f"bytecode version {version} has no known layout",
                ))
            ctx._next_state(MlirFinish)
            return pparse.AGAIN
        missing = missing_sections(value)
        if missing:
            value["diagnostics"].append(f"missing sections {missing}")
        states = {
            meta.STRING: MlirStrings, meta.DIALECT: MlirDialects, meta.ATTR_TYPE_OFFSET: MlirAttrIndex,
            meta.RESOURCE_OFFSET: MlirResources, meta.PROPERTIES: MlirProperties,
        }
        for sid, key in TABLES:
            info = sections.get(sid)
            if info is None:
                continue
            fields: Dict[str, Any] = dict(version=version)
            if sid == meta.RESOURCE_OFFSET:
                res = sections.get(meta.RESOURCE)
                fields.update(aux_offset=res["offset"] if res else 0, aux_length=res["length"] if res else 0)
            value[key] = ctx.parser().new_node(
                node, reader=reader_at(node, info["offset"]), length=info["length"], state=states[sid],
                ctx_class=MlirContext, queue=True, required=True, **fields,
            )
        ctx._next_state(MlirEntries)
        return pparse.AGAIN


class MlirEntries(MlirState):
    def parse_data(self, node: pparse.Node) -> int:
        ctx = node.ctx()
        value = node._value
        sections = first_sections(value)
        info = sections.get(meta.ATTR_TYPE)
        if info is not None and all(k in value for k in ("strings", "dialects", "attr_index")):
            value["entries"] = ctx.parser().new_node(
                node, reader=reader_at(node, info["offset"]), length=info["length"], state=MlirAttrTypeEntries,
                ctx_class=MlirContext, queue=True, required=True, version=value["version"], value={},
            )
        info = sections.get(meta.IR)
        if info is not None:
            value["ir"] = ctx.parser().new_node(
                node, reader=reader_at(node, info["offset"]), length=info["length"], state=MlirBlockStart,
                ctx_class=MlirContext, queue=True, required=True, version=value["version"], isolated=True,
                lazy=True, num_blocks=1, cur_block=0, value=dict(offset=info["offset"], blocks=[], top=True),
            )
        ctx._next_state(MlirFinish)
        return pparse.AGAIN


# ----- table nodes (each reads its whole, already present, section) -----


class _Table(MlirState):
    """Read the node's section in one call and decode it in memory.

    The section walk already proved all bytes are present, so the decoder
    cannot stop half-way for more data.
    """

    def parse_data(self, node: pparse.Node) -> int:
        ctx = node.ctx()
        offset = ctx.tell() - origin_of(node)
        buf = ctx.read_exact(ctx.left(), "MLIR section")
        out: Dict[str, Any] = {"offset": offset, "length": len(buf)}
        node._value = out
        c = Cursor(buf)
        try:
            self.decode(node, c, out, offset)
            out["tiles"] = c.left() == 0
            if c.left():
                out["error"] = f"{c.left()} trailing bytes"
        except (Short, ValueError, IndexError) as exc:
            out["error"] = f"{type(exc).__name__}: {exc} at section byte {c.pos}"
            out["tiles"] = False
        return _complete(node)

    def decode(self, node: pparse.Node, c: Cursor, out: dict, offset: int) -> None:
        raise NotImplementedError


class MlirStrings(_Table):
    def decode(self, node, c, out, offset):
        n = c.count(2)
        sizes = [c.varint() for _ in range(n)]
        sizes.reverse()  # the size of the last string comes first
        strings: List[str] = []
        out["strings"] = strings
        for size in sizes:
            raw = c.take(size)
            if not raw.endswith(b"\0"):
                raise ValueError(f"string {len(strings)} is not NUL terminated")
            strings.append(raw[:-1].decode("utf-8", "replace"))


class MlirDialects(_Table):
    def decode(self, node, c, out, offset):
        version = node.ctx().version
        dialects: List[dict] = []
        out.update(dialects=dialects, op_names=[], op_count=None)
        for _ in range(c.count()):
            if version < meta.V_DIALECT_VERSIONING:
                dialects.append(dict(name=c.varint()))
                continue
            name, has_version = c.flagged()
            entry: Dict[str, Any] = dict(name=name)
            if has_version:
                sid, _, length, _, pad, hlen = _section_header(c.buf, c.pos, offset + c.pos)
                if sid != meta.DIALECT_VERSION:
                    raise ValueError(f"dialect version section has id {sid}")
                c.take(hlen)
                pad_bytes = c.take(pad)
                if pad_bytes.count(meta.PAD_BYTE) != pad:
                    raise ValueError("dialect version padding is not 0xCB")
                start = offset + c.pos
                raw = c.take(length)
                entry["version"] = dict(offset=start, length=length, raw=raw if length <= SMALL_RAW else None)
            dialects.append(entry)
        if version >= meta.V_ELIDE_BLOCK_ARG_LOC:
            out["op_count"] = c.varint()
        while c.left():
            dialect = c.varint()
            if dialect >= len(dialects):
                raise ValueError(f"op group dialect {dialect} out of range")
            for _ in range(c.count()):
                if version >= meta.V_NATIVE_PROPERTIES:
                    name, registered = c.flagged()
                    out["op_names"].append(dict(dialect=dialect, name=name, registered=registered))
                else:
                    out["op_names"].append(dict(dialect=dialect, name=c.varint(), registered=None))
        if out["op_count"] is not None and out["op_count"] != len(out["op_names"]):
            raise ValueError(f"op count {out['op_count']} != {len(out['op_names'])} op names")


class MlirAttrIndex(_Table):
    def decode(self, node, c, out, offset):
        num_attrs = c.count()
        num_types = c.count()
        if num_attrs + num_types > c.left():
            raise ValueError("attr/type counts exceed the offset section")
        cursor = 0
        for key, total in (("attrs", num_attrs), ("types", num_types)):
            entries: List[List[int]] = []
            out[key] = entries
            while len(entries) < total:
                dialect = c.varint()
                n = c.count()
                if len(entries) + n > total:
                    raise ValueError(f"{key} group overruns the declared count")
                for _ in range(n):
                    size, custom = c.flagged()
                    entries.append([dialect, int(custom), cursor, size])
                    cursor += size
        out["entries_length"] = cursor


class MlirProperties(_Table):
    def decode(self, node, c, out, offset):
        entries: List[dict] = []
        out["entries"] = entries
        for _ in range(c.count()):
            size = c.varint()
            start = offset + c.pos
            raw = c.take(size)
            entries.append(dict(offset=start, size=size, raw=raw if size <= SMALL_RAW else None))


class MlirResources(_Table):
    """Resource offset table; blob headers are read from the resource section."""

    def decode(self, node, c, out, offset):
        ctx = node.ctx()
        res_offset, res_length = ctx.aux_offset, ctx.aux_length
        resources: List[dict] = []
        out.update(resources=resources, section_offset=res_offset, section_length=res_length)
        cursor = 0
        external = c.count()
        index = 0
        while index < external or c.left():
            kind = "external" if index < external else "dialect"
            owner = c.varint()  # external: string index of the handler key; dialect: dialect index
            index += 1
            for _ in range(c.count(3)):
                key = c.varint()
                size = c.varint()
                rkind = c.byte()
                if cursor + size > res_length:
                    raise ValueError("resource entries overrun the resource section")
                entry = dict(
                    group=kind, owner=owner, key=key, kind=meta.RESOURCE_KINDS.get(rkind, rkind),
                    entry_offset=res_offset + cursor, entry_size=size,
                )
                if size:
                    self._entry(node, entry, rkind)
                resources.append(entry)
                cursor += size
        out["resource_tiles"] = cursor == res_length

    @staticmethod
    def _entry(node: pparse.Node, entry: dict, rkind: int) -> None:
        start, size = entry["entry_offset"], entry["entry_size"]
        head = reader_at(node, start).peek(min(size, 32))
        c = Cursor(head, 0, len(head))
        try:
            if rkind == 0:
                align = c.varint()
                length = c.varint()
                if align == 0 or align & (align - 1) or align > meta.MAX_ALIGNMENT:
                    raise ValueError(f"bad blob alignment {align}")
                pad = (-(start + c.pos)) % align
                if c.pos + pad + length != size:
                    raise ValueError("blob does not fill its resource entry")
                fill = reader_at(node, start + c.pos).peek(pad)
                if fill.count(meta.PAD_BYTE) != pad:
                    raise ValueError("blob padding is not 0xCB")
                blob = start + c.pos + pad
                entry.update(blob_align=align, blob_pad=pad, blob_offset=blob, blob_size=length)
                entry["data"] = node.ctx().parser().new_node(
                    node, reader=reader_at(node, blob), length=length, state=MlirBlob, ctx_class=MlirContext,
                )
            elif rkind == 1:
                entry["value"] = bool(c.byte())
            elif rkind == 2:
                entry["value_string"] = c.varint()
        except (Short, ValueError) as exc:
            entry["error"] = str(exc)


class MlirBlob(MlirState):
    """Raw bytes of a dense attribute or resource blob, read on demand."""

    def parse_data(self, node: pparse.Node) -> int:
        ctx = node.ctx()
        node._value = ctx.read_exact(ctx.left(), "MLIR blob")
        return _complete(node)


# ----- attr/type entries -----

BIG_ENTRY = 1 << 20  # entries above this are decoded from a 64-byte head (dense blobs)


class MlirAttrTypeEntries(MlirState):
    """Decode up to ``ENTRY_BATCH`` entries per step: types first, then attributes."""

    def parse_data(self, node: pparse.Node) -> int:
        ctx = node.ctx()
        root = ctx.parent()
        index = root._value["attr_index"].value
        value = node._value
        value.setdefault("attrs", [])
        value.setdefault("types", [])
        if "error" in index and not index.get("types") and not index.get("attrs"):
            value["error"] = "attr/type offset section unreadable"
            return _complete(node)
        strings = root._value["strings"].value.get("strings", [])
        dialects = root._value["dialects"].value.get("dialects", [])
        names = [strings[d["name"]] if d["name"] < len(strings) else None for d in dialects]
        start = ctx.reader().start()
        section = start - origin_of(node)
        length = ctx.reader().final_length()
        done = 0
        while done < meta.ENTRY_BATCH:
            phase = ctx.phase
            todo = index.get(phase, [])
            if ctx.next_entry >= len(todo):
                if phase == "attrs":
                    ctx.seek(start + (length or 0))
                    return _complete(node)
                ctx.phase, ctx.next_entry = "attrs", 0
                continue
            dialect, custom, offset, size = todo[ctx.next_entry]
            entry: Dict[str, Any] = dict(dialect=dialect, offset=section + offset, size=size)
            if offset + size > (length or 0):
                entry["error"] = "entry outside the attr/type section"
            else:
                ctx.seek(start + offset)
                head = ctx.peek_exact(size if size <= BIG_ENTRY else 64, "MLIR attr/type entry")
                name = names[dialect] if dialect < len(names) else None
                self._decode(node, entry, head, size, bool(custom), name, phase, section + offset, value["types"])
            value[phase].append(entry)
            ctx.next_entry += 1
            done += 1
        return pparse.AGAIN

    @staticmethod
    def _decode(node, entry, head, size, custom, dialect, phase, base, types) -> None:
        if not custom:
            nul = head.find(b"\0")
            if nul < 0 and size > len(head):
                entry["asm"] = head[:meta.MAX_ASM_TEXT].decode("utf-8", "replace")
                entry["asm_truncated"] = True
                return
            if nul < 0:
                entry["error"] = "textual entry is not NUL terminated"
                return
            entry["asm"] = head[:min(nul, meta.MAX_ASM_TEXT)].decode("utf-8", "replace")
            if nul > meta.MAX_ASM_TEXT:
                entry["asm_truncated"] = True
            if nul + 1 != size:
                entry["error"] = f"text ends at {nul + 1} of {size} bytes"
            return

        def scalar_of(tidx: int) -> Optional[str]:
            t = types[tidx] if 0 <= tidx < len(types) else None
            return t.get("scalar") if t else None

        c = Cursor(head, 0, size)
        try:
            if dialect == "builtin":
                entry.update(meta.decode_builtin_type(c) if phase == "types" else meta.decode_builtin_attr(c, base, scalar_of))
            elif dialect == "vhlo":
                entry.update(meta.decode_vhlo_type(c) if phase == "types" else meta.decode_vhlo_attr(c, base))
            else:
                entry["opaque"] = True
                if size <= 64:
                    entry["raw"] = head[:size]
                return
        except Short:
            entry["error"] = "entry ends inside a value" if size <= len(head) else "entry header too large"
            return
        except ValueError as exc:
            entry["opaque"] = True
            entry["reason"] = str(exc)
            if size <= 64:
                entry["raw"] = head[:size]
            return
        if c.pos != size:
            entry["error"] = f"decoded {c.pos} of {size} bytes"
        if "blob_offset" in entry:
            entry["data"] = node.ctx().parser().new_node(
                node, reader=reader_at(node, entry["blob_offset"]), length=entry["blob_len"], state=MlirBlob,
                ctx_class=MlirContext,
            )


# ----- IR: blocks, ops, regions -----


def _window(ctx: Any, decode: Callable[[Cursor], Any]) -> Tuple[Any, int]:
    """Decode from a growing peek window; the bytes are present, so a short window means malformed."""
    left = ctx.left()
    n = min(64, left)
    while True:
        buf = ctx.peek_exact(n, "MLIR IR")
        try:
            c = Cursor(buf, 0, len(buf))
            c.bound = left
            return decode(c), c.pos
        except Short:
            if n >= left:
                raise ValueError("IR ends inside a record")
            n = min(left, n * 4)


def _count(c: Cursor, minimum: int = 1) -> int:
    n = c.varint()
    if n * minimum > getattr(c, "bound", c.end) - c.pos:
        raise ValueError(f"count {n} exceeds the IR bytes left")
    return n


def _stop(node: pparse.Node, reason: str) -> int:
    ctx = node.ctx()
    value = node._value
    value["stopped"] = reason
    left = ctx.left()
    if left:
        value["opaque"] = region("opaque", "unparsed IR", ctx.tell() - origin_of(node), left, reason)
        if ctx.lazy:
            ctx.skip(left)
    return _complete(node, advance_parent=not ctx.lazy)


class MlirRegionStart(MlirState):
    def parse_data(self, node: pparse.Node) -> int:
        ctx = node.ctx()
        node._value.setdefault("blocks", [])
        node._value["offset"] = ctx.tell() - origin_of(node)

        def decode(c: Cursor) -> Tuple[int, Optional[int]]:
            blocks = _count(c, 1)
            return blocks, (c.varint() if blocks else None)

        try:
            (blocks, values), used = _window(ctx, decode)
        except ValueError as exc:
            return _stop(node, str(exc))
        ctx.skip(used)
        node._value["num_values"] = values
        if not blocks:
            return _finish_region(node)
        ctx.num_blocks, ctx.cur_block = blocks, 0
        ctx._next_state(MlirBlockStart)
        return pparse.AGAIN


def _finish_region(node: pparse.Node) -> int:
    ctx = node.ctx()
    if ctx.lazy and ctx.left():
        node._value["trailing"] = ctx.left()
    return _complete(node, advance_parent=not ctx.lazy)


class MlirBlockStart(MlirState):
    def parse_data(self, node: pparse.Node) -> int:
        ctx = node.ctx()
        version = ctx.version

        def decode(c: Cursor) -> Tuple[int, List[List[Optional[int]]], int]:
            header = c.varint()
            ops, has_args = header >> 1, header & 1
            args: List[List[Optional[int]]] = []
            orders = 0
            if has_args:
                for _ in range(_count(c, 1)):
                    if version >= meta.V_ELIDE_BLOCK_ARG_LOC:
                        type_index, has_loc = c.flagged()
                        args.append([type_index, c.varint() if has_loc else None])
                    else:
                        args.append([c.varint(), c.varint()])
                if version >= meta.V_USE_LIST_ORDERING:
                    orders = c.byte()
            return ops, args, orders

        try:
            (ops, args, orders), used = _window(ctx, decode)
        except ValueError as exc:
            return _stop(node, str(exc))
        if orders:
            return _stop(node, "block argument use-list orders are not decoded")
        if ops * 2 > ctx.left() - used:
            return _stop(node, f"block op count {ops} exceeds the IR bytes left")
        ctx.skip(used)
        node._value["blocks"].append(dict(args=args, ops=[]))
        ctx.ops_left = ops
        ctx._next_state(MlirOp)
        return pparse.AGAIN


class MlirOp(MlirState):
    def parse_data(self, node: pparse.Node) -> int:
        ctx = node.ctx()
        if ctx.ops_left == 0:
            ctx.cur_block += 1
            if ctx.cur_block < ctx.num_blocks:
                ctx._next_state(MlirBlockStart)
                return pparse.AGAIN
            return _finish_region(node)
        offset = ctx.tell() - origin_of(node)

        def decode(c: Cursor) -> dict:
            op: Dict[str, Any] = dict(offset=offset, name=c.varint())
            mask = c.byte()
            op.update(mask=mask, loc=c.varint())
            if mask & meta.OP_HAS_ATTRS:
                op["attrs"] = c.varint()
            if mask & meta.OP_HAS_PROPERTIES:
                op["props"] = c.varint()  # properties index (registered, v5+) or dictionary attr
            if mask & meta.OP_HAS_RESULTS:
                op["results"] = [c.varint() for _ in range(_count(c))]
            if mask & meta.OP_HAS_OPERANDS:
                op["operands"] = [c.varint() for _ in range(_count(c))]
            if mask & meta.OP_HAS_SUCCESSORS:
                op["successors"] = [c.varint() for _ in range(_count(c))]
            if mask & meta.OP_HAS_USE_LIST_ORDERS:
                op["use_list_orders"] = True
                return op
            if mask & meta.OP_HAS_REGIONS:
                n, isolated = c.flagged()
                if n > getattr(c, "bound", c.end) - c.pos:
                    raise ValueError(f"region count {n} exceeds the IR bytes left")
                op.update(num_regions=n, isolated=isolated, regions=[])
            return op

        try:
            op, used = _window(ctx, decode)
        except ValueError as exc:
            return _stop(node, str(exc))
        if op.get("use_list_orders"):
            return _stop(node, "op use-list orders are not decoded")
        ctx.skip(used)
        node._value["blocks"][-1]["ops"].append(op)
        ctx.ops_left -= 1
        if op.get("num_regions"):
            ctx.regions_left = op["num_regions"]
            ctx.region_isolated = op["isolated"]
            ctx._next_state(MlirOpRegions)
        return pparse.AGAIN


class MlirOpRegions(MlirState):
    """Start one region of the last op per step."""

    def parse_data(self, node: pparse.Node) -> int:
        ctx = node.ctx()
        op = node._value["blocks"][-1]["ops"][-1]
        regions = op["regions"]
        if regions and not regions[-1].ctx().lazy:
            stopped = regions[-1].value.get("stopped")  # a required child: already loaded
            if stopped:
                return _stop(node, f"nested region stopped: {stopped}")
        if ctx.regions_left == 0:
            ctx._next_state(MlirOp)
            return pparse.AGAIN
        parser = ctx.parser()
        isolated = ctx.region_isolated
        if isolated and ctx.version >= meta.V_LAZY_LOADING:
            pos = ctx.tell() - origin_of(node)
            try:
                head = ctx.peek_exact(min(19, ctx.left()), "MLIR region section")
                sid, _, length, _, pad, hlen = _section_header(head, 0, pos)
            except (Short, ValueError) as exc:
                return _stop(node, f"bad region section: {exc}")
            if sid != meta.IR:
                return _stop(node, f"isolated region section has id {sid}")
            if hlen + pad + length > ctx.left():
                return _stop(node, "region section overruns its parent")
            if pad and ctx.peek_exact(hlen + pad)[hlen:].count(meta.PAD_BYTE) != pad:
                return _stop(node, "region section padding is not 0xCB")
            child = parser.new_node(
                node, reader=reader_at(node, pos + hlen + pad), length=length, state=MlirRegionStart,
                ctx_class=MlirContext, queue=True, version=ctx.version, isolated=True, lazy=True,
                value=dict(section=dict(header_offset=pos, offset=pos + hlen + pad, length=length, pad=pad)),
            )
            ctx.skip(hlen + pad + length)
        else:
            child = parser.new_node(
                node, length=ctx.left(), state=MlirRegionStart, ctx_class=MlirContext, queue=True, required=True,
                version=ctx.version, isolated=isolated, lazy=False, value={},
            )
        regions.append(child)
        ctx.regions_left -= 1
        return pparse.AGAIN


# ----- root: tensors, provenance, coverage -----


class MlirFinish(MlirState):
    def parse_data(self, node: pparse.Node) -> int:
        from thirdparty.pparse.lazy.mlir import model

        model.finish_root(node)
        ctx = node.ctx()
        ctx._next_state(MlirComplete)
        return pparse.ASCEND


# ----- text form -----


class MlirText(MlirState):
    def parse_data(self, node: pparse.Node) -> int:
        from thirdparty.pparse.lazy.mlir import model

        ctx = node.ctx()
        _, _, size = source_window(ctx.parser().source())
        head = ctx.peek(64 << 10)
        node._value.update(model.text_summary(head, size))
        ctx._next_state(MlirComplete)
        return pparse.ASCEND
