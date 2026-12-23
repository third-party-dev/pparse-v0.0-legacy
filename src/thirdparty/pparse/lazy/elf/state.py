"""Resumable ELF states. Child readers and all reported offsets are extraction-relative
except for the underlying pparse cursors, which use absolute data offsets.
"""

from __future__ import annotations

from typing import Any, Optional

import thirdparty.pparse.lib as pparse
from thirdparty.pparse.lazy.cuda_fatbin.container import discover_section
from thirdparty.pparse.lazy.elf import meta
from thirdparty.pparse.lazy.elf.node import ElfContext
from thirdparty.pparse.lib.memory import admit

BATCH = 256
STRING_CHUNK = 4096
# Cursor and file APIs use signed offsets.
MAX_END = (1 << 63) - 1


class Bad(ValueError):
    """An invalid record, reference, or byte range."""


def _problem(ctx: ElfContext, what: str, offset: int, reason: Any) -> None:
    ctx.problems.append({"what": what, "offset": offset, "reason": str(reason)})


def _size(ctx: ElfContext) -> Optional[int]:
    window = ctx.parser().window()
    end = window.end()
    return None if end is None else end - window.start


def _bounds(ctx: ElfContext, address: int, size: int) -> None:
    window = ctx.parser().window()
    limit = _size(ctx)
    if min(address, size) < 0 or window.start + address + size > MAX_END:
        raise Bad(f"invalid file range ({address}, {size})")
    if limit is not None and address + size > limit:
        # A local file at EOF can be resumed with XML allow_append. Keep a partial
        # map and the diagnostic, then retry the map if the extraction grows.
        if (
            isinstance(window.data, (pparse.FileData, pparse.LazyFileData, pparse.FileMmapData))
            and window.start + limit == window.data.length
        ):
            ctx.work["short"] = limit
        raise Bad(f"range ({address}, {size}) is outside the extraction of {limit} bytes")


def _wait(ctx: ElfContext, address: int, size: int, available: int, what: str) -> pparse.EndOfDataException:
    position = ctx.parser().window().start + address
    return pparse.EndOfDataException(
        f"Not enough data for ELF {what} at {position} (need {size}, have {available})",
        offset=position,
        needed=size,
        available=available,
    )


def _read(ctx: ElfContext, address: int, size: int, what: str) -> bytes:
    window = ctx.parser().window()
    if min(address, size) < 0 or window.start + address + size > MAX_END:
        raise Bad(f"invalid read range ({address}, {size})")
    admit(size, what)
    data = window.read(window.start + address, size)
    if len(data) != size:
        raise _wait(ctx, address, size, len(data), what)
    return data


def _layout(ctx: ElfContext, kind: str) -> Any:
    return meta.LAYOUTS[ctx.bits, ctx.order][kind]


def _record(ctx: ElfContext, kind: str, address: int) -> tuple:
    layout = _layout(ctx, kind)
    return layout.unpack(_read(ctx, address, layout.size, kind))


def _batch(ctx: ElfContext, kind: str) -> list[tuple]:
    layout = _layout(ctx, kind)
    count = min(BATCH, ctx.count - ctx.done) if ctx.entsize == layout.size else 1
    address = ctx.address + ctx.done * ctx.entsize
    return list(layout.iter_unpack(_read(ctx, address, count * layout.size, kind)))


def _string(ctx: ElfContext, offset: int) -> str:
    if not ctx.strtab:
        if offset == 0:
            return ""
        raise Bad("missing string table")
    address, size = ctx.strtab
    if offset >= size:
        if offset == size == 0:
            return ""
        raise Bad(f"string offset {offset} is outside its table")
    parser = ctx.parser()
    table = address, size
    key = address, size, offset
    if key in parser._strings:
        return parser._strings[key]
    if offset >= parser._unterminated.get(table, size):
        raise Bad(f"unterminated string at table offset {offset}")

    pos = offset
    parts = []
    while pos < size:
        block_at, within = divmod(pos, STRING_CHUNK)
        start = block_at * STRING_CHUNK
        block_key = address, size, start
        chunk = parser._string_blocks.get(block_key)
        if chunk is None:
            chunk = _read(ctx, address + start, min(STRING_CHUNK, size - start), "string table")
            if len(parser._string_blocks) >= 64:
                parser._string_blocks.clear()
            parser._string_blocks[block_key] = chunk
        end = chunk.find(b"\0", within)
        if end >= 0:
            parts.append(chunk[within:end])
            admit(start + end - offset, "ELF string")
            result = b"".join(parts).decode("utf-8", "replace")
            if len(parser._strings) >= 4096:
                parser._strings.clear()
            if len(result) <= STRING_CHUNK:
                parser._strings[key] = result
            return result
        parts.append(chunk[within:])
        pos = start + len(chunk)
    if len(parser._unterminated) >= 64:
        parser._unterminated.clear()
    parser._unterminated[table] = offset
    raise Bad(f"unterminated string at table offset {offset}")


def _string_range(ctx: ElfContext, sections: list, index: int) -> list[int]:
    if not 0 < index < len(sections) or sections[index]["sh_type"] != meta.SHT_STRTAB:
        raise Bad(f"invalid string table index {index}")
    section = sections[index]
    if section["sh_flags"] & meta.SHF_COMPRESSED:
        raise Bad(f"string table {index} is compressed")
    address, size = section["sh_offset"], section["sh_size"]
    _bounds(ctx, address, size)
    return [address, size]


def _child(node: pparse.Node, address: int, size: int, kind: str, state: type, **kwargs: Any) -> pparse.Node:
    ctx = node.ctx()
    window = ctx.parser().window()
    return ctx.parser().new_node(
        node,
        reader=window.data.open(window.start + address),
        length=size,
        state=state,
        address=address,
        size=size,
        kind=kind,
        bits=ctx.bits,
        order=ctx.order,
        **kwargs,
    )


def _values(node: pparse.Node, key: str) -> list:
    child = node._value.get(key)
    return child._value if child is not None else []


def _table_extent(ctx: ElfContext, kind: str, address: int, count: int, stride: int) -> int:
    if not address or stride < _layout(ctx, kind).size:
        raise Bad(f"invalid table offset or entry size {stride}")
    size = count * stride
    _bounds(ctx, address, size)
    return size


def load_range(segments: list, address: int, size: int) -> Optional[tuple[int, int]]:
    """Map an address through PT_LOAD, returning offset and available file bytes."""
    for segment in segments:
        if segment["p_type"] != meta.PT_LOAD or not segment["file_valid"]:
            continue
        delta = address - segment["p_vaddr"]
        if 0 <= delta < segment["p_filesz"] and size <= segment["p_filesz"] - delta:
            return segment["p_offset"] + delta, segment["p_filesz"] - delta
    return None


class ElfParsingState(pparse.State):
    """Base class of ELF parser states."""


class ElfParsingComplete(ElfParsingState, pparse.CompleteState):
    """The node's position and value are final."""


def _done(ctx: ElfContext) -> int:
    ctx._next_state(ElfParsingComplete)
    return pparse.ASCEND


class ElfParsingHeader(ElfParsingState):
    def parse_data(self, node: pparse.Node) -> int:
        ctx = node.ctx()
        window = ctx.parser().window()
        magic = window.read(window.start, len(meta.MAGIC))
        if len(magic) < len(meta.MAGIC) and meta.MAGIC.startswith(magic):
            raise _wait(ctx, 0, len(meta.MAGIC), len(magic), "magic")
        if magic != meta.MAGIC:
            raise pparse.UnsupportedFormatException("no ELF magic", offset=window.start)
        ident = _read(ctx, 0, 6, "identification")
        try:
            bits, order = meta.encoding(ident)
        except ValueError as error:
            raise pparse.UnsupportedFormatException(str(error), offset=window.start) from None
        layout = meta.LAYOUTS[bits, order]["header"]
        fields = meta.header(_read(ctx, 0, layout.size, "header"), bits, order)
        ctx.bits, ctx.order = bits, order
        ctx.problems = []
        ctx.work = {}
        node._value = {
            "header": fields,
            "program_headers": None,
            "section_headers": None,
            "sections": [],
            "problems": [],
            "metadata": {},
        }
        for reason in meta.header_problems(fields):
            _problem(ctx, "header", 0, reason)
        if not meta.version_supported(fields):
            return _done(ctx)
        ctx._next_state(ElfParsingNumbering)
        return pparse.AGAIN


class ElfParsingNumbering(ElfParsingState):
    def parse_data(self, node: pparse.Node) -> int:
        ctx = node.ctx()
        header = node._value["header"]
        phnum, shnum, names = (header[key] for key in ("e_phnum", "e_shnum", "e_shstrndx"))
        extended = phnum == meta.PN_XNUM or names == meta.SHN_XINDEX or (shnum == 0 and header["e_shoff"])
        if extended:
            try:
                at = header["e_shoff"]
                _table_extent(ctx, "section_headers", at, 1, header["e_shentsize"])
                zero = meta.section(_record(ctx, "section_headers", at))
                if zero["sh_type"] != meta.SHT_NULL:
                    raise Bad("section header zero is not SHT_NULL")
            except Bad as error:
                _problem(ctx, "extended numbering", header["e_shoff"], error)
                zero = {"sh_info": 0, "sh_size": 0, "sh_link": 0}
            if phnum == meta.PN_XNUM:
                phnum = zero["sh_info"]
            if shnum == 0:
                shnum = zero["sh_size"]
            if names == meta.SHN_XINDEX:
                names = zero["sh_link"]
        header.update(phnum=phnum, shnum=shnum, shstrndx=names)
        ctx._next_state(ElfParsingTables)
        return pparse.AGAIN


class ElfParsingTables(ElfParsingState):
    def parse_data(self, node: pparse.Node) -> int:
        ctx = node.ctx()
        header = node._value["header"]
        tables = (
            ("program_headers", "ph", ElfParsingProgramHeaders),
            ("section_headers", "sh", ElfParsingSectionHeaders),
        )
        children = {}
        for kind, prefix, state in tables:
            address, stride = (header[f"e_{prefix}{key}"] for key in ("off", "entsize"))
            count = header[prefix + "num"]
            if not count:
                if address:
                    _problem(ctx, kind, address, "table offset with no entries")
                continue
            try:
                size = _table_extent(ctx, kind, address, count, stride)
            except Bad as error:
                _problem(ctx, kind, address, error)
                continue
            children[kind] = _child(
                node,
                address,
                size,
                kind,
                state,
                value=[],
                count=count,
                entsize=stride,
                index=header["shstrndx"],
            )
        node._value.update(children)
        for child in children.values():
            ctx.queue(child, required=True)
        ctx._next_state(ElfParsingSectionSetup)
        return pparse.AGAIN


class ElfParsingProgramHeaders(ElfParsingState):
    def parse_data(self, node: pparse.Node) -> int:
        ctx = node.ctx()
        if ctx.done == ctx.count:
            return _done(ctx)
        records = _batch(ctx, ctx.kind)
        for i, fields in enumerate(records, ctx.done):
            item = meta.program(fields, ctx.bits)
            item.update(index=i, file_valid=True)
            offset, size = item["p_offset"], item["p_filesz"]
            try:
                if item["p_type"] != 0 and size:
                    _bounds(ctx, offset, size)
                if item["p_type"] in (meta.PT_LOAD, meta.PT_TLS) and size > item["p_memsz"]:
                    raise Bad("p_filesz exceeds p_memsz")
            except Bad as error:
                item["file_valid"] = False
                _problem(ctx, ctx.kind, ctx.address + i * ctx.entsize, error)
            node._value.append(item)
        ctx.done += len(records)
        return pparse.AGAIN


class ElfParsingSectionHeaders(ElfParsingState):
    def parse_data(self, node: pparse.Node) -> int:
        ctx = node.ctx()
        if ctx.done == ctx.count:
            if ctx.index:
                try:
                    ctx.strtab = _string_range(ctx, node._value, ctx.index)
                except Bad as error:
                    _problem(ctx, "section names", ctx.address, error)
                else:
                    ctx.done = 0
                    ctx._next_state(ElfParsingSectionNames)
                    return pparse.AGAIN
            elif any(item["sh_name"] for item in node._value):
                _problem(ctx, "section names", ctx.address, "nonzero name offsets without a section name table")
            return _done(ctx)
        records = _batch(ctx, ctx.kind)
        for index, fields in enumerate(records, ctx.done):
            item = meta.section(fields)
            item.update(index=index, file_valid=index != 0 and item["sh_type"] not in (meta.SHT_NULL, meta.SHT_NOBITS))
            if index == 0 and item["sh_type"] != meta.SHT_NULL:
                _problem(ctx, ctx.kind, ctx.address, "section header zero is not SHT_NULL")
            if item["file_valid"]:
                try:
                    _bounds(ctx, item["sh_offset"], item["sh_size"])
                except Bad as error:
                    item["file_valid"] = False
                    _problem(ctx, ctx.kind, ctx.address + index * ctx.entsize, error)
            node._value.append(item)
        ctx.done += len(records)
        return pparse.AGAIN


class ElfParsingSectionNames(ElfParsingState):
    def parse_data(self, node: pparse.Node) -> int:
        ctx = node.ctx()
        if ctx.done == ctx.count:
            return _done(ctx)
        item = node._value[ctx.done]
        try:
            name = item["sh_name"]
            item["name"] = _string(ctx, name) if name else ""
        except Bad as error:
            _problem(ctx, "section name", ctx.address + ctx.done * ctx.entsize, error)
        ctx.done += 1
        return pparse.AGAIN


class ElfParsingSectionSetup(ElfParsingState):
    def parse_data(self, node: pparse.Node) -> int:
        ctx = node.ctx()
        sections = _values(node, "section_headers")
        for key in ("program_headers", "section_headers"):
            child = node._value[key]
            if child is not None:
                ctx.problems.extend(child.ctx().problems)
                if "short" in child.ctx().work:
                    ctx.work["short"] = child.ctx().work["short"]
        # Collect index tables once, even if the file contains many symbol tables.
        index_tables = {}
        furthest = 0
        ranges = sorted(
            (item["sh_offset"], item["sh_size"], item["index"])
            for item in sections
            if item["file_valid"] and item["sh_size"]
        )
        for address, size, index in ranges:
            if address < furthest:
                _problem(ctx, "section", address, f"overlapping section {index}")
            furthest = max(furthest, address + size)
        for item in sections:
            if item["sh_type"] == meta.SHT_SYMTAB_SHNDX and item["file_valid"]:
                link = item["sh_link"]
                if not 0 < link < len(sections) or sections[link]["sh_type"] not in (meta.SHT_SYMTAB, meta.SHT_DYNSYM):
                    _problem(ctx, "symbol indices", item["sh_offset"], f"invalid symbol table index {link}")
                elif link in index_tables:
                    _problem(ctx, "symbol indices", item["sh_offset"], f"duplicate table for section {link}")
                else:
                    index_tables[link] = item["index"]
        ctx.work["index_tables"] = index_tables
        ctx.done = 0
        ctx._next_state(ElfParsingSections)
        return pparse.AGAIN


class ElfParsingSections(ElfParsingState):
    def parse_data(self, node: pparse.Node) -> int:
        ctx = node.ctx()
        sections = _values(node, "section_headers")
        if ctx.done == len(sections):
            ctx.work.pop("index_tables", None)
            ctx._next_state(ElfParsingInterpreter)
            return pparse.AGAIN
        item = sections[ctx.done]
        if item["file_valid"]:
            self._section(node, sections, item)
        ctx.done += 1
        return pparse.AGAIN

    @staticmethod
    def _section(node: pparse.Node, sections: list, item: dict) -> None:
        ctx = node.ctx()
        address, size, index = (item[key] for key in ("sh_offset", "sh_size", "index"))
        kind, state = "bytes", ElfParsingBytes
        options: dict[str, Any] = {}
        try:
            if item["sh_flags"] & meta.SHF_COMPRESSED:
                layout = _layout(ctx, "compression")
                if size < layout.size:
                    raise Bad("truncated compression header")
                fields = _record(ctx, "compression", address)
                item["compression"] = dict(zip(("type", "size", "alignment"), (fields[0], *fields[-2:])))
            elif item["sh_type"] in (meta.SHT_SYMTAB, meta.SHT_DYNSYM, meta.SHT_DYNAMIC):
                kind = "dynamic" if item["sh_type"] == meta.SHT_DYNAMIC else "symtab"
                stride = item["sh_entsize"]
                if stride < _layout(ctx, kind).size or size % stride:
                    raise Bad(f"invalid entry size {stride} for {size} bytes")
                strtab = _string_range(ctx, sections, item["sh_link"])
                count = size // stride
                shndx = []
                linked = ctx.work["index_tables"].get(index)
                if linked is not None:
                    indices = sections[linked]
                    if (
                        indices["sh_flags"] & meta.SHF_COMPRESSED
                        or indices["sh_entsize"] != 4
                        or indices["sh_size"] != count * 4
                    ):
                        _problem(ctx, "symbol indices", indices["sh_offset"], "invalid extended-index table layout")
                    else:
                        shndx = [indices["sh_offset"], indices["sh_size"]]
                state = ElfParsingDynamic if kind == "dynamic" else ElfParsingSymbols
                options.update(count=count, entsize=stride, strtab=strtab, shndx=shndx, section_count=len(sections))
            elif item["sh_type"] == meta.SHT_NOTE:
                kind, state = "notes", ElfParsingNotes
                options["alignment"] = 8 if item["sh_addralign"] == 8 else 4
            elif item["sh_type"] == meta.SHT_PROGBITS and item["name"] == ".comment":
                kind, state = "comment", ElfParsingComment
            elif item["sh_type"] == meta.SHT_PROGBITS and item["name"] == ".nv_fatbin":
                discover_section(ctx.parser().source(), lambda at, n: _read(ctx, at, n, "ELF CUDA section"),
                                 address, size)
            elif item["sh_type"] == meta.SHT_STRTAB:
                kind = "strtab"
        except Bad as error:
            _problem(ctx, "section contents", address, error)
            kind = "bytes"
        child = _child(node, address, size, kind, state, index=index, **options)
        node._value["sections"].append(child)


class ElfParsingInterpreter(ElfParsingState):
    def parse_data(self, node: pparse.Node) -> int:
        ctx = node.ctx()
        segment = next(
            (
                item
                for item in _values(node, "program_headers")
                if item["p_type"] == meta.PT_INTERP and item["file_valid"] and item["p_filesz"]
            ),
            None,
        )
        header = node._value["header"]
        metadata = {
            key: header[field]
            for key, field in (
                ("machine", "machine_name"),
                ("type", "type_name"),
                ("os_abi", "os_abi"),
                ("flags", "e_flags"),
            )
        }
        if segment is not None:
            address, size = segment["p_offset"], segment["p_filesz"]
            # PT_INTERP is a pathname and must end within its segment.
            ctx.strtab = [address, size]
            try:
                metadata["interpreter"] = _string(ctx, 0)
            except Bad as error:
                _problem(ctx, "interpreter", address, error)
            ctx.strtab = []
        node._value["metadata"] = metadata
        ctx.done = 0
        ctx._next_state(ElfParsingFallback if not _values(node, "section_headers") else ElfParsingQueue)
        return pparse.AGAIN


class ElfParsingQueue(ElfParsingState):
    def parse_data(self, node: pparse.Node) -> int:
        ctx = node.ctx()
        if ctx.done == 0:
            node._value["problems"] = list(ctx.problems)
        sections = node._value["sections"]
        if ctx.done == len(sections):
            ctx._next_state(ElfParsingFinish)
        else:
            child = sections[ctx.done]
            if child.ctx().kind not in ("bytes", "strtab") and not child.is_complete():
                ctx.queue(child)
            ctx.done += 1
        return pparse.AGAIN


class ElfParsingFinish(ElfParsingState):
    def parse_data(self, node: pparse.Node) -> int:
        ctx = node.ctx()
        if "short" in ctx.work:
            ctx._next_state(ElfParsingAwaitAppend)
            return pparse.AGAIN
        return _done(ctx)


class ElfParsingAwaitAppend(ElfParsingState):
    def parse_data(self, node: pparse.Node) -> int:
        ctx = node.ctx()
        old = ctx.work["short"]
        size = _size(ctx)
        if size is None or size <= old:
            raise _wait(ctx, old, 1, 0, "ranges past the current end")
        ctx._next_state(ElfParsingHeader)
        return pparse.AGAIN


class ElfParsingBytes(ElfParsingState):
    def parse_data(self, node: pparse.Node) -> int:
        ctx = node.ctx()
        node._value = _read(ctx, ctx.address, ctx.size, ctx.kind)
        return _done(ctx)


class ElfParsingSymbols(ElfParsingState):
    def parse_data(self, node: pparse.Node) -> int:
        ctx = node.ctx()
        if node._value is pparse.UNLOADED_VALUE:
            node._value = []
        if ctx.done == ctx.count:
            return _done(ctx)
        if ctx.done == 0:
            # Plain dictionaries and their integer values dominate the cost.
            admit(ctx.count * 600, "ELF symbol entries")
        records = _batch(ctx, ctx.kind)
        values = []
        problems = []
        for index, fields in enumerate(records, ctx.done):
            symbol = meta.symbol(fields, ctx.bits)
            symbol["index"] = index
            errors = []
            try:
                name = symbol["st_name"]
                symbol["name"] = _string(ctx, name) if name else ""
            except Bad as error:
                symbol["name"] = ""
                errors.append(str(error))
            shndx = symbol["shndx"]
            if shndx == meta.SHN_XINDEX:
                try:
                    if not ctx.shndx or index * 4 + 4 > ctx.shndx[1]:
                        raise Bad("missing extended section index")
                    (shndx,) = _record(ctx, "word", ctx.shndx[0] + index * 4)
                    if not 0 < shndx < ctx.section_count:
                        raise Bad(f"invalid extended section index {shndx}")
                    symbol.update(shndx=shndx, extended_index=True)
                except Bad as error:
                    errors.append(str(error))
            elif ctx.section_count and ctx.section_count <= shndx < meta.SHN_LORESERVE:
                errors.append(f"invalid section index {shndx}")
            for reason in errors:
                problems.append({"what": "symbol", "offset": ctx.address + index * ctx.entsize, "reason": reason})
            values.append(symbol)
        node._value.extend(values)
        ctx.problems.extend(problems)
        ctx.done += len(records)
        return pparse.AGAIN


class ElfParsingDynamic(ElfParsingState):
    def parse_data(self, node: pparse.Node) -> int:
        ctx = node.ctx()
        if node._value is pparse.UNLOADED_VALUE:
            node._value = []
        if ctx.done == ctx.count:
            _problem(ctx, ctx.kind, ctx.address, "missing DT_NULL")
            return _done(ctx)
        records = _batch(ctx, ctx.kind)
        values = []
        problems = []
        for index, (tag, value) in enumerate(records, ctx.done):
            item = {"tag": tag, "value": value, "tag_name": meta.DYNAMIC.get(tag, str(tag))}
            values.append(item)
            if tag == meta.DT_NULL:
                break
            if tag in meta.STRING_TAGS:
                try:
                    if not ctx.strtab:
                        raise Bad("missing dynamic string table")
                    item["string"] = _string(ctx, value)
                except Bad as error:
                    problems.append(
                        {"what": "dynamic string", "offset": ctx.address + index * ctx.entsize, "reason": str(error)}
                    )
        node._value.extend(values)
        ctx.problems.extend(problems)
        ctx.done += len(values)
        return _done(ctx) if values[-1]["tag"] == meta.DT_NULL else pparse.AGAIN


class ElfParsingNotes(ElfParsingState):
    def parse_data(self, node: pparse.Node) -> int:
        ctx = node.ctx()
        if node._value is pparse.UNLOADED_VALUE:
            node._value = []
        pos = ctx.address + ctx.done
        if ctx.done == ctx.size:
            return _done(ctx)
        try:
            header_size = _layout(ctx, "note").size
            remaining = ctx.size - ctx.done
            if remaining < header_size:
                raise Bad("truncated note header")
            namesz, descsz, kind = _record(ctx, "note", pos)
            mask = ctx.alignment - 1
            desc_at = (header_size + namesz + mask) & ~mask
            end = (desc_at + descsz + mask) & ~mask
            if end > remaining:
                raise Bad("note name, descriptor, or alignment extends past the section")
            payload = _read(ctx, pos + header_size, desc_at + descsz - header_size, "note payload")
        except Bad as error:
            _problem(ctx, "note", pos, error)
            return _done(ctx)
        name = payload[:namesz].rstrip(b"\0").decode("utf-8", "replace")
        desc = payload[desc_at - header_size :]
        item = {"name": name, "type": kind, "desc": desc, "offset": pos, "length": end}
        if name == "GNU":
            item["type_name"] = meta.GNU_NOTES.get(kind, str(kind))
            if kind == 3:
                item["build_id"] = desc.hex()
        node._value.append(item)
        ctx.done += end
        return pparse.AGAIN


class ElfParsingComment(ElfParsingState):
    def parse_data(self, node: pparse.Node) -> int:
        ctx = node.ctx()
        if node._value is pparse.UNLOADED_VALUE:
            node._value = []
        if ctx.done == ctx.size:
            tail = b"".join(ctx.work.pop("tail", []))
            if tail:
                _problem(ctx, "comment", ctx.address + ctx.done - len(tail), "unterminated string")
                node._value.append(tail.decode("utf-8", "replace"))
            return _done(ctx)
        chunk = _read(ctx, ctx.address + ctx.done, min(STRING_CHUNK, ctx.size - ctx.done), "comment")
        parts = chunk.split(b"\0")
        tail = ctx.work.setdefault("tail", [])
        tail.append(parts[0])
        if len(parts) > 1:
            parts[0] = b"".join(tail)
            ctx.work["tail"] = [parts.pop()]
            node._value.extend(part.decode("utf-8", "replace") for part in parts if part)
        ctx.done += len(chunk)
        return pparse.AGAIN


def provenance(value: dict) -> dict:
    """Metadata from parsed contents. Does not load a section."""
    result = {
        key: item
        for key, item in value["metadata"].items()
        if key
        in (
            "machine",
            "type",
            "os_abi",
            "flags",
            "interpreter",
        )
    }
    for child in value["sections"]:
        if not isinstance(child._value, list):
            continue
        kind = child.ctx().layout_field("kind")
        if kind == "notes":
            for note in child._value:
                if "build_id" in note:
                    result.setdefault("build_id", note["build_id"])
        elif kind == "comment":
            result.setdefault("comment", []).extend(child._value)
        elif kind == "dynamic":
            for item in child._value:
                if "string" not in item:
                    continue
                if item["tag"] == meta.DT_NEEDED:
                    result.setdefault("needed", []).append(item["string"])
                else:
                    result.setdefault(item["tag_name"].lower(), item["string"])
    return result


class ElfParsingFallback(ElfParsingState):
    """Locate dynamic tables using segments when there is no section table."""

    def parse_data(self, node: pparse.Node) -> int:
        ctx = node.ctx()
        segment = next(
            (
                item
                for item in _values(node, "program_headers")
                if item["p_type"] == meta.PT_DYNAMIC and item["file_valid"]
            ),
            None,
        )
        if segment is None:
            return _fallback_done(ctx)
        address, size = segment["p_offset"], segment["p_filesz"]
        stride = _layout(ctx, "dynamic").size
        if not size or size % stride:
            _problem(ctx, "dynamic segment", address, "invalid PT_DYNAMIC size")
            return _fallback_done(ctx)
        ctx.work.update(dynamic=[address, size], tags={})
        ctx.done = 0
        ctx._next_state(ElfParsingFallbackTags)
        return pparse.AGAIN


class ElfParsingFallbackTags(ElfParsingState):
    def parse_data(self, node: pparse.Node) -> int:
        ctx = node.ctx()
        address, size = ctx.work["dynamic"]
        layout = _layout(ctx, "dynamic")
        length = min(BATCH * layout.size, size - ctx.done)
        records = layout.iter_unpack(_read(ctx, address + ctx.done, length, "dynamic segment"))
        tags = ctx.work["tags"]
        for tag, value in records:
            if tag == meta.DT_NULL:
                break
            if tag in (meta.DT_STRTAB, meta.DT_STRSZ, meta.DT_SYMTAB, meta.DT_SYMENT, meta.DT_HASH, meta.DT_GNU_HASH):
                tags[tag] = value
        else:
            ctx.done += length
            if ctx.done < size:
                return pparse.AGAIN
        if meta.DT_STRTAB in tags and meta.DT_STRSZ in tags:
            extent = load_range(_values(node, "program_headers"), tags[meta.DT_STRTAB], tags[meta.DT_STRSZ])
            if extent is not None:
                ctx.strtab = [extent[0], tags[meta.DT_STRSZ]]
            else:
                _problem(ctx, "dynamic strings", address, "DT_STRTAB does not fit a file-backed PT_LOAD")
        node._value["sections"].append(
            _child(
                node,
                address,
                size,
                "dynamic",
                ElfParsingDynamic,
                count=size // layout.size,
                entsize=layout.size,
                strtab=ctx.strtab[:],
            )
        )
        ctx._next_state(ElfParsingHash)
        return pparse.AGAIN


class ElfParsingHash(ElfParsingState):
    def parse_data(self, node: pparse.Node) -> int:
        ctx = node.ctx()
        tags = ctx.work["tags"]
        if meta.DT_SYMTAB not in tags:
            return _fallback_done(ctx)
        try:
            if not ctx.strtab:
                raise Bad("missing dynamic string table")
            stride = tags.get(meta.DT_SYMENT, 0)
            if stride != _layout(ctx, "symtab").size:
                raise Bad(f"invalid DT_SYMENT {stride}")
            segments = _values(node, "program_headers")
            symbols = _dynamic_extent(ctx, segments, meta.DT_SYMTAB, stride)
            if symbols is None:
                raise Bad("DT_SYMTAB is outside file-backed PT_LOAD")
            ctx.work["symbols"] = list(symbols)
        except Bad as error:
            _problem(ctx, "dynamic symbols", node._value["sections"][0].ctx().address, error)
            return _fallback_done(ctx)
        ctx._next_state(ElfParsingSysvHash if meta.DT_HASH in tags else ElfParsingGnuHash)
        return pparse.AGAIN


def _fallback_done(ctx: ElfContext) -> int:
    for key in ("dynamic", "tags", "symbols", "hash"):
        ctx.work.pop(key, None)
    ctx.strtab = []
    ctx.done = 0
    ctx._next_state(ElfParsingSegmentNotes)
    return pparse.AGAIN


class ElfParsingSegmentNotes(ElfParsingState):
    def parse_data(self, node: pparse.Node) -> int:
        ctx = node.ctx()
        segments = _values(node, "program_headers")
        if ctx.done == len(segments):
            ctx.done = 0
            ctx._next_state(ElfParsingQueue)
        else:
            item = segments[ctx.done]
            if item["p_type"] == meta.PT_NOTE and item["file_valid"] and item["p_filesz"]:
                node._value["sections"].append(
                    _child(
                        node,
                        item["p_offset"],
                        item["p_filesz"],
                        "notes",
                        ElfParsingNotes,
                        alignment=8 if item["p_align"] == 8 else 4,
                    )
                )
            ctx.done += 1
        return pparse.AGAIN


def _dynamic_extent(ctx: ElfContext, segments: list, tag: int, size: int) -> Optional[tuple[int, int]]:
    """Keep a table within its load segment and before the next named table."""
    tags = ctx.work["tags"]
    address = tags[tag]
    found = load_range(segments, address, size)
    if found is None:
        return None
    offset, available = found
    for other in (meta.DT_STRTAB, meta.DT_SYMTAB, meta.DT_HASH, meta.DT_GNU_HASH):
        if other in tags and 0 < tags[other] - address < available:
            mapping = load_range(segments, tags[other], 1)
            if mapping is not None and mapping[0] == offset + tags[other] - address:
                available = mapping[0] - offset
    return (offset, available) if size <= available else None


def _hash_extent(node: pparse.Node, tag: int, kind: str) -> tuple[int, int]:
    ctx = node.ctx()
    address = ctx.work["tags"].get(tag)
    if address is None:
        raise Bad(f"missing {meta.DYNAMIC[tag]}")
    found = _dynamic_extent(ctx, _values(node, "program_headers"), tag, _layout(ctx, kind).size)
    if found is None:
        raise Bad("hash header is outside file-backed PT_LOAD")
    return found


def _make_dynamic_symbols(node: pparse.Node, count: int) -> None:
    ctx = node.ctx()
    address, available = ctx.work["symbols"]
    stride = _layout(ctx, "symtab").size
    if not 0 < count <= available // stride:
        raise Bad(f"symbol count {count} exceeds file-backed DT_SYMTAB")
    node._value["sections"].append(
        _child(
            node,
            address,
            count * stride,
            "symtab",
            ElfParsingSymbols,
            count=count,
            entsize=stride,
            strtab=ctx.strtab[:],
        )
    )


class ElfParsingSysvHash(ElfParsingState):
    def parse_data(self, node: pparse.Node) -> int:
        ctx = node.ctx()
        address = node._value["sections"][0].ctx().address
        try:
            address, available = _hash_extent(node, meta.DT_HASH, "sysv_hash")
            buckets, chains = _record(ctx, "sysv_hash", address)
            if not buckets or 8 + (buckets + chains) * 4 > available:
                raise Bad("DT_HASH bucket or chain array exceeds file-backed PT_LOAD")
            _make_dynamic_symbols(node, chains)
        except Bad as error:
            _problem(ctx, "DT_HASH", address, error)
            if meta.DT_GNU_HASH in ctx.work["tags"]:
                ctx._next_state(ElfParsingGnuHash)
                return pparse.AGAIN
        return _fallback_done(ctx)


class ElfParsingGnuHash(ElfParsingState):
    def parse_data(self, node: pparse.Node) -> int:
        ctx = node.ctx()
        address = node._value["sections"][0].ctx().address
        try:
            address, available = _hash_extent(node, meta.DT_GNU_HASH, "gnu_hash")
            buckets, first, bloom_count, _shift = _record(ctx, "gnu_hash", address)
            bucket_at = 16 + bloom_count * (ctx.bits // 8)
            chain_at = bucket_at + buckets * 4
            stride = _layout(ctx, "symtab").size
            symbol_limit = ctx.work["symbols"][1] // stride
            if not buckets or not bloom_count or chain_at > available or not 0 < first <= symbol_limit:
                raise Bad("invalid DT_GNU_HASH table layout")
        except Bad as error:
            _problem(ctx, "DT_GNU_HASH", address, error)
            return _fallback_done(ctx)
        ctx.work["hash"] = {
            "address": address,
            "first": first,
            "bucket": bucket_at,
            "chain": chain_at,
            "limit": min(symbol_limit, first + (available - chain_at) // 4),
            "last": 0,
        }
        ctx._next_state(ElfParsingGnuBuckets)
        return pparse.AGAIN


class ElfParsingGnuBuckets(ElfParsingState):
    def parse_data(self, node: pparse.Node) -> int:
        ctx = node.ctx()
        table = ctx.work["hash"]
        if table["bucket"] == table["chain"]:
            if not table["last"]:
                _make_dynamic_symbols(node, table["first"])
                return _fallback_done(ctx)
            table["symbol"] = table["last"]
            ctx._next_state(ElfParsingGnuChains)
            return pparse.AGAIN
        size = min(4 * BATCH, table["chain"] - table["bucket"])
        address = table["address"] + table["bucket"]
        records = _layout(ctx, "word").iter_unpack(_read(ctx, address, size, "GNU hash buckets"))
        last = table["last"]
        for (index,) in records:
            if index and not table["first"] <= index < table["limit"]:
                _problem(ctx, "DT_GNU_HASH", address, f"invalid bucket symbol index {index}")
                return _fallback_done(ctx)
            last = max(last, index)
        table["last"] = last
        table["bucket"] += size
        return pparse.AGAIN


class ElfParsingGnuChains(ElfParsingState):
    def parse_data(self, node: pparse.Node) -> int:
        ctx = node.ctx()
        table = ctx.work["hash"]
        # Buckets have contiguous chains in symbol order. Only the last chain
        # determines the count. Both the chain bytes and symbol bytes bound it.
        index = table["symbol"]
        count = min(BATCH, table["limit"] - index)
        if not count:
            _problem(ctx, "DT_GNU_HASH", table["address"], "unterminated hash chain")
            return _fallback_done(ctx)
        address = table["address"] + table["chain"] + (index - table["first"]) * 4
        records = _layout(ctx, "word").iter_unpack(_read(ctx, address, count * 4, "GNU hash chain"))
        for symbol, (chain,) in enumerate(records, index):
            if chain & 1:
                _make_dynamic_symbols(node, symbol + 1)
                return _fallback_done(ctx)
        table["symbol"] += count
        return pparse.AGAIN
