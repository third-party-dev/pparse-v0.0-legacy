"""Resumable Mach-O headers, sections, symbol records and universal slices."""

import struct
from heapq import heappop, heappush
from uuid import UUID

import thirdparty.pparse.lib as pparse

from . import exports, meta


class MachOContext(pparse.NodeContext):
    XML_FIELDS = (
        "position",
        "minimum",
        "regions",
        "segment_sections",
        "slice_index",
        "trie_pending",
        "trie_seen",
        "trie_records",
    )
    position = 0
    minimum = 0
    regions = None
    segment_sections = 0
    slice_index = 0
    trie_pending = None
    trie_seen = None
    trie_records = None


class MachOState(pparse.State):
    """Base class for Mach-O states."""


class MachOComplete(MachOState, pparse.CompleteState):
    """Terminal state."""


def _bad(reason):
    return pparse.UnsupportedFormatException(f"Mach-O {reason}")


def _range(ctx, offset, length, what):
    parser = ctx.parser()
    window = parser.window()
    end = window.start + offset + length
    if offset < 0 or length < 0 or end > meta.MAX_END:
        raise _bad(f"invalid {what} extent")
    limit = window.end()
    if parser.bounded() and limit is not None and end > limit:
        raise _bad(f"{what} crosses its extraction")


def _short(offset, length, have, what):
    return pparse.EndOfDataException(
        f"Not enough data for Mach-O {what} at {offset} (need {length}, have {have})",
        offset=offset,
        needed=length,
        available=have,
    )


def _read(ctx, offset, length, what, *, exact=True):
    _range(ctx, offset, length, what)
    window = ctx.parser().window()
    absolute = window.start + offset
    data = window.read(absolute, length)
    if exact and len(data) != length:
        raise _short(absolute, length, len(data), what)
    return data


def _string(ctx, offset, limit, what):
    n = min(limit, meta.STRING_LIMIT)
    data = _read(ctx, offset, n, what, exact=False)
    stop = data.find(b"\0")
    if stop >= 0:
        return data[:stop].decode("utf-8", errors="backslashreplace")
    if len(data) != n:
        raise _short(ctx.parser().window().start + offset, n, len(data), what)
    return None


def _region(ctx, name, offset, length, kind="known", **extra):
    if length:
        ctx.regions.append(dict(name=name, offset=offset, length=length, kind=kind, **extra))


def _layout(value):
    header = value["header"]
    return meta.layouts(header["bits"], header["order"])


def _disjoint(ranges, what):
    previous = 0
    for start, stop in sorted(ranges):
        if start < previous:
            raise _bad(f"overlapping {what}")
        previous = stop


class MachOStart(MachOState):
    def parse_data(self, node):
        ctx = node.ctx()
        magic = ctx.peek_exact(4, "Mach-O magic")
        if magic in meta.FAT_MAGIC:
            bits = meta.FAT_MAGIC[magic]
            _, count = struct.unpack(">4sI", ctx.peek_exact(8, "universal header"))
            end = 8 + count * meta.FAT_LAYOUT[bits].size
            if not count:
                raise _bad("empty universal architecture table")
            _range(ctx, 0, end, "architecture table")
            node._value.update(
                format="universal", header=dict(bits=bits, count=count, table_end=end), architectures=[], problems=[]
            )
            ctx.regions = []
            ctx.minimum = end
            _region(ctx, "universal header", 0, 8)
            ctx._next_state(MachOArch)
            return pparse.AGAIN
        if magic not in meta.THIN_MAGIC:
            raise _bad("unrecognized magic")
        bits, order = meta.THIN_MAGIC[magic]
        layout, *_ = meta.layouts(bits, order)
        size = 4 + layout.size
        fields = dict(zip(meta.HEADER_FIELDS, layout.unpack_from(ctx.peek_exact(size, "Mach-O header"), 4)))
        if fields["command_count"] * 8 > fields["command_size"]:
            raise _bad("load command count exceeds its byte extent")
        end = size + fields["command_size"]
        _range(ctx, 0, end, "load commands")
        fields.update(
            bits=bits,
            order=order,
            cpu_name=meta.CPU_NAMES.get(fields["cpu"]),
            type_name=meta.FILE_TYPES.get(fields["file_type"]),
            command_end=end,
        )
        node._value.update(
            format="thin",
            header=fields,
            commands=[],
            segments=[],
            sections=[],
            symbols=[],
            exports=[],
            problems=[],
            metadata={},
            symtab=None,
            export_trie=None,
        )
        ctx.position, ctx.minimum, ctx.regions = size, end, []
        _region(ctx, "Mach-O header", 0, size)
        ctx._next_state(MachOCommand)
        return pparse.AGAIN


class MachOArch(MachOState):
    def parse_data(self, node):
        ctx = node.ctx()
        value = node._value
        header = value["header"]
        arches = value["architectures"]
        layout = meta.FAT_LAYOUT[header["bits"]]
        index = len(arches)
        if index == header["count"]:
            _disjoint(((a["offset"], a["offset"] + a["length"]) for a in arches), "universal member ranges")
            ctx._next_state(MachOSlice)
            return pparse.AGAIN
        offset = 8 + index * layout.size
        arch = meta.architecture(layout.unpack(_read(ctx, offset, layout.size, "architecture record")))
        if not meta.fat_extent(arch, header["table_end"]):
            raise _bad("invalid universal member extent or alignment")
        _range(ctx, arch["offset"], arch["length"], "universal member")
        ctx.minimum = max(ctx.minimum, arch["offset"] + arch["length"])
        arches.append(arch)
        _region(ctx, "architecture record", offset, layout.size)
        return pparse.AGAIN


class MachOSlice(MachOState):
    def parse_data(self, node):
        ctx = node.ctx()
        value = node._value
        if ctx.slice_index == len(value["architectures"]):
            ctx._next_state(MachOFinish)
            return pparse.AGAIN
        arch = value["architectures"][ctx.slice_index]
        offset, length = arch["offset"], arch["length"]
        first = _read(ctx, offset, 8, "universal member header")
        variant = meta.THIN_MAGIC.get(first[:4])
        declared_cpu = struct.unpack_from(variant[1] + "I", first, 4)[0] if variant else None
        header_size = 32 if variant and variant[0] == 64 else 28
        if declared_cpu != arch["cpu"] or length < header_size:
            _region(ctx, "unresolved universal member", offset, length, "opaque")
            value["problems"].append(dict(offset=offset, reason="member header does not match its architecture"))
        else:
            source = ctx.parser().source()
            window = ctx.parser().window()
            label = arch["cpu_name"] or f"cpu-{arch['cpu']:x}"
            name = f"{source.name()}/slice-{ctx.slice_index}-{label}.macho"
            if not any(child.name() == name for child in source.children()):
                reader = pparse.Range(window.data.open(window.start + offset), length)
                pparse.BytesExtraction.child_of(source, name, reader)
            arch["extraction"] = name
            _region(ctx, label, offset, length, "embedded", extraction=name, format="macho")
        ctx.slice_index += 1
        return pparse.AGAIN


def _command_fields(ctx, value, cmd, offset, size, order):
    """Return the parsed bytes of one non-segment load command."""

    def fields(fmt):
        layout = struct.Struct(order + fmt)
        if layout.size + 8 > size:
            raise _bad("load command is shorter than its fixed fields")
        return layout.unpack(_read(ctx, offset + 8, layout.size, "load command fields"))

    if cmd == meta.LC_SYMTAB:
        if value["symtab"] is not None:
            raise _bad("duplicate LC_SYMTAB")
        symoff, nsyms, stroff, strsize = fields("4I")
        value["symtab"] = dict(offset=symoff, count=nsyms, strings_offset=stroff, strings_size=strsize)
        return 24
    if cmd in (meta.LC_DYLD_INFO, meta.LC_DYLD_INFO_ONLY, meta.LC_DYLD_EXPORTS_TRIE):
        layout = "2I" if cmd == meta.LC_DYLD_EXPORTS_TRIE else "10I"
        words = fields(layout)
        address, length = words[-2:]
        if length and (value["export_trie"] is None or cmd == meta.LC_DYLD_EXPORTS_TRIE):
            value["export_trie"] = dict(offset=address, length=length, command=cmd)
        if len(words) == 10:
            value["dyld_info"] = {
                name: dict(offset=words[i], length=words[i + 1])
                for i, name in zip(range(0, 10, 2), ("rebase", "bind", "weak_bind", "lazy_bind", "export"))
            }
        return 8 + len(words) * 4
    if cmd == meta.LC_UUID:
        (raw,) = fields("16s")
        value["metadata"]["uuid"] = str(UUID(bytes=raw))
        return 24
    if cmd == meta.LC_BUILD_VERSION:
        platform, minimum, sdk, count = fields("4I")
        if count * 8 > size - 24:
            raise _bad("build tool count exceeds its command")
        value["metadata"]["build_version"] = dict(platform=platform, minimum_os=minimum, sdk=sdk, tool_count=count)
        return 24
    if cmd == meta.LC_ID_DYLIB:
        name_offset, timestamp, current, compatibility = fields("4I")
        version = dict(timestamp=timestamp, current=current, compatibility=compatibility)
        if 24 <= name_offset < size:
            version["name"] = _string(ctx, offset + name_offset, size - name_offset, "dylib install name")
        value["metadata"]["dylib"] = version
        return 24
    return 8


class MachOCommand(MachOState):
    def parse_data(self, node):
        ctx = node.ctx()
        value = node._value
        header = value["header"]
        offset, end = ctx.position, header["command_end"]
        if len(value["commands"]) == header["command_count"]:
            if offset != end:
                raise _bad("load commands do not fill their declared extent")
            ctx._next_state(MachOLinkedit)
            return pparse.AGAIN
        if end - offset < 8:
            raise _bad("short load command header")
        order, bits = header["order"], header["bits"]
        cmd, size = struct.unpack(order + "2I", _read(ctx, offset, 8, "load command header"))
        if size < 8 or size > end - offset or size % (bits // 8):
            raise _bad("invalid load command extent")
        name = meta.LC_NAMES.get(cmd, f"load command {cmd:#x}")
        if cmd in (meta.LC_SEGMENT, meta.LC_SEGMENT_64):
            known = self._segment(ctx, value, cmd, offset, size)
        else:
            known = _command_fields(ctx, value, cmd, offset, size, order)
        value["commands"].append(dict(cmd=cmd, name=name, offset=offset, length=size))
        _region(ctx, name, offset, known)
        if cmd not in (meta.LC_SEGMENT, meta.LC_SEGMENT_64):
            _region(ctx, f"{name} payload", offset + known, size - known, "opaque")
        ctx.position += size
        return pparse.AGAIN

    @staticmethod
    def _segment(ctx, value, cmd, offset, size):
        header = value["header"]
        _, layout, section_layout, _ = _layout(value)
        expected = meta.LC_SEGMENT_64 if header["bits"] == 64 else meta.LC_SEGMENT
        fixed = 8 + layout.size
        if cmd != expected or size < fixed:
            raise _bad("segment command disagrees with image width")
        segment = dict(zip(meta.SEGMENT_FIELDS, layout.unpack(_read(ctx, offset + 8, layout.size, "segment header"))))
        count = segment["section_count"]
        if count * section_layout.size != size - fixed:
            raise _bad("section count disagrees with segment command size")
        address_end = segment["address"] + segment["vm_size"]
        if address_end > 1 << header["bits"]:
            raise _bad("segment VM range overflows")
        if segment["file_size"]:
            _range(ctx, segment["offset"], segment["file_size"], "segment")
            ctx.minimum = max(ctx.minimum, segment["offset"] + segment["file_size"])
        segment.update(
            name=meta.fixed_name(segment["name_raw"]),
            section_table=offset + fixed,
            first_section=len(value["sections"]) + 1,
        )
        value["segments"].append(segment)
        ctx.segment_sections = 0
        if count:
            ctx._next_state(MachOSection)
        return fixed


class MachOSection(MachOState):
    def parse_data(self, node):
        ctx = node.ctx()
        value = node._value
        segment = value["segments"][-1]
        if ctx.segment_sections == segment["section_count"]:
            ctx._next_state(MachOCommand)
            return pparse.AGAIN
        _, _, record, _ = _layout(value)
        at = segment["section_table"] + ctx.segment_sections * record.size
        section = dict(zip(meta.SECTION_FIELDS, record.unpack(_read(ctx, at, record.size, "section"))))
        address, size, offset = (section[key] for key in ("address", "size", "offset"))
        backed = bool(size and section["flags"] & 0xFF not in meta.ZERO_FILL)
        if size and not segment["address"] <= address <= address + size <= segment["address"] + segment["vm_size"]:
            raise _bad("section crosses its segment virtual range")
        if backed and not max(segment["offset"], value["header"]["command_end"]) <= offset <= offset + size <= (
            segment["offset"] + segment["file_size"]
        ):
            raise _bad("section crosses its segment file range or overlaps the headers")
        section.update(
            index=len(value["sections"]) + 1,
            file_backed=backed,
            name=meta.fixed_name(section["name_raw"]),
            segment=meta.fixed_name(section["segment_raw"]),
        )
        value["sections"].append(section)
        _region(ctx, "section record", at, record.size)
        ctx.segment_sections += 1
        return pparse.AGAIN


def _symbol_span(value, index, address):
    if 1 <= index <= len(value["sections"]):
        return meta.section_span(value["sections"][index - 1], address)
    return None


class MachOLinkedit(MachOState):
    def parse_data(self, node):
        ctx = node.ctx()
        value = node._value
        command_end = value["header"]["command_end"]
        table = value["symtab"]
        ranges = []
        if table is not None:
            _, _, _, layout = _layout(value)
            ranges.extend(
                (
                    (table["offset"], table["count"] * layout.size, "symbol table"),
                    (table["strings_offset"], table["strings_size"], "string table"),
                )
            )
        trie = value["export_trie"]
        if trie is not None:
            ranges.append((trie["offset"], trie["length"], "export trie"))
        used = []
        for offset, length, name in ranges:
            if length:
                if offset < command_end:
                    raise _bad(f"{name} overlaps the load commands")
                _range(ctx, offset, length, name)
                used.append((offset, offset + length))
        _disjoint(used, "symbol and export tables")
        if used:
            ctx.minimum = max(ctx.minimum, *(end for _, end in used))
        for section in value["sections"]:
            if section["file_backed"]:
                _region(ctx, f"{section['segment']},{section['name']}", section["offset"], section["size"], "opaque")
        if table:
            _region(ctx, "symbol string table", table["strings_offset"], table["strings_size"], "opaque")
        ctx._next_state(MachONlist)
        return pparse.AGAIN


class MachONlist(MachOState):
    def parse_data(self, node):
        ctx = node.ctx()
        value = node._value
        table = value["symtab"]
        index = len(value["symbols"])
        if table is None or index == table["count"]:
            if index:
                _, _, _, layout = _layout(value)
                _region(ctx, "nlist table", table["offset"], index * layout.size)
            ctx._next_state(MachOExportStart)
            return pparse.AGAIN
        _, _, _, layout = _layout(value)
        at = table["offset"] + index * layout.size
        string, kind, section, desc, address = layout.unpack(_read(ctx, at, layout.size, "symbol record"))
        name = None
        if 0 < string < table["strings_size"]:
            name = _string(ctx, table["strings_offset"] + string, table["strings_size"] - string, "symbol name")
        if string and name is None:
            value["problems"].append(dict(offset=at, reason="invalid symbol name reference"))
        span = None
        if not kind & meta.N_STAB and kind & meta.N_TYPE == meta.N_SECT:
            span = _symbol_span(value, section, address)
        file_offset, max_length = span or (None, None)
        value["symbols"].append(
            dict(
                index=index,
                name=name,
                string_index=string,
                type=kind,
                section=section,
                description=desc,
                address=address,
                file_offset=file_offset,
                max_length=max_length,
            )
        )
        return pparse.AGAIN


class MachOExportStart(MachOState):
    def parse_data(self, node):
        ctx = node.ctx()
        if node._value["export_trie"] is None:
            ctx._next_state(MachOFinish)
        else:
            ctx.trie_pending, ctx.trie_seen, ctx.trie_records = [[0, b""]], {0}, []
            ctx._next_state(MachOExport)
        return pparse.AGAIN


def _export_span(value, address):
    candidates = [span for section in value["sections"] if (span := meta.section_span(section, address))]
    return candidates[0] if len(candidates) == 1 else (None, None)


class MachOExport(MachOState):
    def parse_data(self, node):
        ctx = node.ctx()
        value = node._value
        trie = value["export_trie"]
        if not ctx.trie_pending:
            _disjoint(ctx.trie_records, "export trie nodes")
            value["exports_complete"] = True
            ctx.trie_seen, ctx.trie_records = None, None
            ctx._next_state(MachOFinish)
            return pparse.AGAIN
        start, prefix = ctx.trie_pending[-1]
        base, length = trie["offset"], trie["length"]
        terminal, edges, end = exports.trie_node(
            lambda at, n: _read(ctx, base + at, n, "export trie node"), start, length, prefix
        )
        offsets = {edge[0] for edge in edges}
        if len(offsets) != len(edges) or not offsets.isdisjoint(ctx.trie_seen):
            raise _bad("repeated export trie node")
        if terminal is not None:
            terminal["terminal_offset"] += base
            terminal.update(
                name=prefix.decode("utf-8", errors="backslashreplace"), file_offset=None, max_length=None, address=None
            )
            if terminal["kind"] == "regular":
                bases = [s["address"] for s in value["segments"] if s["offset"] == 0 and s["file_size"]]
                if len(bases) == 1:
                    address = bases[0] + terminal["value"]
                    terminal["address"] = address
                    terminal["file_offset"], terminal["max_length"] = _export_span(value, address)
            value["exports"].append(terminal)
        ctx.trie_pending.pop()
        ctx.trie_pending.extend(reversed(edges))
        ctx.trie_seen.update(offsets)
        ctx.trie_records.append([start, end])
        if terminal and terminal["kind"] == "unknown":
            opaque_start = terminal["terminal_offset"] - base
            opaque_size = terminal["terminal_length"]
            _region(ctx, "export trie node", base + start, opaque_start - start)
            _region(ctx, "unresolved export terminal", base + opaque_start, opaque_size, "opaque")
            after = opaque_start + opaque_size
            _region(ctx, "export trie edges", base + after, end - after)
        else:
            _region(ctx, "export trie node", base + start, end - start)
        return pparse.AGAIN


def _map(regions, size):
    # Split at region edges. Parsed metadata wins over enclosing opaque spans.
    events = {size}
    pending = sorted(regions, key=lambda region: region["offset"])
    for region in pending:
        events.update((region["offset"], region["offset"] + region["length"]))
    result = []
    counters = dict(total=size, known=0, opaque=0, embedded=0)
    index = 0
    active = []
    cursor = 0
    for boundary in sorted(events):
        if boundary == cursor:
            continue
        while index < len(pending) and pending[index]["offset"] <= cursor:
            region = pending[index]
            priority = region["kind"] == "opaque"
            heappush(active, (priority, region["length"], index, region))
            index += 1
        while active and active[0][3]["offset"] + active[0][3]["length"] <= cursor:
            heappop(active)
        region = active[0][3] if active else {"kind": "opaque", "name": "unparsed Mach-O bytes"}
        kind = region["kind"]
        counters[kind] += boundary - cursor
        result.append(
            dict(
                region,
                offset=cursor,
                length=boundary - cursor,
                evidence="bounded Mach-O structure" if kind != "opaque" else "unparsed bytes",
            )
        )
        cursor = boundary
    return result, counters


class MachOFinish(MachOState):
    def parse_data(self, node):
        ctx = node.ctx()
        window = ctx.parser().window()
        end = window.end()
        if end is None:
            _read(ctx, ctx.minimum - 1, 1, "last declared byte")
            end = window.end()
            if end is None:
                reader = window.extraction.open()
                if not isinstance(reader, pparse.Range):
                    raise ctx.not_enough(1, 0, "final Mach-O extraction size")
                end = window.start + reader.length()
        size = end - window.start
        if size < ctx.minimum:
            raise _short(end, ctx.minimum - size, 0, "declared image")
        _read(ctx, size - 1, 1, "last extraction byte")
        node._value["regions"], node._value["coverage"] = _map(ctx.regions, size)
        ctx.regions = []
        ctx._next_state(MachOComplete)
        return pparse.ASCEND
