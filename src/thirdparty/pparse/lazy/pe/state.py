"""Progressive PE headers, section map, and export tables."""

import struct

import thirdparty.pparse.lib as pparse

from . import meta

STRING_LIMIT = 4096


class PeContext(pparse.NodeContext):
    XML_FIELDS = ("known", "minimum_size")
    known = None
    minimum_size = 0


class PeState(pparse.State):
    """Base class of PE parsing states."""


class PeComplete(PeState, pparse.CompleteState):
    """Terminal state."""


def _read(ctx, offset, length, what, *, exact=True):
    window = ctx.parser().window()
    start = window.start + offset
    if start + length > meta.MAX_OFFSET:
        raise pparse.UnsupportedFormatException(f"PE {what} exceeds addressable data")
    if ctx.parser().bounded() and window.ends_at(start + length - 1):
        raise pparse.UnsupportedFormatException(f"PE {what} crosses its extraction")
    data = window.read(start, length)
    if exact and len(data) != length:
        raise _short(start, length, len(data), what)
    return data


def _short(offset, needed, have, what):
    return pparse.EndOfDataException(
        f"Not enough data for PE {what} at {offset} (need {needed}, have {have})",
        offset=offset,
        needed=needed,
        available=have,
    )


def _known(ctx, name, offset, length):
    if length:
        ctx.known.append([offset, offset + length, name])


class PeDos(PeState):
    def parse_data(self, node):
        ctx = node.ctx()
        if ctx.peek_exact(2, "DOS signature") != meta.DOS_MAGIC:
            raise pparse.UnsupportedFormatException("Missing DOS MZ signature")
        raw = ctx.peek_exact(meta.DOS_SIZE, "DOS header")
        (offset,) = struct.unpack_from("<I", raw, 60)
        if offset < meta.DOS_SIZE:
            raise pparse.UnsupportedFormatException("PE header overlaps the DOS header")
        node._value.update(pe_offset=offset, sections=[], exports=[], export_names=[], problems=[])
        ctx.known = [[0, 2, "DOS signature"], [60, 64, "PE header pointer"]]
        ctx._next_state(PeCoff)
        return pparse.AGAIN


class PeCoff(PeState):
    def parse_data(self, node):
        ctx = node.ctx()
        offset = node._value["pe_offset"]
        fields = dict(zip(meta.COFF_FIELDS, meta.COFF.unpack(_read(ctx, offset, meta.COFF.size, "COFF header"))))
        if fields["signature"] != meta.PE_MAGIC:
            raise pparse.UnsupportedFormatException("Missing PE image signature")
        if fields["section_count"] > meta.MAX_SECTIONS or fields["optional_size"] < meta.optional_size(meta.PE32):
            raise pparse.UnsupportedFormatException("Invalid PE section count or optional-header size")
        fields["machine_name"] = meta.MACHINES.get(fields["machine"])
        fields["is_dll"] = bool(fields["characteristics"] & 0x2000)
        node._value["coff"] = fields
        _known(ctx, "PE signature and COFF header", offset, meta.COFF.size)
        ctx._next_state(PeOptional)
        return pparse.AGAIN


class PeOptional(PeState):
    def parse_data(self, node):
        ctx = node.ctx()
        value = node._value
        offset = value["pe_offset"] + meta.COFF.size
        length = value["coff"]["optional_size"]
        (magic,) = struct.unpack("<H", _read(ctx, offset, 2, "optional-header magic"))
        if magic not in meta.VARIANTS or length < meta.optional_size(magic):
            raise pparse.UnsupportedFormatException("Unsupported or undersized PE optional header")
        fixed_size = meta.optional_size(magic)
        fields = meta.optional_fields(_read(ctx, offset, fixed_size, "optional header"), magic)
        directory_size = fields["directory_count"] * meta.DIRECTORY.size
        if directory_size > length - fixed_size:
            raise pparse.UnsupportedFormatException("PE data-directory count exceeds the optional header")
        table = offset + length
        table_end = table + value["coff"]["section_count"] * meta.SECTION.size
        if fields["headers_size"] < table_end:
            raise pparse.UnsupportedFormatException("PE headers end inside the section table")
        directories = []
        if directory_size:
            raw = _read(ctx, offset + fixed_size, directory_size, "data directories")
            for i, (address, size) in enumerate(meta.DIRECTORY.iter_unpack(raw)):
                label = meta.DIRECTORIES[i] if i < len(meta.DIRECTORIES) else f"directory {i}"
                directories.append(
                    dict(
                        index=i,
                        name=label,
                        address=address,
                        size=size,
                        address_kind="file_offset" if i == meta.CERTIFICATE else "rva",
                    )
                )
        fields["format"] = meta.VARIANTS[magic]
        value.update(optional=fields, directories=directories, section_table_offset=table)
        _known(ctx, "optional header and data directories", offset, fixed_size + directory_size)
        ctx._next_state(PeSections)
        return pparse.AGAIN


class PeSections(PeState):
    def parse_data(self, node):
        ctx = node.ctx()
        value = node._value
        index = len(value["sections"])
        if index == value["coff"]["section_count"]:
            ctx._next_state(PeMap)
            return pparse.AGAIN
        offset = value["section_table_offset"] + index * meta.SECTION.size
        fields = meta.section_fields(_read(ctx, offset, meta.SECTION.size, "section header"), index)
        value["sections"].append(fields)
        _known(ctx, "section header", offset, meta.SECTION.size)
        return pparse.AGAIN


def _disjoint(spans, initial_end, what):
    end = initial_end
    for start, stop in sorted(spans):
        if start < end:
            raise pparse.UnsupportedFormatException(f"Overlapping PE {what}")
        end = stop
    return end


class PeMap(PeState):
    def parse_data(self, node):
        ctx = node.ctx()
        value = node._value
        headers_size = value["optional"]["headers_size"]
        raw, virtual = [], []
        for section in value["sections"]:
            if section["raw_size"]:
                start = section["raw_offset"]
                raw.append((start, start + section["raw_size"]))
            length = meta.virtual_length(section)
            if length:
                start = section["rva"]
                if start + length > meta.RVA_END:
                    raise pparse.UnsupportedFormatException("PE section extends outside the RVA address space")
                virtual.append((start, start + length))
        minimum = _disjoint(raw, headers_size, "raw sections and headers")
        _disjoint(virtual, headers_size, "virtual sections and headers")
        if ctx.parser().bounded() and ctx.parser().window().ends_at(ctx.parser().window().start + minimum - 1):
            raise pparse.UnsupportedFormatException("PE raw section or headers cross the extraction")
        ctx.minimum_size = minimum
        value["headers_mapped"] = True
        ctx._next_state(PeExportDirectory)
        return pparse.AGAIN


def _bounded_rva(value, rva, size, what):
    span = meta.rva_range(value, rva, size) if rva else None
    if span is None:
        raise pparse.UnsupportedFormatException(f"PE {what} is outside mapped file bytes")
    return span[0]


def _string(ctx, value, rva, limit=STRING_LIMIT):
    span = meta.rva_range(value, rva) if rva else None
    if span is None:
        return None
    offset, remaining, _ = span
    limit = min(limit, remaining, STRING_LIMIT)
    data = _read(ctx, offset, limit, "export string", exact=False)
    end = data.find(b"\0")
    if end < 0:
        if len(data) != limit:
            raise _short(ctx.parser().window().start + offset, limit, len(data), "export string")
        return None
    try:
        text = data[:end].decode("ascii")
    except UnicodeDecodeError:
        return None
    return text, offset, end + 1


def _problem(value, message, **fields):
    value["problems"].append(dict(message=message, **fields))


class PeExportDirectory(PeState):
    def parse_data(self, node):
        ctx = node.ctx()
        value = node._value
        directory = value["directories"][0] if value["directories"] else None
        if not directory or not (directory["address"] or directory["size"]):
            value["export_directory"] = None
            ctx._next_state(PeFinish)
            return pparse.AGAIN
        rva, size = directory["address"], directory["size"]
        if size < meta.EXPORT.size:
            raise pparse.UnsupportedFormatException("PE export directory is shorter than its header")
        offset = _bounded_rva(value, rva, size, "export directory")
        fields = dict(
            zip(meta.EXPORT_FIELDS, meta.EXPORT.unpack(_read(ctx, offset, meta.EXPORT.size, "export header")))
        )
        fields.update(rva=rva, size=size, offset=offset)
        spans = [(offset, offset + meta.EXPORT.size)]
        for name, count, width in (
            ("addresses", fields["address_count"], 4),
            ("names", fields["name_count"], 4),
            ("ordinals", fields["name_count"], 2),
        ):
            length = count * width
            if not length:
                fields[f"{name}_offset"] = None
                continue
            start = _bounded_rva(value, fields[f"{name}_rva"], length, f"export {name} array")
            fields[f"{name}_offset"] = start
            spans.append((start, start + length))
        _disjoint(spans, 0, "export tables")
        if fields["ordinal_base"] + fields["address_count"] > meta.RVA_END:
            raise pparse.UnsupportedFormatException("PE export ordinal range overflows")
        dll = _string(ctx, value, fields["name_rva"])
        fields["name"] = dll[0] if dll else None
        value["export_directory"] = fields
        _known(ctx, "export directory header", offset, meta.EXPORT.size)
        if dll:
            _known(ctx, "export DLL name", dll[1], dll[2])
        elif fields["name_rva"]:
            _problem(value, "Invalid export DLL name", rva=fields["name_rva"])
        ctx._next_state(PeExportAddresses)
        return pparse.AGAIN


class PeExportAddresses(PeState):
    def parse_data(self, node):
        ctx = node.ctx()
        value = node._value
        table = value["export_directory"]
        index = len(value["exports"])
        if index == table["address_count"]:
            if index:
                _known(ctx, "export address table", table["addresses_offset"], index * 4)
            ctx._next_state(PeExportNames)
            return pparse.AGAIN
        offset = table["addresses_offset"] + index * 4
        (rva,) = struct.unpack("<I", _read(ctx, offset, 4, "export address"))
        item = dict(
            index=index,
            ordinal=index + table["ordinal_base"],
            rva=rva,
            names=[],
            kind="hole",
            file_offset=None,
            max_length=None,
            section_index=None,
            forwarder=None,
        )
        if rva and table["rva"] <= rva < table["rva"] + table["size"]:
            forwarder = _string(ctx, value, rva, table["rva"] + table["size"] - rva)
            item["kind"] = "forwarder"
            if forwarder:
                item["forwarder"] = forwarder[0]
                _known(ctx, "export forwarder string", forwarder[1], forwarder[2])
            else:
                _problem(value, "Invalid export forwarder string", rva=rva, ordinal=item["ordinal"])
        elif rva:
            location = meta.rva_range(value, rva)
            item["kind"] = "local" if location else "unmapped"
            if location:
                item["file_offset"], item["max_length"], item["section_index"] = location
        value["exports"].append(item)
        return pparse.AGAIN


class PeExportNames(PeState):
    def parse_data(self, node):
        ctx = node.ctx()
        value = node._value
        table = value["export_directory"]
        index = len(value["export_names"])
        if index == table["name_count"]:
            if index:
                _known(ctx, "export name pointer table", table["names_offset"], index * 4)
                _known(ctx, "export name ordinal table", table["ordinals_offset"], index * 2)
            ctx._next_state(PeFinish)
            return pparse.AGAIN
        (ordinal,) = struct.unpack("<H", _read(ctx, table["ordinals_offset"] + index * 2, 2, "name ordinal"))
        (rva,) = struct.unpack("<I", _read(ctx, table["names_offset"] + index * 4, 4, "export name pointer"))
        string = _string(ctx, value, rva)
        name = string[0] if string else None
        if string:
            _known(ctx, "export name string", string[1], string[2])
        if ordinal >= len(value["exports"]):
            _problem(value, "Export name ordinal index outside address table", name_index=index, ordinal_index=ordinal)
        elif not name:
            _problem(value, "Invalid export name string", name_index=index, rva=rva)
        elif value["exports"][ordinal]["kind"] == "hole":
            _problem(value, "Export name points to an empty ordinal", name_index=index, ordinal_index=ordinal)
        else:
            value["exports"][ordinal]["names"].append(name)
        value["export_names"].append(dict(index=index, ordinal_index=ordinal, rva=rva, name=name))
        return pparse.AGAIN


def _regions(value, known, size):
    scopes = [(0, value["optional"]["headers_size"], "DOS stub and header bytes")]
    scopes.extend(
        (s["raw_offset"], s["raw_offset"] + s["raw_size"], s["name"] or "unnamed section")
        for s in value["sections"]
        if s["raw_size"]
    )
    if len(value["directories"]) > meta.CERTIFICATE:
        cert = value["directories"][meta.CERTIFICATE]
        start, length = cert["address"], cert["size"]
        if length and max(stop for _, stop, _ in scopes) <= start <= size - length:
            scopes.append((start, start + length, "certificate table"))
    scopes.sort()
    known.sort()
    regions = []
    coverage = dict(total=size, known=0, opaque=0)

    def record(start, stop, name, kind):
        if start < stop:
            evidence = "PE structure" if kind == "known" else "unparsed PE bytes"
            regions.append(dict(offset=start, length=stop - start, name=name, kind=kind, evidence=evidence))
            coverage[kind] += stop - start

    def opaque(start, stop):
        for left, right, name in scopes:
            if start < right and left < stop:
                record(start, min(stop, left), "gap", "opaque")
                record(max(left, start), min(stop, right), name, "opaque")
                start = min(stop, right)
        record(start, stop, "gap or overlay", "opaque")

    cursor = 0
    for start, stop, name in known:
        if start > cursor:
            opaque(cursor, start)
        record(max(cursor, start), stop, name, "known")
        cursor = max(cursor, stop)
    opaque(cursor, size)
    return regions, coverage


class PeFinish(PeState):
    def parse_data(self, node):
        ctx = node.ctx()
        value = node._value
        window = ctx.parser().window()
        total = window.end()
        if total is None:
            _read(ctx, ctx.minimum_size - 1, 1, "last byte of declared image")
            total = window.end()
            if total is None:
                reader = window.extraction.open()
                if isinstance(reader, pparse.Range):
                    total = window.start + reader.length()
                else:
                    raise ctx.not_enough(1, 0, "final PE extraction size")
        size = total - window.start
        if size < ctx.minimum_size:
            raise _short(window.start + size, ctx.minimum_size - size, 0, "declared image")
        _read(ctx, size - 1, 1, "last extraction byte")
        value["regions"], value["coverage"] = _regions(value, ctx.known, size)
        ctx.known = []
        ctx._next_state(PeComplete)
        return pparse.ASCEND
