"""States of Samsung .nnc files (docs/formats/FORMAT-nnc.md).

Header -> FlatBuffer model -> NCP header -> one NCP vector per step -> region map. The root value holds
``container``, ``wrapper_version``, ``sections``, ``model`` (the FlatBuffer tree), ``ncp``, ``regions`` and
``problems`` (values that break a rule; the parse keeps what it has).
"""

from __future__ import annotations

import struct

import thirdparty.pparse.lib as pparse
from thirdparty.pparse.lazy.flatbuffers import configure_pparser as flatbuffers
from thirdparty.pparse.lazy.nnc import meta
from thirdparty.pparse.lib.derive import SourceWindow


class NncState(pparse.State):
    """Base state of the nnc parser."""


class NncComplete(NncState, pparse.CompleteState):
    """Terminal state."""


def _require(ctx: pparse.NodeContext, window: SourceWindow, offset: int, length: int, what: str) -> bytes:
    """``length`` bytes at extraction-relative ``offset``, or "not enough data" (the state re-runs)."""
    data = window.read(window.start + offset, length)
    if len(data) != length:
        raise ctx.not_enough(length, len(data), what)
    return data


def _available(ctx: pparse.NodeContext, window: SourceWindow, end: int, what: str) -> None:
    """Require the byte before extraction-relative ``end``, without reading the range."""
    if end > 0 and not window.read(window.start + end - 1, 1):
        raise ctx.not_enough(end, 0, what)


def _child(source: pparse.Extraction, window: SourceWindow, name: str, offset: int, length: int) -> pparse.Extraction:
    reader = pparse.Range(window.data.open(window.start + offset), length)
    return pparse.BytesExtraction.child_of(source, f"{source.name()}/{name}", reader)


class NncHeader(NncState):
    def parse_data(self, node: pparse.Node) -> int:
        ctx = node.ctx()
        source = ctx.parser().source()
        window = SourceWindow(source)
        head = _require(ctx, window, 0, 8, "nnc signature")
        sections: list[dict] = []
        if head[:4] == meta.WRAPPER_MAGIC:
            header = _require(ctx, window, 0, meta.WRAPPER.size, "NNC3 header")
            _, version, fb_offset, pad_0c, fb_size, count, pad_1c = meta.WRAPPER.unpack(header)
            header_end = meta.WRAPPER.size + count * meta.SECTION.size
            if not 1 <= count <= meta.MAX_SECTIONS or fb_offset < header_end or fb_size < 8:
                raise pparse.UnsupportedFormatException("Invalid NNC3 header")
            table = _require(ctx, window, meta.WRAPPER.size, count * meta.SECTION.size, "NNC3 section records")
            for index, pad, offset, size in meta.SECTION.iter_unpack(table):
                # Section offsets are relative to the FlatBuffer.
                sections.append({"index": index, "pad": pad, "offset": fb_offset + offset, "size": size})
            _available(ctx, window, fb_offset + fb_size, "ENNC FlatBuffer")
            if _require(ctx, window, fb_offset + 4, 4, "ENNC identifier") != meta.IDENTIFIER:
                raise pparse.UnsupportedFormatException("NNC3 wrapper without an ENNC FlatBuffer")
            node._value.update(
                container="NNC3", wrapper_version=version, header_size=header_end, pads=[pad_0c, pad_1c],
                flatbuffer={"offset": fb_offset, "size": fb_size},
            )
            model_source = _child(source, window, "model.ennc", fb_offset, fb_size)
        elif head[4:8] == meta.IDENTIFIER:
            node._value.update(container="ENNC", wrapper_version=None, flatbuffer={"offset": 0, "size": None})
            model_source = source
        else:
            raise pparse.UnsupportedFormatException("Neither NNC3 nor ENNC")

        node._value.update(sections=sections, problems=[])
        schema = flatbuffers(**meta.SCHEMA_OPTIONS, required_children=True)
        model = schema(model_source, "ennc").new_result_root(parent=node)
        node._value["model"] = model
        ctx.queue(model, required=True)
        ctx._next_state(NncModel)
        return pparse.AGAIN


def _field(table: pparse.Node, name: str, default=None):
    value = table.value.get(name, default)
    while isinstance(value, pparse.Node):
        value = value.value
    return value


def inline_location(window: SourceWindow, table: pparse.Node) -> tuple[int, int]:
    """Extraction-relative ``(offset, length)`` of ``Buffer.data`` (slot 0) of the Buffer at ``table``."""
    position = table.tell()  # absolute in the Data
    vtable = position - struct.unpack("<i", window.read(position, 4))[0]
    field = position + struct.unpack("<H", window.read(vtable + 4, 2))[0]
    vector = field + struct.unpack("<I", window.read(field, 4))[0]
    (length,) = struct.unpack("<I", window.read(vector, 4))
    return vector + 4 - window.start, length


def _find_ncp(node: pparse.Node, window: SourceWindow) -> dict | None:
    """Where the NCP is: wrapper section 0, or the buffer of the ``NPU_BINARY`` tensor."""
    sections = node._value["sections"]
    if sections:
        return {"offset": sections[0]["offset"], "length": sections[0]["size"]}
    root = node._value["model"].value["root_table"]
    buffers = _field(root, "buffers", [])
    for subgraph in _field(root, "subgraphs", []):
        for tensor in _field(subgraph, "tensors", []):
            if _field(tensor, "name") != meta.NCP_TENSOR:
                continue
            index = _field(tensor, "buffer", 0)
            if index >= len(buffers) or "data" not in buffers[index].value:
                return None
            offset, length = inline_location(window, buffers[index])
            return {"offset": offset, "length": length}
    return None


class NncModel(NncState):
    def parse_data(self, node: pparse.Node) -> int:
        ctx = node.ctx()
        window = SourceWindow(ctx.parser().source())
        ncp = _find_ncp(node, window)
        if ncp is None:
            node._value["ncp"] = None
            node._value["problems"].append("no NPU_BINARY buffer: NCP not located")
            ctx._next_state(NncRegions)
        else:
            node._value["ncp"] = ncp
            ctx._next_state(NncNcpHeader)
        return pparse.AGAIN


def _text(raw: bytes) -> str:
    return raw.split(b"\0", 1)[0].decode("utf-8", "replace")


class NncNcpHeader(NncState):
    def parse_data(self, node: pparse.Node) -> int:
        ctx = node.ctx()
        window = SourceWindow(ctx.parser().source())
        ncp = node._value["ncp"]
        problems = node._value["problems"]
        base, length = ncp["offset"], ncp["length"]
        if length < meta.NCP_PREFIX.size:
            problems.append("NCP shorter than its header")
            ctx._next_state(NncRegions)
            return pparse.AGAIN

        prefix = _require(ctx, window, base, meta.NCP_PREFIX.size, "NCP header")
        magic, version, hdr_size, intrinsic, abi = meta.NCP_PREFIX.unpack(prefix)
        if magic != meta.NCP_MAGIC:
            problems.append(f"NCP magic is {magic:#x}")
            ctx._next_state(NncRegions)
            return pparse.AGAIN
        fields = {
            "magic": magic, "hdr_version": version, "hdr_size": hdr_size,
            "intrinsic_version": intrinsic, "abi_version": abi,
        }
        layout = meta.NCP_LAYOUTS.get(version)
        if layout is None or length < layout.header_size:
            problems.append(f"NCP version {version} is unknown" if layout is None else "NCP header is cut short")
            ncp["header"] = fields
            ctx._next_state(NncRegions)
            return pparse.AGAIN

        header = _require(ctx, window, base, layout.header_size, "NCP header")

        def u32(at: int) -> int:
            return struct.unpack_from("<I", header, at)[0]

        if u32(layout.header_size - 4) != meta.NCP_END_MAGIC:
            problems.append("NCP header does not end with its magic")
        offset, width = layout.model_name
        fields["model_name"] = _text(header[offset : offset + width])
        fields["build"] = [_text(header[at : at + size]) for at, size in layout.build_strings]
        fields["body_offset"], fields["body_size"] = u32(layout.body_field), u32(layout.body_field + 4)

        vectors = {}
        for name, (offset_at, count_at, size) in layout.vectors.items():
            start = u32(offset_at)
            count = u32(count_at) if count_at is not None else int(start != 0)
            if not count:
                continue
            if count * size > meta.MAX_VECTOR_BYTES or start < layout.header_size or start + count * size > length:
                problems.append(f"NCP {name} vector ({count} records at {start:#x}) lies outside the NCP")
                continue
            vectors[name] = {"offset": base + start, "count": count, "record_size": size}
        ncp.update(header=fields, header_size=layout.header_size, vectors=vectors)
        ctx._next_state(NncNcpVector)
        return pparse.AGAIN


class NncNcpVector(NncState):
    """One vector per run: the first in the directory that has no records yet."""

    def parse_data(self, node: pparse.Node) -> int:
        ctx = node.ctx()
        window = SourceWindow(ctx.parser().source())
        for name, vector in node._value["ncp"]["vectors"].items():
            if "records" in vector:
                continue
            size = vector["record_size"]
            data = _require(ctx, window, vector["offset"], vector["count"] * size, f"NCP {name} vector")
            # Records are arrays of u32.
            vector["records"] = [list(words) for words in struct.iter_unpack(f"<{size // 4}I", data)]
            return pparse.AGAIN
        ctx._next_state(NncRegions)
        return pparse.AGAIN


def _region(kind: str, name: str, offset: int, length: int, evidence: str) -> dict:
    return {"kind": kind, "name": name, "offset": offset, "length": length, "evidence": evidence}


def _ncp_data(node: pparse.Node) -> list[dict]:
    """Instruction, weight, constant and kernel ranges named by the NCP vectors."""
    value = node._value
    ncp, problems, sections = value["ncp"], value["problems"], value["sections"]
    layout = meta.NCP_LAYOUTS[ncp["header"]["hdr_version"]]
    base, vectors = ncp["offset"], ncp["vectors"]
    body = base + ncp["header"]["body_offset"]
    body_end = body + ncp["header"]["body_size"]
    out: list[dict] = []

    def records(name: str) -> list[list[int]]:
        return vectors.get(name, {}).get("records", [])

    def word(record: list[int], at: int) -> int:
        return record[at // 4]

    def add(name: str, start: int, length: int, low: int, high: int, evidence: str) -> None:
        if start < low or start + length > high:
            problems.append(f"{name} ({length} bytes at {start:#x}) lies outside its bounds")
        else:
            out.append(_region("opaque", name, start, length, evidence))

    for i, record in enumerate(records("group")):
        offset_at, size_at = layout.group
        if word(record, size_at):
            add(f"isa[{i}]", body + word(record, offset_at), word(record, size_at), body, body_end, "NCP group record")

    addresses = records("address")
    # v27 data addresses count from the NCP start, later versions from the body.
    data_base = base if ncp["header"]["hdr_version"] == 27 else body
    seen: dict[str, int] = {}
    ranges: set[tuple[int, int]] = set()
    for record in records("memory"):
        kind = layout.memory_data.get(word(record, 0))
        if kind is None:
            continue
        index = word(record, layout.memory_address_index)
        if index >= len(addresses):
            problems.append(f"NCP memory record: address index {index} out of range")
            continue
        offset_at, size_at = layout.address
        offset, length = word(addresses[index], offset_at), word(addresses[index], size_at)
        if not length:
            continue
        start, low, high = data_base + offset, base, base + ncp["length"]
        if len(sections) == 3 and kind in ("weight", "cdata"):
            section = sections[1 if kind == "weight" else 2]
            if section["size"] != length:
                problems.append(f"{kind}: {length} bytes in the NCP, {section['size']} in its section")
                continue
            start, low, high = section["offset"], section["offset"], section["offset"] + length
        if (start, length) in ranges:
            continue  # two memory records of one range
        ranges.add((start, length))
        k = seen[kind] = seen.get(kind, -1) + 1
        add(f"{kind}[{k}]", start, length, low, high, "NCP memory and address records")
    return out


def _known_regions(node: pparse.Node, size: int) -> list[dict]:
    value = node._value
    ncp, flatbuffer = value["ncp"], value["flatbuffer"]
    out: list[dict] = []
    header = ncp.get("header") if ncp else None
    parsed = ncp is not None and "vectors" in ncp

    if value["container"] == "NNC3":
        out.append(_region("structure", "nnc3_header", 0, value["header_size"], "NNC3 header"))
        out.append(_region("structure", "ennc_flatbuffer", flatbuffer["offset"], flatbuffer["size"], "NNC3 header"))
    elif ncp is None:
        out.append(_region("structure", "ennc_flatbuffer", 0, size, "ENNC identifier"))
    else:
        # The NCP sits inside Buffer.data, with FlatBuffer tables before and after it.
        end = ncp["offset"] + ncp["length"]
        if parsed:
            body_end = ncp["offset"] + header["body_offset"] + header["body_size"]
            if ncp["offset"] < body_end <= end:
                end = body_end
        out.append(_region("structure", "ennc_flatbuffer", 0, ncp["offset"], "ENNC identifier"))
        out.append(_region("structure", "ennc_flatbuffer_tail", end, size - end, "FlatBuffer tables after the NCP"))

    if header is None:
        return out
    if not parsed:
        out.append(_region("structure", "ncp_header", ncp["offset"], meta.NCP_PREFIX.size, "NCP common words"))
        out.append(_region(
            "opaque", "ncp_unparsed", ncp["offset"] + meta.NCP_PREFIX.size, ncp["length"] - meta.NCP_PREFIX.size,
            f"NCP version {header['hdr_version']} layout not applied",
        ))
        return out
    evidence = "inferred NCP v29 layout" if header["hdr_version"] == 29 else "Samsung driver headers"
    out.append(_region("structure", "ncp_header", ncp["offset"], ncp["header_size"], evidence))
    for name, vector in ncp["vectors"].items():
        length = vector["count"] * vector["record_size"]
        out.append(_region("structure", f"ncp_{name}", vector["offset"], length, evidence))
    return out + _ncp_data(node)


def _gap(window: SourceWindow, start: int, end: int) -> dict:
    """``padding`` when every byte is zero, else ``opaque``."""
    zero = end - start <= meta.MAX_PADDING_CHECK
    at = start
    while zero and at < end:
        chunk = window.read(window.start + at, min(1 << 20, end - at))
        zero = bool(chunk) and not any(chunk)
        at += len(chunk)
    if zero:
        return {**_region("padding", "zero padding", start, end - start, "zero fill between regions"), "fill": 0}
    return _region("opaque", "unassigned bytes", start, end - start, "outside every known structure")


class NncRegions(NncState):
    def parse_data(self, node: pparse.Node) -> int:
        ctx = node.ctx()
        source = ctx.parser().source()
        window = SourceWindow(source)
        size = window.remaining(window.start)
        if size is None:
            raise ctx.not_enough(1, 0, "end of the file")
        for section in node._value["sections"]:
            _available(ctx, window, section["offset"] + section["size"], "NNC3 section")

        # A retry rebuilds the list, so problems found here must not be added twice.
        before = len(node._value["problems"])
        try:
            known = _known_regions(node, size)
            regions: list[dict] = []
            cursor = 0
            for region in sorted(known, key=lambda r: (r["offset"], r["length"])):
                offset, length = region["offset"], region["length"]
                if length <= 0:
                    continue
                if offset + length > size:
                    raise ctx.not_enough(length, max(0, size - offset), region["name"])
                if offset < cursor:
                    node._value["problems"].append(f"{region['name']} at {offset:#x} overlaps another region")
                    continue
                if offset > cursor:
                    regions.append(_gap(window, cursor, offset))
                regions.append(region)
                cursor = offset + length
            if cursor < size:
                regions.append(_gap(window, cursor, size))
        except Exception:
            del node._value["problems"][before:]
            raise

        for i, section in enumerate(node._value["sections"]):
            name = meta.SECTION_NAMES[i] if i < len(meta.SECTION_NAMES) else f"section{i}.bin"
            _child(source, window, name, section["offset"], section["size"])
        node._value["regions"] = regions
        ctx._next_state(NncComplete)
        return pparse.ASCEND
