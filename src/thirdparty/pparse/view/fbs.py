"""Helpers for views over the schema-driven FlatBuffers reader."""

from __future__ import annotations

import struct
from typing import Any, Dict, Iterable, List, NamedTuple, Tuple

import thirdparty.pparse.lib as pparse


def unwrap(value: Any) -> Any:
    """Follow flatbuffers nodes down to the value (a dict, list, scalar, or an unloaded blob).

    A table that the file does not fully hold (truncated, or an offset past the end) reads as ``None``.
    """
    try:
        while isinstance(value, pparse.Node):
            value = value.value
    except pparse.EndOfDataException:
        return None
    return value


def get(table: Any, key: str, default: Any = None) -> Any:
    """One field of a table, unwrapped; ``default`` when the table or the field is absent."""
    table = unwrap(table)
    value = unwrap(table.get(key)) if isinstance(table, dict) else None
    return default if value is None else value


def items(table: Any, key: str) -> list:
    """A vector field as a list of unwrapped elements."""
    return [unwrap(item) for item in get(table, key, [])]


def union_type(node: Any) -> str:
    """Schema table name (without namespace) of the table a node holds, or ``""``."""
    while isinstance(node, pparse.Node):
        desc = node.ctx().type_desc()
        if isinstance(desc, dict) and "fields" in desc:
            return desc.get("name", "").split(".")[-1]
        node = node.value
    return ""


def root_table(view: Any) -> dict:
    return unwrap((unwrap(view.root_node()) or {}).get("root_table")) or {}


def vector_span(window: Any, table: pparse.Node, slot: int) -> Tuple[int, int]:
    """Extraction-relative ``(offset, count)`` of a vector field's elements, read from the table's own vtable.

    ``slot`` is the field id; ``(0, 0)`` when the field is absent. Works whether the vector is loaded or deferred.
    """
    while isinstance(table._value, pparse.Node):
        table = table._value

    def number(fmt: str, at: int) -> int:
        size = struct.calcsize(fmt)
        data = window.read(at, size)
        if len(data) != size:
            raise pparse.EndOfDataException(f"vector field {slot} of the table at {at} lies outside the file")
        return struct.unpack(fmt, data)[0]

    at = table.tell()
    vtable = at - number("<i", at)
    if number("<H", vtable) < 6 + 2 * slot:
        return 0, 0
    field = number("<H", vtable + 4 + 2 * slot)
    if not field:
        return 0, 0
    target = at + field + number("<I", at + field)
    return target + 4 - window.start, number("<I", target)


# ----- object extents (docs/formats/FORMAT-circle.md, "File map") -----

_WIDTH = {"bool": 1, "byte": 1, "ubyte": 1, "utype": 1, "short": 2, "ushort": 2, "int": 4, "uint": 4, "float": 4,
          "long": 8, "ulong": 8, "double": 8, "union": 4}  # fmt: skip


class Extent(NamedTuple):
    """Bytes of one FlatBuffers object. ``kind``: vtable, table, vector, string or payload (a byte vector's data)."""

    offset: int
    length: int
    kind: str
    name: str


def extents(window: Any, schema: Any, start: int = 0, max_objects: int = 5_000_000) -> Tuple[List[Extent], List[str]]:
    """Every object reachable from the root table, once each, plus the problems met on the way.

    Reads only structure: vtables, tables, reference vectors and length prefixes, never the elements of a scalar
    vector. An object that would leave the file is reported as a problem and not followed.

    Args:
        window: ``SourceWindow`` of the extraction that holds the buffer.
        schema: ``FlatbuffersSchema`` (``parser.schema``).
        start: Buffer start relative to the extraction; extents are relative to the extraction too.
    """
    end = window.end()
    size = None if end is None else end - window.start
    found: Dict[Tuple[int, int, str], Extent] = {}
    problems: List[str] = []

    def read(at: int, n: int) -> bytes:
        data = window.read(window.start + at, n) if at >= 0 else b""
        if len(data) != n:
            raise ValueError(f"{n} bytes at {at} lie outside the file")
        return data

    def u32(at: int) -> int:
        return struct.unpack("<I", read(at, 4))[0]

    def add(offset: int, length: int, kind: str, name: str) -> None:
        if size is not None and offset + length > size:
            raise ValueError(f"{kind} {offset}+{length} runs past the end")
        found.setdefault((offset, length, kind), Extent(offset, length, kind, name))

    root = start + u32(start)
    stack: List[Tuple[int, Any, str]] = [(root, schema.objects[schema.root_table_name], schema.root_table_name.split(".")[-1])]
    seen = set()
    while stack:
        at, desc, name = stack.pop()
        if (at, desc["name"]) in seen:
            continue
        if len(seen) >= max_objects:
            problems.append(f"stopped after {max_objects} tables")
            break
        seen.add((at, desc["name"]))
        try:
            vtable = at - struct.unpack("<i", read(at, 4))[0]
            vsize, tsize = struct.unpack("<HH", read(vtable, 4))
            if vsize < 4 or vsize % 2 or tsize < 4:
                raise ValueError(f"bad vtable at {vtable}")
            slots = struct.unpack(f"<{vsize // 2 - 2}H", read(vtable + 4, vsize - 4))
            add(vtable, vsize, "vtable", name)
            add(at, tsize, "table", name)
        except ValueError as error:
            problems.append(f"{name}: {error}")
            continue
        fields = {field.get("id", 0): field for field in desc.get("fields", [])}
        for index, slot in enumerate(slots):
            field = fields.get(index)
            if not slot or field is None:
                continue
            kind = field["type"]["base_type"].lower()
            path = f"{name}.{field['name']}"
            try:
                if kind == "string":
                    target = at + slot + u32(at + slot)
                    add(target, 4 + u32(target) + 1, "string", path)
                elif kind == "vector":
                    target = at + slot + u32(at + slot)
                    stack.extend(_vector(schema, field["type"], target, path, u32, read, add))
                elif kind == "union":
                    tag = read(at + slots[index - 1], 1)[0] if index and slots[index - 1] else 0
                    member = schema.union_member(schema.enums[fields[index - 1]["type"]["index"]], tag)
                    if member is not None:
                        target = at + slot + u32(at + slot)
                        child = schema.objects_by_index[member["union_type"]["index"]]
                        if child.get("is_struct"):
                            add(target, child["bytesize"], "table", path)
                        else:
                            stack.append((target, child, path))
                    else:
                        problems.append(f"{path}: union tag {tag} has no table in the schema")
                elif kind == "obj":
                    child = schema.objects_by_index[field["type"]["index"]]
                    if not child.get("is_struct"):
                        stack.append((at + slot + u32(at + slot), child, path))
            except (ValueError, pparse.UnsupportedFormatException) as error:
                problems.append(f"{path}: {error}")
    return sorted(found.values()), problems


def _vector(schema: Any, kind: Dict[str, Any], at: int, path: str, u32: Any, read: Any, add: Any) -> List[Tuple[int, Any, str]]:
    """Record the vector at ``at``; return the tables it refers to."""
    count, element = u32(at), kind["element"].lower()
    if element in ("obj", "string"):
        desc = schema.objects_by_index[kind["index"]] if element == "obj" else None
        if desc is not None and desc.get("is_struct"):
            add(at, 4 + count * desc["bytesize"], "vector", path)
            return []
        add(at, 4 + 4 * count, "vector", path)
        offsets = struct.unpack(f"<{count}I", read(at + 4, 4 * count))
        targets = [at + 4 + 4 * i + offset for i, offset in enumerate(offsets)]
        if desc is not None:
            return [(target, desc, f"{path}[{i}]") for i, target in enumerate(targets)]
        for i, target in enumerate(targets):
            add(target, 4 + u32(target) + 1, "string", f"{path}[{i}]")
        return []
    if element in ("ubyte", "byte"):
        add(at, 4, "vector", path)
        if count:
            add(at + 4, count, "payload", path)
        return []
    add(at, 4 + count * _WIDTH[element], "vector", path)
    return []


def file_map(window: Any, found: Iterable[Extent], extra: Iterable[Dict[str, Any]] = (), start: int = 0, head: int = 8) -> List[Dict[str, Any]]:
    """Regions in file order that name every byte (interim ``pparse-regions`` shape).

    Neighbouring vtables, tables, vectors and strings become one ``structure`` region, byte vectors are ``data``;
    ``extra`` regions (external buffers, embedded files) replace what they cover. A hole is ``padding`` when it is one
    fill byte, else ``opaque``. ``head`` is the length of the FlatBuffers header (0 for a map of something else).
    """
    end = window.end()
    if end is None:
        raise pparse.EndOfDataException("file size is not known yet")
    size = end - window.start
    pieces = [dict(kind="structure", name="root offset + file identifier", offset=start, length=min(head, size), evidence="E5")] if head else []
    named = {(region["offset"], region["length"]) for region in extra}
    for item in found:
        if (item.offset, item.length) not in named:
            payload = item.kind == "payload"
            pieces.append(dict(kind="data" if payload else "structure", name=item.name if payload else "flatbuffers objects",
                               offset=item.offset, length=item.length, evidence="E5"))
    pieces += [dict(region) for region in extra]
    regions: List[Dict[str, Any]] = []
    cursor = 0
    for piece in sorted(pieces, key=lambda region: (region["offset"], -region["length"])) + [dict(offset=size, length=0)]:
        offset, stop = piece["offset"], min(piece["offset"] + piece["length"], size)
        if offset > cursor:
            regions.append(gap(window, cursor, min(offset, size) - cursor))
            cursor = min(offset, size)
        if stop <= cursor:
            continue
        piece.update(offset=cursor, length=stop - cursor)
        last = regions[-1] if regions else None
        if last and piece["kind"] == last["kind"] == "structure" and piece["name"] == last["name"]:
            last["length"] += piece["length"]
        else:
            regions.append(piece)
        cursor = stop
    return regions


def gap(window: Any, offset: int, length: int, limit: int = 1 << 20) -> Dict[str, Any]:
    """A hole between known regions: ``padding`` when it is one fill byte, else ``opaque``."""
    sample = window.read(window.start + offset, min(length, limit))
    if len(sample) == length and sample.count(sample[:1]) == length and sample[:1] in (b"\0", b"\xff"):
        return dict(kind="padding", name="padding", offset=offset, length=length, fill=sample[0], evidence="E4")
    return dict(kind="opaque", name="unparsed", offset=offset, length=length, evidence="E0")


def coverage(regions: Iterable[Dict[str, Any]]) -> Dict[str, Any]:
    """Bytes per region kind; ``known`` is everything but ``opaque`` and ``encrypted``."""
    by_kind: Dict[str, int] = {}
    for region in regions:
        by_kind[region["kind"]] = by_kind.get(region["kind"], 0) + region["length"]
    total = sum(by_kind.values())
    known = total - by_kind.get("opaque", 0) - by_kind.get("encrypted", 0)
    return dict(total=total, by_kind=by_kind, known=known, fraction=known / total if total else 1.0)


INT_TYPES = ("byte", "ubyte", "short", "ushort", "int", "uint", "long", "ulong")


def to_plain(value: Any, schema: Any, limit: int = 100_000, max_depth: int = 32, errors: Any = None) -> Any:
    """A parsed FlatBuffers value as plain Python: enum fields by name, union members as ``{"type": name, ...}``.

    The parser keeps a union's table under its ``X_type`` field; here it is ``X``. ``limit`` caps the number of values
    visited and ``max_depth`` the nesting, so a hostile nested buffer cannot make this run long; past either the value
    is ``"..."``. Values that fail to load read as ``None`` and their errors go to ``errors`` (a list) when given.
    """
    budget = [limit]

    def enum_name(index: int, number: Any) -> Any:
        if not isinstance(number, int) or not 0 <= index < len(schema.enums):
            return number
        for entry in schema.enums[index].get("values", []):
            if int(entry.get("value", 0)) == number:
                return entry["name"]
        return number

    def convert(item: Any, field: Any, depth: int) -> Any:
        budget[0] -= 1
        if budget[0] < 0 or depth > max_depth:
            return "..."
        desc = None
        while isinstance(item, pparse.Node):
            try:
                found = item.ctx().type_desc()
            except Exception:
                found = None
            if isinstance(found, dict) and "fields" in found:
                desc = found
            try:
                item = item.value
            except (pparse.EndOfDataException, pparse.UnsupportedFormatException) as error:
                if errors is not None:
                    errors.append(error)
                return None
        kind = (field or {}).get("type", {}) if isinstance(field, dict) else {}
        if isinstance(item, dict):
            fields = {f["name"]: f for f in (desc or {}).get("fields", [])}
            out = {}
            for key, child in item.items():
                field_type = fields.get(key, {}).get("type", {})
                union = field_type.get("base_type", "").lower() == "utype" and key.endswith("_type")
                converted = convert(child, fields.get(key), depth + 1)
                if union and isinstance(converted, dict):
                    out[key[:-5]] = converted
                elif union:  # the type tag without its table: keep the tag, by name
                    out[key] = enum_name(field_type.get("index", -1), converted)
                else:
                    out[key] = converted
            if desc and field is not None and kind.get("base_type", "").lower() == "utype":
                out = {"type": desc.get("name", "").split(".")[-1], **out}
            return out
        if isinstance(item, (list, tuple)):
            element = kind.get("element", "").lower()
            if element in INT_TYPES and "index" in kind and kind.get("index", -1) >= 0:
                return [enum_name(kind["index"], convert(child, None, depth + 1)) for child in item]
            return [convert(child, {"type": {"base_type": kind.get("element", "")}} if element else None, depth + 1) for child in item]
        if isinstance(item, (bytes, bytearray, memoryview)):
            return bytes(item)
        if kind.get("base_type", "").lower() in INT_TYPES and kind.get("index", -1) >= 0:
            return enum_name(kind["index"], item)
        return item

    return convert(value, None, 0)


def decode(raw: bytes, options: Dict[str, Any], name: str = "nested.bin") -> Tuple[Any, List[BaseException]]:
    """Parse ``raw`` as a FlatBuffer with the schema in ``options``; ``(plain root table, errors)``."""
    import io

    extraction = pparse.BytesExtraction(name=name, reader=pparse.Range.open_ended(pparse.BytesIoData(bytes_io=io.BytesIO(raw)).open()))
    factory = pparse.default_registry().parser("thirdparty.pparse.lazy.flatbuffers")
    errors: List[BaseException] = []
    try:
        parser = factory(**options)(extraction, "flatbuffers")
        root = parser.new_result_root()
        root.load()
    except (pparse.EndOfDataException, pparse.UnsupportedFormatException) as error:
        errors.append(error)
        root = extraction._result.get("flatbuffers") if hasattr(extraction, "_result") else None
        if root is None:
            return None, errors
        parser = root.ctx().parser()
    table = unwrap(root).get("root_table") if isinstance(unwrap(root), dict) else None
    return to_plain(table, parser.schema, errors=errors), errors
