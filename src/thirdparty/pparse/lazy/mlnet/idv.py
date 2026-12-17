"""IDV schema and bounded column table-of-contents reader."""

import io
import struct

import thirdparty.pparse.lib as pparse
from thirdparty.pparse.lib.derive import source_window

from .meta import HEADER_SIZE, IDV_FMT, IDV_MAGIC, IDV_TAIL, MAX_RECORDS, MAX_TEXT, Fields, region, source_reader
from .state import Complete, MlnetState

SCALARS = {
    "Boolean": "BOOL",
    "Byte": "U8",
    "SByte": "I8",
    "Int16": "I16",
    "UInt16": "U16",
    "Int32": "I32",
    "UInt32": "U32",
    "Int64": "I64",
    "UInt64": "U64",
    "Single": "F32",
    "Double": "F64",
    "TextSpan": "STRING",
}


def version_string(version):
    return ".".join(str((version >> shift) & 0xFFFF) for shift in (48, 32, 16, 0))


def codec(fields, depth=0):
    name = fields.text()
    length = fields.leb()
    if length > MAX_TEXT or depth >= 12:
        raise pparse.UnsupportedFormatException("IDV codec descriptor exceeds reader bounds")
    offset = fields.tell()
    result = {"codec": name, "type": SCALARS.get(name), "shape": []}
    if name in ("VBuffer", "Key2"):
        data = pparse.BytesIoData(io.BytesIO(fields.take(length)))
        choices = Fields(pparse.Range(data.open(), length))
        child, _, _ = codec(choices, depth + 1)
        result["item"] = child
        result["type"] = child["type"]
        if name == "VBuffer":
            count = choices.count(4)
            result["shape"] = list(choices.unpack(f"{count}i"))
            if any(dim < 0 for dim in result["shape"]):
                raise pparse.UnsupportedFormatException("invalid IDV vector dimension")
        elif name == "Key2":
            (result["cardinality"],) = choices.unpack("Q")
        if choices.left() or child.get("opaque_parameters"):
            result["opaque_parameters"] = True
    elif length:
        fields.span(length)
        result["opaque_parameters"] = True
    return result, offset, length


class IdvHeader(MlnetState):
    def parse_data(self, node):
        ctx = node.ctx()
        raw = ctx.peek_exact(HEADER_SIZE, "IDV header")
        magic, version, compatible, toc, tail, rows, columns = struct.unpack_from(IDV_FMT, raw)
        if (
            magic != IDV_MAGIC
            or not 0x0001000100010004 <= compatible <= version
            or not HEADER_SIZE <= toc <= tail
            or rows < 0
            or not 0 <= columns <= min(MAX_RECORDS, (tail - toc) // 21)
        ):
            raise pparse.UnsupportedFormatException("invalid ML.NET IDV header")
        value = node._value
        reserved = "opaque" if any(raw[52:]) else "padding"
        value.update(
            format="idv",
            metadata={"version": version_string(version), "compatible_version": version_string(compatible)},
            header={
                "version": version,
                "compatible": compatible,
                "toc": toc,
                "tail": tail,
                "rows": rows,
                "count": columns,
            },
            columns=[],
            next_offset=toc,
            regions=[region(reserved, "reserved IDV header", 52, HEADER_SIZE - 52, "fixed 256-byte header")],
        )
        if toc > HEADER_SIZE:
            value["regions"].append(
                region(
                    "opaque",
                    "IDV data and metadata",
                    HEADER_SIZE,
                    toc - HEADER_SIZE,
                    "before the column table of contents",
                )
            )
        ctx.skip(HEADER_SIZE)
        ctx._next_state(IdvColumn)
        return pparse.AGAIN


class IdvColumn(MlnetState):
    def parse_data(self, node):
        ctx = node.ctx()
        value = node._value
        header = value["header"]
        offset = value["next_offset"]
        tail = header["tail"]
        _, base, size = source_window(ctx.parser().source())
        if len(value["columns"]) == header["count"] or header["version"] > 0x0001000100010006:
            if Fields(source_reader(node, tail, 8)).take(8) != IDV_TAIL:
                raise pparse.UnsupportedFormatException("invalid ML.NET IDV tail")
            if offset < tail:
                value["regions"].append(
                    region(
                        "opaque",
                        "unparsed IDV directory",
                        offset,
                        tail - offset,
                        "column table remainder or unsupported version",
                    )
                )
            if size is not None and size > tail + 8:
                value["regions"].append(
                    region("opaque", "trailing bytes", tail + 8, size - tail - 8, "past the IDV tail")
                )
            value["coverage"] = {
                "total": size,
                "mapped": tail
                + 8
                - sum(
                    mark["length"] for mark in value["regions"] if mark["kind"] == "opaque" and mark["offset"] < tail
                ),
            }
            ctx._next_state(Complete)
            return pparse.ASCEND
        fields = Fields(source_reader(node, offset, tail - offset))
        name = fields.text()
        layout, param_offset, param_size = codec(fields)
        (compression,) = fields.unpack("B")
        rows_per_block = fields.leb()
        lookup, metadata = fields.unpack("qq")
        if not rows_per_block or any(pos and not HEADER_SIZE <= pos <= tail for pos in (lookup, metadata)):
            raise pparse.UnsupportedFormatException("invalid IDV column lookup or metadata offset")
        if param_size and layout.get("opaque_parameters"):
            value["regions"].append(
                region(
                    "opaque",
                    f"{name} codec parameters",
                    param_offset - base,
                    param_size,
                    "unsupported codec parameterization",
                )
            )
        value["columns"].append(
            {
                "name": name,
                **layout,
                "compression": compression,
                "rows_per_block": rows_per_block,
                "lookup_offset": lookup,
                "metadata_offset": metadata,
            }
        )
        value["next_offset"] = fields.tell() - base
        return pparse.AGAIN
