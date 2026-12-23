"""Cambricon offline model states. Two unrelated layouts; each was seen in one file. See docs/formats/FORMAT-cambricon.md."""

from __future__ import annotations

import struct
from typing import Any, Dict, List, Optional, Tuple

import thirdparty.pparse.lib as pparse
from thirdparty.pparse.lib.derive import SourceWindow
from thirdparty.pparse.lib.records import RecordReader

TEXT_MAGIC = b"cambricon_offline"
BINARY_MAGIC = b"\x7fMEF"
# Text layout: fixed places in front of the segment table, whose own place is found by its contents.
TEXT_BLOBS = 0x95
TABLE_LIMIT = 1 << 16
ALIGNMENT = 256  # of device addresses in the segment table
# Binary layout.
BODY_POINTER = 0x424
BODY_TAGS = (b"wfcs", b"CDHB")
FUNCTION_TAGS = (b"hdxf", b"ZLYF")
TENSOR_MAGIC = 0x14260609
MAX_FUNCTIONS = 4096


class CambriconState(pparse.State):
    """Base class of Cambricon parser states."""


class Complete(CambriconState, pparse.CompleteState):
    """Terminal state."""


class SegmentData(CambriconState):
    def parse_data(self, node: pparse.Node) -> object:
        ctx = node.ctx()
        node._value = ctx.read_exact(ctx.left(), "Cambricon segment")
        ctx._next_state(Complete)
        return pparse.ASCEND


def _bad(message: str) -> pparse.UnsupportedFormatException:
    return pparse.UnsupportedFormatException(message)


def _segment(node: pparse.Node, window: SourceWindow, offset: int, length: int, **fields: Any) -> Dict[str, Any]:
    reader = window.data.open(window.start + offset)
    data = node.ctx().parser().new_node(node, reader=reader, length=length, state=SegmentData)
    return dict(fields, offset=offset, nbytes=length, data=data)


class Start(CambriconState):
    def parse_data(self, node: pparse.Node) -> object:
        ctx = node.ctx()
        head = bytes(ctx.peek_exact(4, "Cambricon magic"))
        if head == BINARY_MAGIC:
            ctx._next_state(BinaryHeader)
        elif bytes(ctx.peek_exact(len(TEXT_MAGIC), "Cambricon magic")) == TEXT_MAGIC:
            ctx._next_state(TextHeader)
        else:
            raise _bad("not a Cambricon offline model: bad magic")
        return pparse.AGAIN


# ----- cambricon_offlineV1 -----
class TextHeader(CambriconState):
    """The version string, then the input and the output: ``u32 1, n, c, h, w`` and the device address range of each."""

    def parse_data(self, node: pparse.Node) -> object:
        ctx = node.ctx()
        raw = bytes(ctx.peek_exact(TEXT_BLOBS + 4 + 2 * 36, "Cambricon header"))
        blobs = []
        for index, name in enumerate(("input", "output")):
            count, n, c, h, w, begin, end = struct.unpack_from("<5I2Q", raw, TEXT_BLOBS + 4 + 36 * index)
            if count != 1 or end <= begin:
                raise _bad(f"Cambricon V1: no {name} description at offset {TEXT_BLOBS + 4 + 36 * index}")
            blobs.append(dict(name=name, dims=[n, c, h, w], address=begin, device_bytes=end - begin))
        node._value.update(
            variant="text", version=raw[:TEXT_BLOBS].split(b"\0")[0].decode("ascii", "replace"), blobs=blobs, segments=[], table=None
        )
        ctx._next_state(TextSegments)
        return pparse.AGAIN


def find_segments(head: bytes) -> Optional[Tuple[int, int, List[Tuple[int, int, str]]]]:
    """``(table offset, data offset, [(address, bytes, kind)])``.

    The table is ``u64 n, n x (u64 address, u64 bytes)``, then the same again for code. Addresses run on, each rounded up to
    256, from the first data segment to the last code segment; nothing else in a header does that.
    """
    for at in range(TEXT_BLOBS + 76, len(head) - 24):
        count = struct.unpack_from("<Q", head, at)[0]
        if not 2 <= count <= TABLE_LIMIT // 16:
            continue
        rows: List[Tuple[int, int, str]] = []
        place, total = at, count
        for kind in ("data", "code"):
            if place + 8 + 16 * total > len(head):
                break
            for index in range(total):
                address, size = struct.unpack_from("<QQ", head, place + 8 + 16 * index)
                if not size or (rows and address != -(-(rows[-1][0] + rows[-1][1]) // ALIGNMENT) * ALIGNMENT):
                    break
                rows.append((address, size, kind))
            else:
                place += 8 + 16 * total
                if kind == "code":
                    return at, place, rows
                if place + 8 > len(head):
                    break
                total = struct.unpack_from("<Q", head, place)[0]
                if not 1 <= total <= TABLE_LIMIT // 16:
                    break
                continue
            break
    return None


class TextSegments(CambriconState):
    def parse_data(self, node: pparse.Node) -> object:
        ctx = node.ctx()
        window = SourceWindow(ctx.parser().source())
        head = window.read(window.start, TABLE_LIMIT)
        found = find_segments(head)
        if found is None:
            if len(head) < TABLE_LIMIT:
                raise ctx.not_enough(len(head) + 1, len(head), "Cambricon segment table")
            raise _bad("Cambricon V1: no segment table")
        table, offset, rows = found
        end = offset + sum(size for _address, size, _kind in rows)
        if not window.read(window.start + end - 1, 1):
            raise ctx.not_enough(end, window.remaining(window.start) or 0, "Cambricon segments")
        for index, (address, size, kind) in enumerate(rows):
            node._value["segments"].append(_segment(node, window, offset, size, index=index, kind=kind, address=address))
            offset += size
        node._value.update(table=table, end=end)
        ctx._next_state(Complete)
        return pparse.ASCEND


# ----- \x7fMEF -----
class BinaryHeader(CambriconState):
    """Name, then (after leftover process memory) the place and size of the body."""

    def parse_data(self, node: pparse.Node) -> object:
        ctx = node.ctx()
        record = RecordReader(ctx, "Cambricon header")
        _magic, version, one, length = record.unpack("4s3I")
        if length > BODY_POINTER - 0x10:
            raise _bad(f"Cambricon MEF: name of {length} bytes")
        name = record.take(length).decode("utf-8", "replace")
        record.skip(BODY_POINTER - 0x10 - length)
        offset, size = record.unpack("QQ")
        if offset < BODY_POINTER + 16 or size < 24:
            raise _bad("Cambricon MEF: impossible body offset or size")
        node._value.update(
            variant="binary", version_field=version, u32_8=one, name=name, header_length=record.offset, body=[offset, size], functions=[]
        )
        record.skip(offset + size - record.offset)
        tags = _tags(record.window, offset, size)
        if tags != BODY_TAGS:
            raise _bad(f"Cambricon MEF: body marked {tags}, not {BODY_TAGS}")
        node._value["function_count"] = struct.unpack("<I", record.window.read(record.window.start + offset + 16, 4))[0]
        node._value["end"] = offset + size
        if node._value["function_count"] > MAX_FUNCTIONS:
            raise _bad("Cambricon MEF: too many functions")
        ctx.skip(offset + 20)
        ctx._next_state(Function)
        return pparse.AGAIN


def _tags(window: SourceWindow, offset: int, size: int) -> Tuple[bytes, bytes]:
    return window.read(window.start + offset, 4), window.read(window.start + offset + size - 4, 4)


class Function(CambriconState):
    """``u64 size`` and the tagged compiled function, then its inputs, outputs and name."""

    def parse_data(self, node: pparse.Node) -> object:
        ctx = node.ctx()
        root = node._value
        if len(root["functions"]) == root["function_count"]:
            ctx._next_state(Complete)
            return pparse.ASCEND
        record = RecordReader(ctx, "Cambricon function")
        size = record.number("Q")
        offset = record.offset
        if size < 24 or offset + size > root["end"]:
            raise _bad(f"Cambricon MEF: function of {size} bytes at offset {offset} leaves the body")
        if _tags(record.window, offset, size) != FUNCTION_TAGS:
            raise _bad(f"Cambricon MEF: function at offset {offset} is not marked")
        record.skip(size)
        described = record.offset
        inputs, outputs = self._tensors(record), self._tensors(record)
        name = record.take(self._small(record)).decode("utf-8", "replace")
        record.skip(-record.offset % 4)
        record.commit()
        root["functions"].append(
            _segment(node, record.window, offset, size, name=name, inputs=inputs, outputs=outputs, described=described,
                     extent=record.offset - offset)
        )  # fmt: skip
        return pparse.AGAIN

    @staticmethod
    def _small(record: RecordReader) -> int:
        value = record.number("I")
        if value > 4096:
            raise _bad(f"Cambricon MEF: count {value} at offset {record.offset - 4}")
        return value

    def _tensors(self, record: RecordReader) -> List[Dict[str, Any]]:
        """``u64 bytes`` (its own eight included), a mark, the rank, the dimensions and six numbers."""
        found = []
        for _ in range(self._small(record)):
            size, mark, rank = record.unpack("QII")
            if mark != TENSOR_MAGIC or rank > 8 or size != 40 + 4 * rank:
                raise _bad(f"Cambricon MEF: no tensor description at offset {record.offset - 16}")
            dims, fields = list(record.unpack(f"{rank}I")), list(record.unpack("6I"))
            found.append(dict(dims=dims, fields=fields))
        return found
