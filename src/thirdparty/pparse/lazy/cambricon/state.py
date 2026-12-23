"""Cambricon offline model states. Two unrelated layouts. See docs/formats/FORMAT-cambricon.md.

The binary layout (``\\x7fMEF``) is read the way CNRT 4.10's ``cnrtLoadModel`` reads it (static reading of the library's code);
the text layout (``cambricon_offlineV1``) is older than any CNRT seen and comes from one file.
"""

from __future__ import annotations

import math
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
HEADER = 0x400  # magic, version, function count, name, then leftover writer memory
EXTENSION = 0x24  # model level and two build records, written by versions after 2019-01-10
# The versions CNRT 4.10 loads, as stored (century, year, month, day); it rejects any other.
VERSIONS = (
    (20, 18, 5, 31), (20, 19, 1, 10), (20, 19, 2, 25), (20, 19, 3, 14), (20, 19, 5, 29), (20, 19, 8, 29),
    (20, 19, 10, 30), (20, 19, 11, 23), (20, 19, 11, 30), (20, 20, 3, 23), (20, 20, 3, 30),
)  # fmt: skip
NO_EXTENSION = VERSIONS[:2]
GRAPH_LEVEL = 11  # functions of a higher model level are kernel graphs, of a lower one single kernels
GRAPH_TAGS = (b"wfcs", b"CDHB")
KERNEL_TAGS = (b"hdxf", b"ZLYF")
KERNEL_HEADER = 2  # id of the kernel section that holds the kernel's name and parallelism
KERNEL_HEADER_SIZE = 0x38
TENSOR_MAGIC = 0x14260609  # set on every tensor description by the writer
MAX_FUNCTIONS = 4096
MAX_KERNELS = 4096
MAX_NAME = 4096
MAX_RANK = 16
# cnrtDataType_t and cnrtDimOrder_t from the public cnrt.h.
DATA_TYPES = {
    0x12: "float16", 0x13: "float32", 0x14: "float64", 0x20: "int4", 0x21: "int8", 0x22: "int16", 0x23: "int32", 0x24: "int64",
    0x31: "uint8", 0x32: "uint16", 0x33: "uint32", 0x41: "fix8", 0x51: "quant8", 0x61: "bool",
}  # fmt: skip
DIM_ORDERS = {
    0x0123: "NCHW", 0x0231: "NHWC", 0x2310: "HWCN", 0x401: "TNC", 0x041: "NTC", 0x01523: "NCDHW", 0x05231: "NDHWC", 0x52310: "DHWCN",
}  # fmt: skip


def table_offset(version: bytes) -> int:
    """Where the function table starts: after the extension, unless the version is older than it."""
    return HEADER if tuple(version) in NO_EXTENSION else HEADER + EXTENSION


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
            variant="text",
            version=raw[:TEXT_BLOBS].split(b"\0")[0].decode("ascii", "replace"),
            blobs=blobs,
            segments=[],
            table=None,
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
            node._value["segments"].append(
                _segment(node, window, offset, size, index=index, kind=kind, address=address)
            )
            offset += size
        node._value.update(table=table, end=end)
        ctx._next_state(Complete)
        return pparse.ASCEND


# ----- \x7fMEF -----
class BinaryHeader(CambriconState):
    """Magic, version, function count and name; the model level and build records; one ``(offset, size)`` per function."""

    def parse_data(self, node: pparse.Node) -> object:
        ctx = node.ctx()
        record = RecordReader(ctx, "Cambricon header")
        _magic, version, count, length = record.unpack("4s4sii")
        if not 1 <= count <= MAX_FUNCTIONS:
            raise _bad(f"Cambricon MEF: {count} functions")
        if not 0 <= length <= HEADER - 0x10:
            raise _bad(f"Cambricon MEF: name of {length} bytes")
        name = record.take(length).decode("utf-8", "replace")
        record.skip(HEADER - record.offset)
        level, builds = None, None
        if table_offset(version) > HEADER:
            level = record.number("i")
            builds = []
            for _ in range(2):
                number, commit, flags = record.unpack("I8sI")
                builds.append(
                    dict(number=number, commit=commit.split(b"\0")[0].decode("ascii", "replace"), flags=flags)
                )
        table = record.offset
        rows = [list(record.unpack("QQ")) for _ in range(count)]
        at = record.offset
        for offset, size in rows:
            if offset < at or size < 16:
                raise _bad(
                    f"Cambricon MEF: function at offset {offset} of {size} bytes overlaps the table or the function before"
                )
            at = offset + size
        if not record.window.read(record.window.start + at - 1, 1):
            raise ctx.not_enough(at, record.window.remaining(record.window.start) or 0, "Cambricon functions")
        record.commit()
        node._value.update(
            variant="binary", version="%d%02d-%02d-%02d" % tuple(version), version_known=tuple(version) in VERSIONS,
            version_field=int.from_bytes(version, "little"), function_count=count, name=name, level=level, builds=builds,
            table=table, rows=rows, end=at, functions=[],
        )  # fmt: skip
        ctx._next_state(Function)
        return pparse.AGAIN


def _tags(window: SourceWindow, offset: int, size: int) -> Tuple[bytes, bytes]:
    return window.read(window.start + offset, 4), window.read(window.start + offset + size - 4, 4)


def _small(record: RecordReader, limit: int, what: str) -> int:
    value = record.number("i")
    if not 0 <= value <= limit:
        raise _bad(f"Cambricon MEF: {what} {value} at offset {record.offset - 4}")
    return value


class Function(CambriconState):
    """One table row: a kernel graph (``wfcs`` .. ``CDHB``) or, below model level 12, a single kernel."""

    def parse_data(self, node: pparse.Node) -> object:
        ctx = node.ctx()
        root = node._value
        index = len(root["functions"])
        if index == root["function_count"]:
            ctx._next_state(Complete)
            return pparse.ASCEND
        offset, size = root["rows"][index]
        ctx.skip(offset - (ctx.tell() - SourceWindow(ctx.parser().source()).start))
        record = RecordReader(ctx, "Cambricon function")
        tag = _tags(record.window, offset, size)
        graph = tag == GRAPH_TAGS
        if not graph and tag != KERNEL_TAGS:
            raise _bad(f"Cambricon MEF: function at offset {offset} is marked {tag}")
        if root["level"] is not None and graph != (root["level"] > GRAPH_LEVEL):
            raise _bad(f"Cambricon MEF: model level {root['level']} and a function marked {tag}")
        item: Dict[str, Any] = dict(index=index, offset=offset, nbytes=size, kind="graph" if graph else "kernel")
        if graph:
            self._graph(node, record, item)
        else:
            item.update(name="", inputs=None, outputs=None, kernels=[self._kernel(node, record, size)], described=None)
        if record.offset != offset + size:
            raise _bad(f"Cambricon MEF: function at offset {offset} ends at {record.offset}, not {offset + size}")
        record.commit()
        root["functions"].append(item)
        return pparse.AGAIN

    def _graph(self, node: pparse.Node, record: RecordReader, item: Dict[str, Any]) -> None:
        """``wfcs``, u32, u64 size, the kernels each after its u64 size, inputs, outputs, name, cache mode, ``CDHB``."""
        _tag, field, size = record.unpack("4sIQ")
        if size != item["nbytes"]:
            raise _bad(f"Cambricon MEF: graph at offset {item['offset']} says {size} bytes, the table {item['nbytes']}")
        kernels = []
        for _ in range(_small(record, MAX_KERNELS, "kernel count")):
            kernels.append(self._kernel(node, record, record.number("Q")))
        described = record.offset
        inputs, outputs = self._tensors(record), self._tensors(record)
        name = record.take(_small(record, MAX_NAME, "name length")).decode("utf-8", "replace")
        cache_mode = record.number("B")
        record.skip(4)
        item.update(
            name=name,
            inputs=inputs,
            outputs=outputs,
            kernels=kernels,
            cache_mode=cache_mode,
            field_4=field,
            described=described,
        )

    def _kernel(self, node: pparse.Node, record: RecordReader, size: int) -> Dict[str, Any]:
        """``hdxf``, u32 last section id, u64 size, sections each ``u32 size, u32 id``, ..., ``ZLYF``. Only section 2 is read."""
        offset = record.offset
        if size < 24 or _tags(record.window, offset, size) != KERNEL_TAGS:
            raise _bad(f"Cambricon MEF: no kernel of {size} bytes at offset {offset}")
        _tag, sections, stored = record.unpack("4sIQ")
        if stored != size:
            raise _bad(f"Cambricon MEF: kernel at offset {offset} says {stored} bytes, not {size}")
        kernel: Dict[str, Any] = dict(sections=sections, name="")
        section, ident = struct.unpack("<Ii", record.window.read(record.window.start + record.offset, 8))
        if ident == KERNEL_HEADER:
            if not KERNEL_HEADER_SIZE <= section <= size - 28:
                raise _bad(f"Cambricon MEF: kernel header of {section} bytes at offset {record.offset}")
            _size, _ident, _a, _b, core, parallelism, length, _pad, _pointer, limit, split = record.unpack("Ii5iIQQQ")
            record.skip(section - KERNEL_HEADER_SIZE)
            if not 0 <= length <= MAX_NAME:
                raise _bad(f"Cambricon MEF: kernel name of {length} bytes at offset {record.offset}")
            kernel.update(name=record.take(length).decode("utf-8", "replace"), core_version=core, parallelism=parallelism,
                          core_limit=limit, inst_data_split=bool(split))  # fmt: skip
            record.skip((length + 4) // 4 * 4 - length)
        kernel["header_length"] = record.offset - offset
        if record.offset > offset + size - 4:
            raise _bad(f"Cambricon MEF: kernel header at offset {offset} runs past the kernel")
        record.skip(offset + size - record.offset)
        return _segment(node, record.window, offset, size, **kernel)

    @staticmethod
    def _tensors(record: RecordReader) -> List[Dict[str, Any]]:
        """``u64 bytes`` (its own eight included), mask, rank, dims, name, id, data type, dim order, quantize position and scale."""
        found = []
        for _ in range(_small(record, MAX_NAME, "tensor count")):
            at = record.offset
            size, mark, rank = record.unpack("QIi")
            if mark != TENSOR_MAGIC or not 0 <= rank <= MAX_RANK or size < 40 + 4 * rank:
                raise _bad(f"Cambricon MEF: no tensor description at offset {at}")
            dims = list(record.unpack(f"{rank}i"))
            name = record.take(_small(record, MAX_NAME, "tensor name length")).decode("utf-8", "replace")
            ident, kind, order, position, scale = record.unpack("4if")
            if record.offset != at + size:
                raise _bad(f"Cambricon MEF: tensor description at offset {at} of {size} bytes ends at {record.offset}")
            found.append(dict(
                dims=dims, name=name, id=ident, data_type=DATA_TYPES.get(kind, kind), dim_order=DIM_ORDERS.get(order, order),
                quantize_position=position, quantize_scale=scale if math.isfinite(scale) else None,
            ))  # fmt: skip
        return found
