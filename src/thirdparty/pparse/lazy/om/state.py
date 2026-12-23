#!/usr/bin/env python3
"""OM parser states. Layouts and evidence: docs/formats/FORMAT-om.md.

``IMOD``: header -> partition table -> one node per partition. ``MODEL_DEF`` is a nested protobuf parse
(``ge.proto.ModelDef``); ``TBE_KERNELS`` and ``DEVICE_CONFIG`` are record lists read one record a step; the
others stay unloaded byte ranges. ``PICO`` (SVP): the eight-word header and its three regions.
"""

from __future__ import annotations

import logging
import struct
from typing import Any, Dict, List, Optional, Tuple

log = logging.getLogger(__name__)

import thirdparty.pparse.lib as pparse
from thirdparty.pparse.lib.derive import SourceWindow, source_window
from thirdparty.pparse.lazy.om.meta import (
    HEADER_SIZE, HEADER_V1, HEADER_V2, IMOD, KERNEL_MAGIC, MAX_PARTITIONS, PARTITIONS, PICO, PICO_HEADER, VERSION_2, Partition,
)  # fmt: skip

GE_IR = dict(ext_list=[".pb"], pkg_namespace="thirdparty.pparse.data", relative_path="proto/ge_ir.pb")
GE_TASK = dict(ext_list=[".pb"], pkg_namespace="thirdparty.pparse.data", relative_path="proto/ge_task.pb")
# (partition, version >= 0x20000000) -> message. TASK_INFO is a domi.ModelTaskDef from version 0x20000000 on (E5 on 3 samples); in the
# one 1.0 HiAI sample that has it, it is the ge.proto.GraphDef of a GraphOp subgraph (E5, 1 sample).
MESSAGES = {
    (Partition.MODELDEF, True): ".ge.proto.ModelDef", (Partition.MODELDEF, False): ".ge.proto.ModelDef",
    (Partition.TASKDEF, True): ".domi.ModelTaskDef", (Partition.TASKDEF, False): ".ge.proto.GraphDef",
}  # fmt: skip


class OmParsingState(pparse.State):
    """Base class of OM parser states."""


class OmParsingComplete(OmParsingState, pparse.CompleteState):
    """Terminal state: the node is complete."""


def _text(raw: bytes) -> str:
    return raw.split(b"\0", 1)[0].decode("utf-8", "replace")


def decode_header(raw: bytes) -> Dict[str, Any]:
    """The fields of an ``IMOD`` header (``raw`` holds at least 256 bytes)."""
    version = struct.unpack_from("<I", raw, 8)[0]
    fields: Dict[str, Any] = {}
    for name, fmt, offset in HEADER_V2 if version >= VERSION_2 else HEADER_V1:
        value = struct.unpack_from("<" + fmt, raw, offset)[0]
        if name in ("name", "platform_version"):
            value = _text(value)
        elif name in ("checksum", "userdefineinfo"):
            value = value.hex() if value.strip(b"\0") else ""
        elif name == "magic":
            value = value.decode("ascii")
        fields[name] = value
    return fields


def choose_table(raw: bytes, count: int, room: Optional[int]) -> Tuple[Optional[int], List[Tuple[int, int, int]], str]:
    """``(word width, entries, evidence)``: the width whose entries tile the bytes after the table, else the first plausible one.

    ``room`` is the number of bytes after ``headsize`` (``None`` while unknown). Plausible: each type below 32 and seen once,
    each partition inside the file (Netron's test), and a MODEL_DEF that is not empty (Netron refuses a file without one).
    """
    found: List[Tuple[int, List[Tuple[int, int, int]], str]] = []
    for width in (8, 4):
        size = 4 + (width - 4) + count * 3 * width
        if len(raw) < size:
            continue
        fmt = "<QQQ" if width == 8 else "<III"
        entries = [struct.unpack_from(fmt, raw, 4 + (width - 4) + i * 3 * width) for i in range(count)]
        types = [entry[0] for entry in entries]
        data = None if room is None else room - size
        if any(t >= MAX_PARTITIONS for t in types) or len(set(types)) != len(types):
            continue
        if not any(kind == Partition.MODELDEF and length for kind, _, length in entries):
            continue
        if data is not None and any(offset + length > data for _, offset, length in entries):
            continue
        spans = sorted((offset, length) for _, offset, length in entries)
        tiles = all(a[0] + a[1] == b[0] for a, b in zip(spans, spans[1:])) and spans[0][0] == 0 and (data is None or spans[-1][0] + spans[-1][1] == data)
        found.append((width, entries, "E4: the partitions tile the file" if tiles else "E1: plausible entries"))
    if not found:
        return None, [], ""
    return max(found, key=lambda item: item[2].startswith("E4"))


class OmParsingStart(OmParsingState):
    """``IMOD`` or ``PICO``."""


    def parse_data(self, node: pparse.Node) -> int:
        ctx = node.ctx()
        magic = ctx.peek_exact(4, "om magic")
        if magic == IMOD:
            ctx._next_state(OmParsingHeader)
        elif magic == PICO:
            ctx._next_state(OmParsingSvpHeader)
        else:
            raise pparse.UnsupportedFormatException(f"not an OM model (magic {bytes(magic)!r})")
        return pparse.AGAIN


class OmParsingHeader(OmParsingState):
    """``ModelFileHeader``: 256 bytes; ``headsize`` says where the partition table starts."""


    def parse_data(self, node: pparse.Node) -> int:
        ctx = node.ctx()
        raw = bytes(ctx.peek_exact(HEADER_SIZE, "om header"))
        header = decode_header(raw)
        if header["headsize"] < HEADER_SIZE:
            raise pparse.UnsupportedFormatException(f"om header size {header['headsize']} is below {HEADER_SIZE}")
        node._value.update(kind="IMOD", header=header, problems=[], file_header=raw)
        if header["is_encrypt"]:
            node._value["problems"].append("the model is encrypted: its partitions are kept as opaque bytes")
        ctx.skip(header["headsize"])  # bytes past 256 up to headsize are unknown
        ctx._next_state(OmParsingPartitionTable)
        return pparse.AGAIN


class OmParsingPartitionTable(OmParsingState):
    """``ModelPartitionTable``: a u32 count, then ``(type, offset, size)`` in u32 or u64 words."""


    def parse_data(self, node: pparse.Node) -> int:
        ctx = node.ctx()
        parser = ctx.parser()
        root = node._value
        count = struct.unpack("<I", ctx.peek_exact(4, "om partition count"))[0]
        if count == 0 or count > MAX_PARTITIONS:
            raise pparse.UnsupportedFormatException(f"om partition count {count}")
        data, base, size = source_window(parser.source())
        start = ctx.tell() - base
        room = None if size is None else size - start
        need = 8 + count * 24
        raw = bytes(ctx.peek(need if room is None else min(need, room)))
        if len(raw) < (need if room is None else 4 + count * 12):
            # while the size is unknown both widths must be readable, or a cut u64 table could pass as a u32 one
            raise ctx.not_enough(need if room is None else 4 + count * 12, len(raw), "om partition table")
        width, entries, evidence = choose_table(raw, count, room)
        if width is None and room is not None:
            # a cut file: accept a width whose partitions are contiguous, and say the file ends early
            width, entries, evidence = choose_table(raw, count, None)
            if width is not None and evidence.startswith("E4"):
                root["problems"].append("the partitions run past the end of the file: it is cut short")
            else:
                width = None
        if width is None:
            if len(raw) < need:
                raise ctx.not_enough(need, len(raw), "om partition table")
            raise pparse.UnsupportedFormatException("the om partition table does not fit the file")
        table = 4 + (width - 4) + count * 3 * width
        root.update(table_offset=start, table_width=width, table_size=table, table_evidence=evidence, partitions=[])
        origin = start + table
        for kind, offset, length in entries:
            entry = dict(type=kind, name=PARTITIONS.get(kind, f"TYPE_{kind}"), offset=origin + offset, size=length)
            reader = pparse.Range(data.open(base + origin + offset), length)
            child = parser.new_node(node, value=entry, reader=reader)
            root["partitions"].append(child)
            if root["header"]["is_encrypt"]:
                child.ctx()._next_state(OmParsingComplete)
            elif (kind, root["header"]["version"] >= VERSION_2) in MESSAGES and length:
                entry["message"] = MESSAGES[kind, root["header"]["version"] >= VERSION_2]
                child.ctx()._next_state(OmParsingMessage)
                ctx.queue(child)  # the root stands without its partitions (partial_ok); views load them on access
            elif kind == Partition.TBE_KERNELS:
                entry.update(kernels=[], cursor=0)
                child.ctx()._next_state(OmParsingKernelStore)
                ctx.queue(child)
            elif kind == Partition.DEVICE_CONFIG:
                entry.update(devices=[], cursor=4)
                child.ctx()._next_state(OmParsingDeviceConfig)
                ctx.queue(child)
            else:
                child.ctx()._next_state(OmParsingComplete)
        ctx.skip(table)
        ctx._next_state(OmParsingComplete)
        return pparse.ASCEND


class OmParsingMessage(OmParsingState):
    """A partition that is one protobuf message: ``MODEL_DEF`` (``ge.proto.ModelDef``), ``TASK_INFO``."""


    def parse_data(self, node: pparse.Node) -> int:
        from thirdparty.pparse.lazy.protobuf import configure_pparser

        ctx = node.ctx()
        entry = node._value
        pb_data = pparse.Range(ctx.reader().dup(), entry["size"])
        options = GE_TASK if entry["message"].startswith(".domi.") else GE_IR
        name = PARTITIONS.get(entry["type"], "partition").lower() + ".pb"
        pb_parser = configure_pparser(init_msgtype=entry["message"], **options).from_reader(pb_data, parent=node, name=name)
        entry["protobuf"] = pb_parser.new_result_root(parent=node)
        ctx.queue(entry["protobuf"])
        ctx._next_state(OmParsingComplete)
        return pparse.AGAIN


class OmParsingKernelStore(OmParsingState):
    """One record of a kernel store: u32 magic, u32 name length, u32 binary length, name, binary. Binaries become child extractions."""


    def parse_data(self, node: pparse.Node) -> int:
        ctx = node.ctx()
        entry = node._value
        if entry["cursor"] >= entry["size"]:
            ctx._next_state(OmParsingComplete)
            return pparse.ASCEND
        window = SourceWindow(ctx.parser().source())
        at = window.start + entry["offset"] + entry["cursor"]
        head = window.read(at, 12)
        if len(head) < 12:
            raise ctx.not_enough(12, len(head), "om kernel record")
        magic, name_len, bin_len = struct.unpack("<III", head)
        left = entry["size"] - entry["cursor"] - 12
        if magic != KERNEL_MAGIC or name_len > min(left, 4096) or bin_len > left - name_len:
            entry["problems"] = [f"record at {entry['offset'] + entry['cursor']} is not a kernel record"]
            ctx._next_state(OmParsingComplete)
            return pparse.ASCEND
        name = window.read(at + 12, name_len)
        if len(name) < name_len or (bin_len and not window.read(at + 12 + name_len + bin_len - 1, 1)):
            raise ctx.not_enough(12 + name_len + bin_len, len(name), "om kernel record")
        text = name.decode("utf-8", "replace")
        offset = entry["offset"] + entry["cursor"] + 12 + name_len
        source = ctx.parser().source()
        child = len(source.children())
        pparse.BytesExtraction.child_of(
            source, text, pparse.Range(window.data.open(window.start + offset), bin_len), provenance=pparse.Slice(source, offset, bin_len)
        )
        entry["kernels"].append(dict(name=text, offset=offset, size=bin_len, child=child))
        entry["cursor"] += 12 + name_len + bin_len
        return pparse.AGAIN


class OmParsingDeviceConfig(OmParsingState):
    """``DEVICE_CONFIG``: a u32, then records of u32 length, name, u32 device (Netron om.js)."""


    def parse_data(self, node: pparse.Node) -> int:
        ctx = node.ctx()
        entry = node._value
        if entry["cursor"] >= entry["size"]:
            ctx._next_state(OmParsingComplete)
            return pparse.ASCEND
        window = SourceWindow(ctx.parser().source())
        at = window.start + entry["offset"] + entry["cursor"]
        head = window.read(at, 4)
        if len(head) < 4:
            raise ctx.not_enough(4, len(head), "om device record")
        length = struct.unpack("<I", head)[0]
        if entry["cursor"] + 8 + length > entry["size"]:
            entry["problems"] = [f"device record at {entry['offset'] + entry['cursor']} runs past the partition"]
            ctx._next_state(OmParsingComplete)
            return pparse.ASCEND
        body = window.read(at + 4, length + 4)
        if len(body) < length + 4:
            raise ctx.not_enough(length + 8, len(body) + 4, "om device record")
        entry["devices"].append(dict(name=body[:length].decode("ascii", "replace"), device=struct.unpack_from("<I", body, length)[0]))
        entry["cursor"] += 8 + length
        return pparse.AGAIN


class OmParsingSvpHeader(OmParsingState):
    """``PICO``: magic, reserved, size, param_size, param_offset, tmp_bufsize, tfm_offset, tfm_size (u32 each, Netron om.js)."""

    FIELDS = ("magic", "reserved", "size", "param_size", "param_offset", "tmp_bufsize", "tfm_offset", "tfm_size")


    def parse_data(self, node: pparse.Node) -> int:
        ctx = node.ctx()
        raw = bytes(ctx.peek_exact(PICO_HEADER, "om svp header"))
        header = dict(zip(self.FIELDS, struct.unpack("<4s7I", raw)))
        header["magic"] = header["magic"].decode("ascii")
        _, _, size = source_window(ctx.parser().source())
        param_end = header["param_offset"] + header["param_size"]
        if not (PICO_HEADER <= header["param_offset"] <= param_end <= header["tfm_offset"] and header["tfm_offset"] + header["tfm_size"] <= header["size"]):
            raise pparse.UnsupportedFormatException("the om svp header regions do not fit together")
        node._value.update(kind="PICO", header=header, problems=[])
        if size is not None and header["size"] != size:
            node._value["problems"].append(f"the header says {header['size']} bytes, the file has {size}")
        ctx.skip(PICO_HEADER)
        ctx._next_state(OmParsingComplete)
        return pparse.ASCEND
