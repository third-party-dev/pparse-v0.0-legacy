#!/usr/bin/env python3

# gguf/state.py

"""
GGUF states, one structure per state (docs/formats/FORMAT-gguf.md, plan in Beads yannt-ygr).

    GgufParsingHeader       magic, version (+ endianness), counts; hostile count check
    GgufParsingKv           one metadata KV per step (AGAIN); arrays that are not small scalar arrays
                            become queued required GgufParsingArray children
    GgufParsingTensorInfo   one tensor info per step (AGAIN)
    GgufParsingLayout       alignment, data start, regions, tiling check, UNLOADED tensor data nodes
    GgufParsingArray        one array: header, then elements (strings batched, nested arrays queued)
    GgufParsingBlob         a data node (tensor data, big scalar array) read on demand

Offsets stored in values are relative to the GGUF start (the extraction start, ``source_window``);
data nodes use absolute reader offsets. Nothing here loads a node.
"""

from __future__ import annotations

import logging
import struct
from collections import Counter
from typing import Any, Dict, List, Optional

import thirdparty.pparse.lib as pparse
from thirdparty.pparse.lazy.gguf import meta
from thirdparty.pparse.lib.derive import source_window

log = logging.getLogger(__name__)

# Evidence strings of the interim region shape (``bd recall pparse-regions``).
TILING_EVIDENCE = "dense tiling, gguf.cpp:786-815"


class GgufParsingState(pparse.State):
    """Base class of GGUF parser states."""


class GgufParsingComplete(GgufParsingState, pparse.CompleteState):
    """Terminal state: the node is complete."""


# ----- helpers -----


def _base(ctx: pparse.NodeContext) -> int:
    """Absolute offset of the GGUF start (alignment and stored offsets are relative to it)."""
    return source_window(ctx.parser().source())[1]


def _remaining(ctx: pparse.NodeContext) -> Optional[int]:
    """Bytes between the read position and the end of the extraction; ``None`` while the size is unknown."""
    _data, start, size = source_window(ctx.parser().source())
    return None if size is None else max(0, size - (ctx.tell() - start))


def _bad(message: str) -> pparse.UnsupportedFormatException:
    return pparse.UnsupportedFormatException(message)


def _check_length(
    ctx: pparse.NodeContext, what: str, length: int, limit: int, remaining: Optional[int], used: int = 0
) -> None:
    """A length from the file: above ``limit`` it is not this format; past the end of the data it is a truncated file.

    Both are decided before anything is read or allocated. A length the data cannot hold raises
    ``EndOfDataException`` (like a cut file), never an attempt to read that many bytes.
    """
    if length > limit:
        raise _bad(f"GGUF {what} length {length} exceeds the limit {limit}")
    if remaining is not None and used + length > remaining:
        raise ctx.not_enough(used + length, remaining, f"GGUF {what}")


def _region(kind: str, name: str, offset: int, length: Optional[int], evidence: str, **extra: Any) -> Dict[str, Any]:
    region: Dict[str, Any] = dict(kind=kind, name=name, offset=offset, length=length, evidence=evidence)
    region.update(extra)
    return region


# ----- tensor data -----


class GgufParsingBlob(GgufParsingState):
    """A data node: reads its bytes when loaded."""

    def parse_data(self, node: pparse.Node) -> int:
        ctx = node.ctx()
        node._value = ctx.read(ctx.left())
        ctx._next_state(GgufParsingComplete)
        return pparse.ASCEND


# ----- arrays -----


class GgufParsingArray(GgufParsingState):
    """One array value; its start (the element type) is the node's read position."""

    def parse_data(self, node: pparse.Node) -> int:
        ctx = node.ctx()
        arr = node._value
        if arr["elem_type"] is None:
            return self._header(node, ctx, arr)
        if arr["elem_type"] == meta.VT_STRING:
            return self._strings(node, ctx, arr)
        return self._nested(node, ctx, arr)

    @staticmethod
    def _done(node: pparse.Node, ctx: pparse.NodeContext) -> int:
        ctx.finish(node)
        ctx._next_state(GgufParsingComplete)
        return pparse.ASCEND

    def _header(self, node: pparse.Node, ctx: pparse.NodeContext, arr: Dict[str, Any]) -> int:
        endian, version = arr["endian"], arr["version"]
        width = meta.VERSION_WIDTHS[version]
        head = ctx.peek_exact(4 + width, "GGUF array header")
        elem_type, count = struct.unpack(endian + "I" + ("I" if width == 4 else "Q"), head)
        if elem_type not in meta.VALUE_TYPE_NAMES:
            raise _bad(f"unknown GGUF array element type {elem_type}")
        if count > meta.MAX_ARRAY:
            raise _bad(f"GGUF array count {count} exceeds the limit {meta.MAX_ARRAY}")
        remaining = _remaining(ctx)
        after = None if remaining is None else remaining - (4 + width)
        scalar = meta.SCALAR_CODES.get(elem_type)
        minimum = scalar[1] if scalar else (width if elem_type == meta.VT_STRING else 4 + width)
        if after is not None and count * minimum > after:
            raise ctx.not_enough(4 + width + count * minimum, remaining, "GGUF array elements")
        base = _base(ctx)
        start = ctx.tell() + 4 + width
        fields = dict(
            elem_type=elem_type, elem_name=meta.VALUE_TYPE_NAMES[elem_type], count=count, items=[],
            offset=start - base, nbytes=None, data=None,
        )  # fmt: skip
        if scalar is None:
            ctx.skip(4 + width)
            arr.update(fields)
            if count == 0:
                return self._done(node, ctx)
            return pparse.AGAIN
        code, size = scalar
        nbytes = count * size
        if nbytes <= meta.INLINE_ARRAY_BYTES:
            raw = ctx.peek_exact(4 + width + nbytes, "GGUF array elements")
            ctx.skip(4 + width + nbytes)
            fields["items"] = list(struct.unpack_from(f"{endian}{count}{code}", raw, 4 + width)) if count else []
            fields["nbytes"] = nbytes
            arr.update(fields)
            return self._done(node, ctx)
        # Big scalar array: stays on disk. The last byte must exist before anything is consumed.
        last = ctx.dup()
        last.seek(start + nbytes - 1)
        if len(last.peek(1)) < 1:
            raise ctx.not_enough(4 + width + nbytes, max(0, last.tell() - ctx.tell()), "GGUF array elements")
        reader = ctx.parser().source().data().open(start)  # not ctx.dup().seek(): a Range clamps to its end
        fields["items"] = None
        fields["nbytes"] = nbytes
        fields["data"] = ctx.parser().new_node(node, reader=reader, length=nbytes, state=GgufParsingBlob)
        ctx.skip(4 + width + nbytes)
        arr.update(fields)
        return self._done(node, ctx)

    def _strings(self, node: pparse.Node, ctx: pparse.NodeContext, arr: Dict[str, Any]) -> int:
        endian, width = arr["endian"], meta.VERSION_WIDTHS[arr["version"]]
        items: List[str] = arr["items"]
        fmt = endian + ("I" if width == 4 else "Q")
        start = len(items)
        while len(items) < arr["count"] and len(items) - start < meta.STRING_BATCH:
            try:
                (length,) = struct.unpack(fmt, ctx.peek_exact(width, "GGUF string length"))
                _check_length(ctx, "string", length, meta.MAX_STRING, _remaining(ctx), width)
                raw = ctx.read_exact(width + length, "GGUF string")
            except pparse.EndOfDataException:
                if len(items) > start:
                    return pparse.AGAIN  # whole strings are kept; the next step raises before consuming
                raise
            items.append(raw[width:].decode("utf-8", errors="replace"))
        if len(items) >= arr["count"]:
            return self._done(node, ctx)
        return pparse.AGAIN

    def _nested(self, node: pparse.Node, ctx: pparse.NodeContext, arr: Dict[str, Any]) -> int:
        if len(arr["items"]) >= arr["count"]:
            return self._done(node, ctx)
        child = ctx.parser().new_node(
            node, value=_array_value(arr["version"], arr["endian"]), state=GgufParsingArray, queue=True, required=True
        )
        arr["items"].append(child)
        return pparse.AGAIN


def _array_value(version: int, endian: str) -> Dict[str, Any]:
    return dict(elem_type=None, version=version, endian=endian)


# ----- header, KVs, tensor infos -----


class GgufParsingHeader(GgufParsingState):
    def parse_data(self, node: pparse.Node) -> int:
        ctx = node.ctx()
        head = ctx.peek_exact(8, "GGUF magic and version")
        if head[:4] != meta.MAGIC:
            raise _bad(f"Bad GGUF magic: {bytes(head[:4])!r}")
        decoded = meta.decode_version(head[4:8])
        if decoded is None:
            raise _bad(f"unsupported GGUF version bytes {bytes(head[4:8]).hex()}")
        version, endian = decoded
        width = meta.VERSION_WIDTHS[version]
        size = 8 + 2 * width
        body = ctx.peek_exact(size, "GGUF header")
        code = "I" if width == 4 else "Q"
        tensor_count, kv_count = struct.unpack_from(endian + code + code, body, 8)
        if tensor_count > meta.MAX_COUNT or kv_count > meta.MAX_COUNT:
            raise _bad(f"GGUF counts ({kv_count} KVs, {tensor_count} tensors) exceed the limit {meta.MAX_COUNT}")
        # No node or list is sized from a count: every record is read one step at a time, so a count the file cannot
        # hold just ends in EndOfDataException at the first missing record (a truncated file looks the same).
        ctx.skip(size)
        root = node._value
        root.update(
            magic=bytes(head[:4]), version=version, endian=endian,
            version_evidence="source-only" if version == 1 else "samples",
            tensor_count=tensor_count, metadata_count=kv_count, header_length=size,
            metadata={}, metadata_types={}, duplicate_keys=[], metadata_read=0, tensors=[],
        )  # fmt: skip
        ctx._next_state(GgufParsingKv)
        return pparse.AGAIN


class GgufParsingKv(GgufParsingState):
    def parse_data(self, node: pparse.Node) -> int:
        ctx = node.ctx()
        root = node._value
        if root["metadata_read"] >= root["metadata_count"]:
            root["kv_end"] = ctx.tell() - _base(ctx)
            ctx._next_state(GgufParsingTensorInfo)
            return pparse.AGAIN
        endian, version = root["endian"], root["version"]
        width = meta.VERSION_WIDTHS[version]
        icode = endian + ("I" if width == 4 else "Q")
        remaining = _remaining(ctx)

        (klen,) = struct.unpack(icode, ctx.peek_exact(width, "GGUF key length"))
        _check_length(ctx, "key", klen, meta.MAX_KEY, remaining, width + 4)
        head = ctx.peek_exact(width + klen + 4, "GGUF key and value type")
        key = head[width : width + klen].decode("utf-8", errors="replace")
        (vtype,) = struct.unpack_from(endian + "I", head, width + klen)
        pos = width + klen + 4  # value start, relative to the record start
        offset = ctx.tell() - _base(ctx)
        value: Any
        queue = False
        consumed = pos

        scalar = meta.SCALAR_CODES.get(vtype)
        if scalar is not None:
            raw = ctx.peek_exact(pos + scalar[1], "GGUF scalar value")
            (value,) = struct.unpack_from(endian + scalar[0], raw, pos)
            consumed = pos + scalar[1]
        elif vtype == meta.VT_STRING:
            raw = ctx.peek_exact(pos + width, "GGUF string length")
            (slen,) = struct.unpack_from(icode, raw, pos)
            _check_length(ctx, "string value", slen, meta.MAX_STRING, remaining, pos + width)
            raw = ctx.peek_exact(pos + width + slen, "GGUF string value")
            value = raw[pos + width :].decode("utf-8", errors="replace")
            consumed = pos + width + slen
        elif vtype == meta.VT_ARRAY:
            raw = ctx.peek_exact(pos + 4 + width, "GGUF array header")
            elem_type, count = struct.unpack_from(endian + "I" + icode[1], raw, pos)
            elem = meta.SCALAR_CODES.get(elem_type)
            if elem is not None and 0 < count <= meta.MAX_ARRAY and count * elem[1] <= meta.INLINE_ARRAY_BYTES:
                raw = ctx.peek_exact(pos + 4 + width + count * elem[1], "GGUF array elements")
                value = list(struct.unpack_from(f"{endian}{count}{elem[0]}", raw, pos + 4 + width))
                consumed = len(raw)
            else:
                queue = True
                value = None  # replaced by the child node below
        else:
            raise _bad(f"Unknown GGUF metadata value type {vtype} at offset {offset}")

        ctx.skip(consumed)
        root["metadata_read"] += 1
        if queue:
            value = ctx.parser().new_node(
                node, value=_array_value(version, endian), state=GgufParsingArray, queue=True, required=True
            )
        if key in root["metadata_types"]:
            root["duplicate_keys"].append(dict(key=key, offset=offset))
        else:
            root["metadata"][key] = value
            root["metadata_types"][key] = vtype
        return pparse.AGAIN


class GgufParsingTensorInfo(GgufParsingState):
    def parse_data(self, node: pparse.Node) -> int:
        ctx = node.ctx()
        root = node._value
        tensors: List[Dict[str, Any]] = root["tensors"]
        if len(tensors) >= root["tensor_count"]:
            root["infos_end"] = ctx.tell() - _base(ctx)
            ctx._next_state(GgufParsingLayout)
            return pparse.AGAIN
        endian = root["endian"]
        width = meta.VERSION_WIDTHS[root["version"]]
        code = "I" if width == 4 else "Q"
        remaining = _remaining(ctx)

        (nlen,) = struct.unpack(endian + code, ctx.peek_exact(width, "GGUF tensor name length"))
        _check_length(ctx, "tensor name", nlen, meta.MAX_KEY, remaining, width + 4)
        head = ctx.peek_exact(width + nlen + 4, "GGUF tensor name and n_dims")
        (n_dims,) = struct.unpack_from(endian + "I", head, width + nlen)
        if n_dims > meta.MAX_DIMS:
            raise _bad(f"GGUF tensor {len(tensors)} has {n_dims} dims (limit {meta.MAX_DIMS})")
        total = width + nlen + 4 + n_dims * width + 4 + 8
        if remaining is not None and total > remaining:
            raise ctx.not_enough(total, remaining, "GGUF tensor info")
        raw = ctx.peek_exact(total, "GGUF tensor info")
        pos = width + nlen + 4
        dims = list(struct.unpack_from(endian + code * n_dims, raw, pos)) if n_dims else []
        pos += n_dims * width
        ggml_type, tensor_offset = struct.unpack_from(endian + "IQ", raw, pos)
        name = raw[width : width + nlen].decode("utf-8", errors="replace")
        n_elements, block, nbytes, error = meta.tensor_nbytes(ggml_type, tuple(dims))
        errors: List[str] = []
        if error:
            errors.append(error)
        if nlen >= meta.MAX_NAME:
            errors.append(f"name is {nlen} bytes (ggml limit {meta.MAX_NAME - 1})")
        ctx.skip(total)
        tensors.append(
            dict(
                index=len(tensors), name=name, n_dims=n_dims, dims=dims, shape=list(reversed(dims)),
                ggml_type=ggml_type, type=meta.GgmlType.name(ggml_type), offset=tensor_offset,
                n_elements=n_elements, block=list(block) if block else None, nbytes=nbytes,
                abs_offset=None, data=None, errors=errors,
            )  # fmt: skip
        )
        return pparse.AGAIN


# ----- layout -----


def _pad(value: int, alignment: int) -> int:
    return (value + alignment - 1) // alignment * alignment


class GgufParsingLayout(GgufParsingState):
    """Alignment, data start, regions, tiling and data nodes. Reads nothing; every output is size independent."""

    def parse_data(self, node: pparse.Node) -> int:
        ctx = node.ctx()
        root = node._value
        parser = ctx.parser()
        metadata, types = root["metadata"], root["metadata_types"]

        alignment, alignment_error = meta.DEFAULT_ALIGNMENT, None
        if "general.alignment" in metadata:
            declared = metadata["general.alignment"]
            if types["general.alignment"] != meta.VT_UINT32:
                alignment_error = f"general.alignment has type {meta.VALUE_TYPE_NAMES.get(types['general.alignment'])}, not u32"
            elif declared == 0 or declared & (declared - 1):
                alignment_error = f"general.alignment {declared} is not a power of two"
            else:
                alignment = declared
        root["alignment"] = alignment
        root["alignment_error"] = alignment_error

        infos_end = root["infos_end"]
        tensors = root["tensors"]
        has_tensors = bool(tensors)
        data_start = _pad(infos_end, alignment) if has_tensors else infos_end
        data, base, _size = source_window(parser.source())
        regions: List[Dict[str, Any]] = [
            _region("header", "header", 0, root["header_length"], "magic, version, counts"),
            _region("metadata", "metadata KVs", root["header_length"], root["kv_end"] - root["header_length"],
                    f"{root['metadata_count']} KV records"),
        ]  # fmt: skip
        if infos_end > root["kv_end"]:
            regions.append(_region("tensor_infos", "tensor infos", root["kv_end"], infos_end - root["kv_end"],
                                   f"{root['tensor_count']} tensor info records"))  # fmt: skip
        if data_start > infos_end:
            regions.append(_region("padding", "alignment padding", infos_end, data_start - infos_end,
                                   "zero fill to the alignment, measured from the GGUF start",
                                   fill=0, alignment=alignment, verified=False))  # fmt: skip

        names = Counter(t["name"] for t in tensors)
        running = 0
        tiled = True
        for tensor in tensors:
            if names[tensor["name"]] > 1:
                tensor["errors"].append("duplicate tensor name")
            nbytes = tensor["nbytes"]
            tensor["abs_offset"] = data_start + tensor["offset"]
            if tensor["offset"] % alignment:
                tensor["errors"].append(f"offset {tensor['offset']} is not a multiple of the alignment {alignment}")
            if nbytes is not None:
                # Positioned on the Data, not by seeking a Range: that clamps to the end of a truncated file.
                reader = data.open(base + tensor["abs_offset"])
                tensor["data"] = parser.new_node(node, reader=reader, length=nbytes, state=GgufParsingBlob)
            if not tiled:
                continue
            if nbytes is None or tensor["offset"] != running:
                tiled = False
                if nbytes is not None:
                    tensor["errors"].append(f"offset {tensor['offset']} is not the running offset {running}")
                regions.append(_region("opaque", "tensor data (not tiled)", data_start + running, None,
                                       f"tensor {tensor['index']} does not continue the dense tiling"))  # fmt: skip
                continue
            regions.append(_region("tensor", tensor["name"], data_start + running, nbytes,
                                   f"tensor info {tensor['index']}, {TILING_EVIDENCE}", index=tensor["index"]))  # fmt: skip
            running += nbytes
            gap = _pad(running, alignment) - running
            if gap:
                regions.append(_region("padding", "tensor padding", data_start + running, gap, TILING_EVIDENCE,
                                       fill=0, alignment=alignment, verified=False))  # fmt: skip
                running += gap
        root.update(
            data_start=data_start, tiled=tiled, regions=regions,
            data_size=running if tiled else None, data_end=data_start + running if tiled else None,
        )  # fmt: skip
        root["metadata_summary"] = {
            k: v for k, v in metadata.items() if k.startswith("general.") and not isinstance(v, (list, pparse.Node))
        }
        root["split"] = self._split(metadata, types)
        # A scanner group of shards: every other shard is a whole GGUF of its own and is parsed under this root.
        shards = {int(role[5:]): member for role, member in parser.members().items() if role.startswith("shard")}
        if shards:
            root["shards"] = {no: type(parser)(shards[no], parser.id()).new_result_root(parent=node) for no in sorted(shards)}
            for child in root["shards"].values():
                ctx.queue(child)
        ctx._next_state(GgufParsingComplete)
        return pparse.ASCEND

    @staticmethod
    def _split(metadata: Dict[str, Any], types: Dict[str, int]) -> Optional[Dict[str, Any]]:
        keys = {"no": "split.no", "count": "split.count", "tensors_count": "split.tensors.count"}
        if not any(k in metadata for k in keys.values()):
            return None
        out: Dict[str, Any] = {}
        for field, key in keys.items():
            value = metadata.get(key)
            integer = types.get(key) in meta.INTEGER_TYPES
            out[field] = value if integer else None
            out[field + "_type"] = meta.VALUE_TYPE_NAMES.get(types.get(key, -1))
        return out
