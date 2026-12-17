"""Root layout checks for the identifier-less Exported table."""

from __future__ import annotations

import struct
from typing import Callable

import thirdparty.pparse.lib as pparse
from thirdparty.pparse.lazy.flatbuffers import configure_pparser as flatbuffers
from thirdparty.pparse.lazy.mlir.meta import MAGIC
from thirdparty.pparse.lib.derive import SourceWindow

SCHEMA_OPTIONS = {
    "pkg_namespace": "thirdparty.pparse.data",
    "relative_path": "fbs/jax_export/schema.json",
    "defer_bytes": 0,
}


def module_location(read: Callable[[int, int], bytes]) -> tuple[int, int, int]:
    """Read the version and the MLIR vector's extraction-relative extent."""

    def unpack(fmt: str, offset: int) -> tuple:
        size = struct.calcsize(fmt)
        data = read(offset, size)
        if len(data) != size:
            raise pparse.EndOfDataException(f"JAX Export field at {offset} needs {size} bytes")
        return struct.unpack(fmt, data)

    (root,) = unpack("<I", 0)
    if root < 4 or root % 4:
        raise pparse.UnsupportedFormatException("Invalid JAX Export root offset")
    (displacement,) = unpack("<i", root)
    vtable = root - displacement
    if not displacement or vtable < 4:
        raise pparse.UnsupportedFormatException("Invalid JAX Export vtable offset")
    vsize, table_size = unpack("<HH", vtable)
    if vsize < 32 or vsize % 2 or table_size < 4:
        raise pparse.UnsupportedFormatException("Invalid JAX Export vtable")

    def field(index: int, width: int) -> int:
        (offset,) = unpack("<H", vtable + 4 + index * 2)
        if offset < 4 or offset + width > table_size:
            raise pparse.UnsupportedFormatException(f"Invalid JAX Export slot {index}")
        return root + offset

    (version,) = unpack("<H", field(0, 2))
    name_slot = field(1, 4)
    module_slot = field(13, 4)
    (name_rel,) = unpack("<I", name_slot)
    (module_rel,) = unpack("<I", module_slot)
    if not version or name_rel < 4 or module_rel < 4:
        raise pparse.UnsupportedFormatException("Invalid JAX Export version or vector offset")
    name = name_slot + name_rel
    (name_length,) = unpack("<I", name)
    if not name_length or unpack("<B", name + 4 + name_length)[0] != 0:
        raise pparse.UnsupportedFormatException("Invalid JAX Export function name")
    vector = module_slot + module_rel
    length, signature = unpack("<I4s", vector)
    if length < 4 or signature != MAGIC:
        raise pparse.UnsupportedFormatException("Invalid JAX Export MLIR vector")
    return version, vector + 4, length


class JaxExportState(pparse.State):
    """Base state for JAX Export."""


class JaxExportComplete(JaxExportState, pparse.CompleteState):
    """Terminal state."""


class JaxExportHeader(JaxExportState):
    def parse_data(self, node: pparse.Node) -> int:
        ctx = node.ctx()
        source = ctx.parser().source()
        window = SourceWindow(source)
        version, offset, length = module_location(lambda off, size: window.read(window.start + off, size))
        start = window.start + offset
        if not window.read(start + length - 1, 1):
            raise ctx.not_enough(length, 0, "JAX Export MLIR vector")
        child_index = len(source.children())
        pparse.BytesExtraction.child_of(
            source,
            f"{source.name()}/module.mlirbc",
            pparse.Range(window.data.open(start), length),
            provenance=pparse.Slice(source, start, length),
        )
        schema_root = flatbuffers(**SCHEMA_OPTIONS)(source, "jax_flatbuffers").new_result_root(parent=node)
        node._value.update(
            serialization_version=version,
            flatbuffers=schema_root,
            module={
                "kind": "embedded",
                "name": "module.mlirbc",
                "offset": offset,
                "length": length,
                "evidence": "Exported.mlir_module_serialized",
                "child": child_index,
            },
        )
        ctx.queue(schema_root)
        ctx._next_state(JaxExportComplete)
        return pparse.ASCEND
