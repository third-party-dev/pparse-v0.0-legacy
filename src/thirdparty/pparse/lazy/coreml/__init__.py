"""Core ML: ``.mlmodel`` specs, MIL ``weight.bin`` blob files and ``.mlpackage`` manifests.

See docs/formats/FORMAT-coreml.md. Value layout of the root (result key ``coreml``), by ``kind``::

    model:    {kind, model: Node (protobuf CoreML.Specification.Model), regions}
    weights:  {kind, count, version, blobs: [{metadata_offset, dtype, size, offset, padding_bits,
               data: Node (UNLOADED)}], regions}
    manifest: {kind, json: Node, regions}
    mil:      {kind, regions}          # compiled MIL text, one opaque region

Espresso files inside a compiled ``.mlmodelc`` belong to ``lazy/espresso``.
"""

from __future__ import annotations

import struct
from typing import Any, Iterator, Optional, Type

import thirdparty.pparse.lib as pparse
from thirdparty.pparse.lib.identify import Claim, LoadPolicy, Match, ParserInfo, ProbeInput, Rank

from .state import SENTINEL, CoreMlState, Start

MODULE = "thirdparty.pparse.lazy.coreml"
# First tag of a ModelDescription: input, output and the other top-level fields.
_DESCRIPTION_TAGS = (0x0A, 0x52)


def _varint(data: bytes, at: int) -> tuple:
    value = 0
    for index in range(at, min(at + 10, len(data))):
        value |= (data[index] & 0x7F) << (7 * (index - at))
        if data[index] < 0x80:
            return value, index + 1
    return None, at


def _is_model(head: bytes) -> bool:
    """``specificationVersion``, then a description that opens with a named feature."""
    if len(head) < 8 or head[0] != 0x08 or not 1 <= head[1] <= 20 or head[2] != 0x12:
        return False
    length, at = _varint(head, 3)
    if not length or at >= len(head) or head[at] not in _DESCRIPTION_TAGS:
        return False
    feature, at = _varint(head, at + 1)
    if not feature or feature >= length or at >= len(head) or head[at] != 0x0A:
        return False
    size, at = _varint(head, at + 1)
    name = head[at : at + size] if size and size < feature else b""
    return len(name) == size and bool(name) and all(32 <= byte < 127 for byte in name)


def probe(sample: ProbeInput) -> Optional[Match]:
    head = bytes(sample.head)
    name = sample.name.lower()
    if _is_model(head[:4096]):
        rank = Rank.STRUCTURE if name.endswith(".mlmodel") else Rank.MAGIC
        return Match(rank, f"Core ML specification version {head[1]}", "Core ML model", {"kind": "model"})
    if len(head) >= 68 and head[4:8] == struct.pack("<I", 2) and head[8:64] == bytes(56) and head[64:68] == SENTINEL:
        return Match(Rank.STRUCTURE, "MIL blob storage v2", "Core ML weights", {"kind": "weights"})
    if head.lstrip()[:1] == b"{" and b'"rootModelIdentifier"' in head and b'"itemInfoEntries"' in head:
        return Match(Rank.STRUCTURE, "mlpackage manifest keys", "Core ML package manifest", {"kind": "manifest"})
    if head.startswith(b"program(") and name.endswith(".mil"):
        return Match(Rank.MAGIC, "MIL program text", "Core ML MIL text", {"kind": "mil"})
    if name.endswith(".mlmodel"):
        return Match(Rank.EXTENSION, "extension .mlmodel", "Core ML model", {"kind": "model"})
    return None


@pparse.parser_factory(MODULE)
def configure_pparser(kind: Optional[str] = None, **kwargs: Any) -> Type[pparse.Parser]:
    """``kind``: ``model``, ``weights``, ``manifest`` or ``mil``; default from the first bytes."""

    class Parser(pparse.Parser):
        forced_kind = kind

        def __init__(self, source: pparse.Extraction, id: str = "coreml") -> None:
            super().__init__(source, id, CoreMlState)

        @staticmethod
        def match_magic(cursor: pparse.Cursor) -> bool:
            return _is_model(bytes(cursor.peek(256)))

        @staticmethod
        def match_extension(fname: str) -> bool:
            return bool(fname) and fname.lower().endswith(".mlmodel")

        def make_root_node(self, parent: Optional[pparse.Node] = None) -> pparse.Node:
            return self.new_node(parent, reader=self.source().open(), value={}, state=Start)

    return Parser


def claim(listing: Any) -> Iterator[Claim]:
    """``Manifest.json`` with the files under its ``Data`` directory."""
    by_path = {entry.path: entry for entry in listing.entries if not entry.is_group}
    for path, anchor in by_path.items():
        if path.rsplit("/", 1)[-1] != "Manifest.json" or anchor.matches.get(MODULE) is None:
            continue
        prefix = path[: -len("Manifest.json")] + "Data/"
        members = {other[len(prefix) :]: other for other in by_path if other.startswith(prefix)}
        if members:
            yield Claim(MODULE, path, members, rank=Rank.STRUCTURE)


def register(registry: pparse.TypeRegistry) -> None:
    registry.register_parser(
        MODULE,
        configure_pparser,
        ParserInfo(
            MODULE,
            probe=probe,
            label="Core ML",
            supersedes=("thirdparty.pparse.lazy.json",),
            default_load=LoadPolicy("depth", max_depth=128),
            claim=claim,
        ),
    )
    registry.register_type(CoreMlState)
