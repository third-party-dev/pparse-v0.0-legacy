"""MLIR bytecode (``.mlirbc``) and identification of MLIR text (``.mlir``).

Layout and evidence: ``docs/formats/FORMAT-mlir.md``. Root value (bytecode)::

    form="bytecode", version, producer, header, sections=[{id, name, header_offset,
    offset, length, align, pad}], regions, diagnostics, pending,
    strings/dialects/attr_index/resources/properties/entries/ir -> nodes,
    tensors=[{name, source, type, mlir_type, shape, elem_count, nbytes, offset, data}],
    metadata={producer, bytecode_version, dialects, module_name, ...}, coverage

Text form: ``form="text"`` with one opaque region; nothing is extracted.
Offsets are relative to the extraction start. References between tables
are indices; ``thirdparty.pparse.view.mlir`` resolves them.
"""

from __future__ import annotations

import os
from typing import Any, Optional

import thirdparty.pparse.lib as pparse
from thirdparty.pparse.lazy.mlir import meta
from thirdparty.pparse.lazy.mlir.state import (
    MlirAttrTypeEntries,
    MlirContext,
    MlirHeader,
    MlirState,
    _section_header,
    looks_like_text,
)
from thirdparty.pparse.lib.identify import LoadPolicy, Match, ParserInfo, ProbeInput, Rank

MODULE = "thirdparty.pparse.lazy.mlir"
BYTECODE_EXTENSIONS = (".mlirbc",)


def _text_named(name: str) -> bool:
    return name.lower().endswith(meta.TEXT_EXTENSIONS)


def _text_signals(head: bytes) -> int:
    if not looks_like_text(head):
        return 0
    lines = head[:4096].decode("utf-8", "replace").splitlines()
    return sum(1 for line in lines if any(p.search(line) for p in meta.TEXT_SIGNALS))


def probe(sample: ProbeInput) -> Optional[Match]:
    head = sample.head
    name = os.path.basename(sample.name or "")
    if head[:4] == meta.MAGIC:
        return _probe_bytecode(head, sample.size)
    if _text_named(name):
        signals = _text_signals(head)
        if signals:
            return Match(Rank.EXTENSION, f"MLIR text extension and {signals} syntax lines", "MLIR text")
        if looks_like_text(head):
            return Match(Rank.EXTENSION, "MLIR text extension", "MLIR text")
        return None
    if name.lower().endswith(".txt") and _text_signals(head) >= 2:
        return Match(Rank.EXTENSION, "MLIR syntax in a .txt file", "MLIR text")
    if name.lower().endswith(BYTECODE_EXTENSIONS):
        return Match(Rank.EXTENSION, "MLIR bytecode extension", "MLIR bytecode")
    return None


def _probe_bytecode(head: bytes, size: Optional[int]) -> Match:
    weak = lambda why: Match(Rank.MAGIC, f"magic ML\\xefR; {why}", "MLIR bytecode")  # noqa: E731
    try:
        version, pos = meta.decode_varint(head, 4)
    except meta.Short:
        return weak("version cut")
    nul = head.find(b"\0", pos, pos + 256)
    if nul < 0:
        return weak("no producer string")
    producer = head[pos:nul].decode("utf-8", "replace")
    if version > meta.MAX_VERSION:
        return weak(f"unknown version {version}")
    try:
        sid, _, length, _, pad, hlen = _section_header(head, nul + 1, nul + 1)
    except (meta.Short, ValueError):
        return weak("first section header unreadable")
    if sid >= meta.NUM_SECTIONS or (size is not None and nul + 1 + hlen + pad + length > size):
        return weak("first section header out of range")
    return Match(Rank.STRUCTURE, f"MLIR bytecode v{version} ({producer})", "MLIR bytecode")


@pparse.parser_factory(MODULE)
def configure_pparser() -> type[pparse.Parser]:
    class Parser(pparse.Parser):
        CONTEXT_CLASS = MlirContext

        def __init__(self, source: pparse.Extraction, id: str = "mlir") -> None:
            super().__init__(source, id, MlirState)

        @staticmethod
        def match_extension(fname: str) -> bool:
            return fname.lower().endswith(BYTECODE_EXTENSIONS + meta.TEXT_EXTENSIONS)

        @staticmethod
        def match_magic(cursor: pparse.Cursor) -> bool:
            return bytes(cursor.peek(4)) == meta.MAGIC

        def make_root_node(
            self, parent: pparse.Node | None = None, init_state: type[MlirState] = MlirHeader,
        ) -> pparse.Node:
            reader = self.source().open()
            if not isinstance(reader, pparse.Range):
                reader = pparse.Range.open_ended(reader)
            return self.new_node(
                parent, reader=reader, state=init_state,
                value=dict(form=None, version=None, producer=None, sections=[], regions=[], diagnostics=[], pending=None),
            )

        @staticmethod
        def from_reader(reader: pparse.Reader, parent: Any = None, name: str = "module.mlirbc") -> pparse.Parser:
            return Parser(pparse.BytesExtraction.for_reader(name, reader, parent=parent))

    return Parser


INFO = ParserInfo(
    MODULE, probe=probe, label="MLIR", partial_ok=True,
    default_load=LoadPolicy("lazy", max_nodes=200_000),
)


def register(registry: pparse.TypeRegistry) -> None:
    registry.register_parser(MODULE, configure_pparser, INFO)
    registry.register_type(MlirState)
    registry.register_type(MlirContext)
