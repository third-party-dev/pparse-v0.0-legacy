"""JAX's FlatBuffers export wrapper and its embedded StableHLO module."""

from __future__ import annotations

import thirdparty.pparse.lib as pparse
from thirdparty.pparse.lib.container import Container, EntryDesc, sample_reader
from thirdparty.pparse.lib.identify import LoadPolicy, Match, ParserInfo, ProbeInput, Rank

from .state import JaxExportHeader, JaxExportState, module_location

MODULE = "thirdparty.pparse.lazy.jax_export"
EXTENSIONS = (".jax", ".jax_export", ".jax_exported")


def probe(sample: ProbeInput) -> Match | None:
    if sample.suffix not in EXTENSIONS:
        return None

    def read(offset: int, length: int) -> bytes:
        if offset + length <= min(4096, len(sample.head)):
            return sample.head[offset : offset + length]
        if sample.read_at is not None and (sample.size is None or offset + length <= sample.size):
            return sample.read_at(offset, length)
        return b""

    try:
        version, offset, length = module_location(read)
    except pparse.EndOfDataException:
        return Match(Rank.EXTENSION, f"extension {sample.suffix}", "JAX Export")
    except pparse.UnsupportedFormatException:
        return None
    if sample.size is None or offset + length <= sample.size:
        return Match(Rank.MAGIC, f"Exported v{version} table with MLIR bytecode", "JAX Export")
    return None


@pparse.parser_factory(MODULE)
def configure_pparser() -> type[pparse.Parser]:
    class Parser(pparse.Parser):
        def __init__(self, source: pparse.Extraction, id: str = "jax_export") -> None:
            super().__init__(source, id, JaxExportState)

        @staticmethod
        def match_extension(fname: str) -> bool:
            return fname.lower().endswith(EXTENSIONS)

        @staticmethod
        def match_magic(cursor: pparse.Cursor) -> bool:
            start = cursor.tell()
            try:

                def read(offset: int, length: int) -> bytes:
                    if offset + length > 4096:
                        return b""
                    cursor.seek(start + offset)
                    return bytes(cursor.peek(length))

                module_location(read)
                return True
            except (pparse.EndOfDataException, pparse.UnsupportedFormatException):
                return False
            finally:
                cursor.seek(start)

        def make_root_node(self, parent: pparse.Node | None = None) -> pparse.Node:
            return self.new_node(parent, reader=self.source().open(), state=JaxExportHeader, value={})

    return Parser


class JaxExportChildren(Container):
    """Expose the payload extractions discovered by the parser to the scanner."""

    def entries(self, extraction):
        for child in extraction.children():
            if child.name().endswith("/module.mlirbc"):
                yield EntryDesc("module.mlirbc", child.name(), child.open().final_length(), key=child)

    def sample(self, extraction, entry, head, tail):
        return sample_reader(entry.name, entry.path, entry.key.open(), entry.size, head, tail, MODULE)

    def read(self, extraction, entry, max_bytes):
        if entry.size > max_bytes:
            raise ValueError(f"{entry.name} exceeds {max_bytes} bytes")
        return bytes(entry.key.open().peek(entry.size))

    def open_entry(self, extraction, entry):
        return entry.key


INFO = ParserInfo(
    MODULE,
    probe=probe,
    label="JAX Export",
    partial_ok=True,
    container=JaxExportChildren(),
    default_load=LoadPolicy("depth", max_depth=64, max_nodes=200_000),
)


def register(registry: pparse.TypeRegistry) -> None:
    registry.register_parser(MODULE, configure_pparser, INFO)
    registry.register_type(JaxExportState)
