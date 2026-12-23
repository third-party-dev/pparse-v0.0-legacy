"""Portable Executable image headers, sections and file-backed exports."""

import struct

import thirdparty.pparse.lib as pparse
from thirdparty.pparse.lib.derive import SourceWindow
from thirdparty.pparse.lib.identify import LoadPolicy, Match, ParserInfo, ProbeInput, Rank
from thirdparty.pparse.lib.provenance import Slice

from . import meta
from .state import PeContext, PeDos, PeState

MODULE = "thirdparty.pparse.lazy.pe"


@pparse.parser_factory(MODULE)
def configure_pparser(**kwargs):
    class Parser(pparse.Parser):
        CONTEXT_CLASS = PeContext

        def __init__(self, source, id="pe"):
            super().__init__(source, id, PeState)
            self._window = SourceWindow(source)

        def window(self):
            return self._window

        def bounded(self):
            end = self._window.end()
            underlying_end = self._window.data.length
            return isinstance(self.source().provenance(), Slice) or (
                end is not None and underlying_end is not None and end < underlying_end
            )

        @staticmethod
        def match_extension(fname):
            return bool(fname and fname.lower().endswith(meta.EXTENSIONS))

        @staticmethod
        def match_magic(cursor):
            offset = _dos_pointer(cursor.peek(meta.DOS_SIZE))
            if offset is None:
                return False
            target = cursor.dup()
            target.seek(cursor.tell() + offset)
            return target.peek(len(meta.PE_MAGIC)) == meta.PE_MAGIC

        def make_root_node(self, parent=None):
            return self.new_node(parent, reader=self.source().open(), value={}, state=PeDos)

    return Parser


def _dos_pointer(head):
    if len(head) < meta.DOS_SIZE or head[:2] != meta.DOS_MAGIC:
        return None
    (offset,) = struct.unpack_from("<I", head, 60)
    return offset if offset >= meta.DOS_SIZE else None


def probe(sample: ProbeInput):
    head = sample.head[:4096]
    offset = _dos_pointer(head)
    if offset is None:
        if len(head) < meta.DOS_SIZE and head[:2] == meta.DOS_MAGIC and sample.suffix in meta.EXTENSIONS:
            return Match(Rank.EXTENSION, f"extension {sample.suffix} and partial DOS header", "PE")
        return None
    size = sample.size
    if size is not None and offset + 4 > size:
        return None

    header_length = meta.COFF.size + 2
    raw = head[offset : offset + header_length]
    if len(raw) < header_length and sample.read_at is not None and size is not None:
        raw = sample.read_at(offset, min(header_length, size - offset))
    if raw[:4] != meta.PE_MAGIC:
        if len(raw) < 4 and sample.suffix in meta.EXTENSIONS:
            return Match(Rank.EXTENSION, f"extension {sample.suffix} and unverified PE pointer", "PE")
        return None
    if len(raw) < header_length:
        return Match(Rank.MAGIC, "PE image signature", "PE")

    _, machine, count, _, _, _, optional, _ = meta.COFF.unpack_from(raw)
    (version,) = struct.unpack_from("<H", raw, meta.COFF.size)
    variant = meta.VARIANTS.get(version)
    if variant is None:
        return Match(Rank.MAGIC, f"PE image signature, optional header magic {version:#x}", "PE")
    table_end = offset + meta.COFF.size + optional + count * meta.SECTION.size
    structural = count <= meta.MAX_SECTIONS and optional >= meta.optional_size(version)
    structural = structural and (size is None or table_end <= size)
    label = meta.MACHINES.get(machine, f"machine {machine:#x}")
    return Match(Rank.STRUCTURE if structural else Rank.MAGIC, f"{variant} {label}", variant)


INFO = ParserInfo(
    MODULE,
    probe=probe,
    extensions=meta.EXTENSIONS,
    label="Portable Executable",
    default_load=LoadPolicy("depth", max_depth=0),
    partial_ok=True,
)


def register(registry: pparse.TypeRegistry):
    registry.register_parser(MODULE, configure_pparser, INFO)
    registry.register_type(PeState)
    registry.register_type(PeContext)
