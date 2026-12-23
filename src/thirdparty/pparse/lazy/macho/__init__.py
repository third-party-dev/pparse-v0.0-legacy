"""Identify Mach-O images and provide a progressive parser factory."""

import struct

import thirdparty.pparse.lib as pparse
from thirdparty.pparse.lib.derive import SourceWindow
from thirdparty.pparse.lib.identify import LoadPolicy, Match, ParserInfo, ProbeInput, Rank
from thirdparty.pparse.lib.provenance import Slice

from . import meta
from .container import MachOContainer
from .state import MachOContext, MachOStart, MachOState

MODULE = "thirdparty.pparse.lazy.macho"


@pparse.parser_factory(MODULE)
def configure_pparser(**kwargs):
    class Parser(pparse.Parser):
        CONTEXT_CLASS = MachOContext

        def __init__(self, source, id="macho"):
            super().__init__(source, id, MachOState)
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
        def match_magic(cursor):
            head = cursor.peek(4096)
            match = probe(ProbeInput("", "", None, head))
            return match is not None and match.rank >= Rank.MAGIC

        @staticmethod
        def match_extension(fname):
            return bool(fname and fname.lower().endswith(meta.EXTENSIONS))

        def make_root_node(self, parent=None):
            return self.new_node(parent, reader=self.source().open(), value={}, state=MachOStart)

    return Parser


def _probe_fat(head, bits, size):
    layout = meta.FAT_LAYOUT[bits]
    if len(head) < 8 + layout.size:
        return None
    (count,) = struct.unpack_from(">I", head, 4)
    table_end = 8 + count * layout.size
    if not count or (size is not None and table_end > size):
        return None
    span_count = min(count, (len(head) - 8) // layout.size)
    spans = []
    for i in range(span_count):
        arch = meta.architecture(layout.unpack_from(head, 8 + i * layout.size))
        if arch["cpu_name"] is None or not meta.fat_extent(arch, table_end):
            return None
        offset, end = arch["offset"], arch["offset"] + arch["length"]
        if size is not None and end > size:
            return None
        spans.append((offset, end))
    spans.sort()
    if any(left[1] > right[0] for left, right in zip(spans, spans[1:])):
        return None
    rank = Rank.STRUCTURE if span_count == count and size is not None else Rank.MAGIC
    return Match(rank, f"Mach-O universal fat{bits}, {count} architectures", "Mach-O")


def probe(sample: ProbeInput):
    head = sample.head[:4096]
    magic = bytes(head[:4])
    if magic in meta.FAT_MAGIC:
        return _probe_fat(head, meta.FAT_MAGIC[magic], sample.size)
    if magic not in meta.THIN_MAGIC:
        if sample.suffix in meta.EXTENSIONS:
            return Match(Rank.EXTENSION, f"extension {sample.suffix}", "Mach-O")
        return None
    bits, order = meta.THIN_MAGIC[magic]
    layout, *_ = meta.layouts(bits, order)
    reason = f"Mach-O {bits}-bit"
    rank = Rank.MAGIC
    header_size = 4 + layout.size
    if len(head) >= header_size:
        cpu, _, file_type, count, length, *_ = layout.unpack_from(head, 4)
        if cpu in meta.CPU_NAMES:
            reason += f" {meta.CPU_NAMES[cpu]}"
        if file_type in meta.FILE_TYPES:
            reason += f" {meta.FILE_TYPES[file_type]}"
        if (
            file_type in meta.FILE_TYPES
            and count * 8 <= length
            and (sample.size is None or header_size + length <= sample.size)
        ):
            rank = Rank.STRUCTURE
    return Match(rank, reason, "Mach-O")


INFO = ParserInfo(
    MODULE,
    probe=probe,
    extensions=meta.EXTENSIONS,
    label="Mach-O",
    default_load=LoadPolicy("depth", max_depth=0),
    partial_ok=True,
    container=MachOContainer(),
)


def register(registry: pparse.TypeRegistry):
    registry.register_parser(MODULE, configure_pparser, INFO)
    registry.register_type(MachOContext)
    registry.register_type(MachOState)
