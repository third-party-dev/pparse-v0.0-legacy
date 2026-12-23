"""Progressive CUDA fatbinary reader with bounded GPU image extractions."""

import thirdparty.pparse.lib as pparse
from thirdparty.pparse.lib.identify import LoadPolicy, Match, ParserInfo, ProbeInput, Rank

from . import meta
from .container import CudaChildren
from .state import FatbinHeader, FatbinState

MODULE = "thirdparty.pparse.lazy.cuda_fatbin"


@pparse.parser_factory(MODULE)
def configure_pparser(**kwargs):
    class Parser(pparse.Parser):
        def __init__(self, source, id="cuda-fatbin"):
            super().__init__(source, id, FatbinState)

        @staticmethod
        def match_extension(fname):
            return bool(fname and fname.lower().endswith(meta.EXTENSIONS))

        @staticmethod
        def match_magic(cursor):
            return cursor.peek(len(meta.MAGIC)) == meta.MAGIC

        def make_root_node(self, parent=None):
            return self.new_node(parent, reader=self.source().open(), value={}, state=FatbinHeader)

    return Parser


def probe(sample: ProbeInput):
    head = bytes(sample.head[:4096])
    if not head.startswith(meta.MAGIC):
        if sample.suffix in meta.EXTENSIONS:
            return Match(Rank.EXTENSION, f"extension {sample.suffix}", "CUDA fatbinary")
        return None
    reason = "CUDA fatbinary magic"
    if len(head) >= 6:
        reason += f" v{int.from_bytes(head[4:6], 'little')}"
    rank = Rank.MAGIC
    if head.startswith(meta.SIGNATURE) and len(head) >= meta.HEADER.size + meta.ENTRY.size:
        _, _, header_size, body_size = meta.HEADER.unpack_from(head)
        size = header_size + body_size
        if size == sample.size:
            if size <= len(head):
                if meta.bundle_length(lambda at, count: head[at : at + count], 0, size) == size:
                    rank = Rank.STRUCTURE
            else:
                _, version, header_length, stored_size = meta.ENTRY.unpack_from(head, header_size)
                if version == meta.ENTRY_VERSION and meta.entry_fits(header_length, stored_size, body_size):
                    rank = Rank.STRUCTURE
    return Match(rank, reason, "CUDA fatbinary")


INFO = ParserInfo(
    MODULE,
    probe=probe,
    extensions=meta.EXTENSIONS,
    label="CUDA fatbinary",
    default_load=LoadPolicy("depth", max_depth=0),
    partial_ok=True,
    container=CudaChildren((".cubin", ".ptx")),
)


def register(registry: pparse.TypeRegistry):
    registry.register_parser(MODULE, configure_pparser, INFO)
    registry.register_type(FatbinState)
