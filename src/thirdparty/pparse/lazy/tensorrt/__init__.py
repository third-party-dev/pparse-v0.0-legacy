"""Progressive reader for TensorRT serialized plan envelopes."""

import struct

import thirdparty.pparse.lib as pparse
from thirdparty.pparse.lib.identify import PROBE_HEAD, LoadPolicy, Match, ParserInfo, ProbeInput, Rank

from . import meta
from .container import TensorRTContainer
from .state import TensorRTContext, TensorRTParsingStart, TensorRTParsingState

MODULE = "thirdparty.pparse.lazy.tensorrt"


@pparse.parser_factory(MODULE)
def configure_pparser(inspect_payload=False, inspect_nael=False, **kwargs):
    class Parser(pparse.Parser):
        inspect_ngne = inspect_payload
        inspect_pe_cuda = inspect_nael
        CONTEXT_CLASS = TensorRTContext

        def __init__(self, source, id="tensorrt"):
            super().__init__(source, id, TensorRTParsingState)

        @staticmethod
        def match_extension(fname):
            return bool(fname and fname.lower().endswith(meta.EXTENSIONS))

        @staticmethod
        def match_magic(cursor):
            return meta.plan_offset(cursor.peek(PROBE_HEAD)) is not None

        def make_root_node(self, parent=None):
            return self.new_node(parent, reader=self.source().open(), value={}, state=TensorRTParsingStart)

    return Parser


def _check_ftrt(head, size):
    if len(head) < meta.FTRT_HEADER_SIZE:
        return False
    count, total, _, _ = meta.FTRT_HEADER.unpack_from(head, 8)
    if total != size or not meta.directory_fits(count, total):
        return False
    directory_end = meta.FTRT_HEADER_SIZE + count * meta.ENTRY.size
    if directory_end > len(head):
        return False
    spans = []
    for _, _, offset, length in meta.ENTRY.iter_unpack(head[meta.FTRT_HEADER_SIZE:directory_end]):
        if not meta.section_fits(offset, length, directory_end, size):
            return False
        spans.append((offset, offset + length))
    end = directory_end
    for offset, stop in sorted(spans):
        if offset < end:
            return False
        end = stop
    return True


def probe(sample: ProbeInput):
    head = bytes(sample.head[:PROBE_HEAD])
    start = meta.plan_offset(head)
    if start is None:
        if sample.suffix in meta.EXTENSIONS:
            return Match(Rank.EXTENSION, f"extension {sample.suffix}", "TensorRT")
        return None

    plan = head[start:]
    magic = plan[:4]
    reason = f"Ultralytics wrapper, {magic.decode()}" if start else magic.decode()
    if len(plan) < 8:
        return Match(Rank.MAGIC, reason, "TensorRT")
    revision, = struct.unpack_from("<I", plan, 4)
    reason += f" revision {revision:#x}"
    size = None if sample.size is None else sample.size - start

    structural = False
    if magic == meta.FTRT and revision == 0:
        if len(plan) >= 28:
            producer = ".".join(str(part) for part in plan[24:28])
            reason += f", TensorRT {producer}"
        structural = size is not None and _check_ftrt(plan, size)
    elif magic == meta.PTRT and revision in meta.RAW_PTRT:
        header_size, size_offset = meta.RAW_PTRT[revision]
        if len(plan) >= header_size and size is not None:
            body_size, = struct.unpack_from("<Q", plan, size_offset)
            structural = size == header_size + body_size
    return Match(Rank.STRUCTURE if structural else Rank.MAGIC, reason, "TensorRT")


INFO = ParserInfo(
    MODULE,
    probe=probe,
    extensions=meta.EXTENSIONS,
    label="TensorRT",
    default_load=LoadPolicy("depth", max_depth=0),
    partial_ok=True,
    container=TensorRTContainer(),
)


def register(registry: pparse.TypeRegistry):
    registry.register_parser(MODULE, configure_pparser, INFO)
    registry.register_type(TensorRTContext)
    registry.register_type(TensorRTParsingState)
