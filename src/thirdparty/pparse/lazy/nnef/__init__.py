"""NNEF 1.0 graph text, quantization and tensor files."""

import struct

import thirdparty.pparse.lib as pparse
from thirdparty.pparse.lib.identify import Claim, LoadPolicy, Match, ParserInfo, Rank

from .state import HEADER, HEADER_SIZE, MAGIC, NnefState, Quantization, TensorHeader, Version, tensor_header
from .text import GRAPH, QUANT, VERSION

MODULE = "thirdparty.pparse.lazy.nnef"


def probe(sample):
    head = sample.head[:4096]
    if head.startswith(MAGIC):
        if len(head) < 4:
            return Match(Rank.MAGIC, "NNEF DAT signature", "NNEF tensor", {"encoding": "dat"})
        version = f"{head[2]}.{head[3]}"
        rank = Rank.MAGIC
        if head[2:4] == b"\x01\x00" and len(head) >= HEADER_SIZE:
            try:
                length = tensor_header(struct.unpack_from(HEADER, head))[1]
            except pparse.UnsupportedFormatException:
                return None
            if sample.size in (None, HEADER_SIZE + length, HEADER_SIZE + length + 4):
                rank = Rank.STRUCTURE
        return Match(rank, f"NNEF tensor signature v{version}", "NNEF tensor", {"encoding": "dat"})
    match = VERSION.match(head)
    if match and GRAPH.search(head, match.end()):
        return Match(Rank.STRUCTURE, f"NNEF graph v{match[1].decode()}", "NNEF graph", {"encoding": "graph"})
    if sample.name == "graph.quant" and QUANT.match(head):
        return Match(Rank.STRUCTURE, "NNEF quantization entry", "NNEF quantization", {"encoding": "quant"})
    if sample.suffix == ".nnef":
        return Match(Rank.EXTENSION, "extension .nnef", "NNEF graph", {"encoding": "graph"})
    return None


@pparse.parser_factory(MODULE)
def configure_pparser(encoding=None):
    class Parser(pparse.Parser):
        def __init__(self, source, id="nnef"):
            super().__init__(source, id, NnefState)

        @staticmethod
        def match_magic(cursor):
            return bytes(cursor.peek(2)) == MAGIC

        @staticmethod
        def match_extension(fname):
            return bool(fname and (fname.endswith(".nnef") or fname.rsplit("/", 1)[-1] == "graph.quant"))

        def make_root_node(self, parent=None):
            source = self.source()
            reader = source.open()
            kind = encoding
            if kind is None:
                name = source.name() or ""
                if bytes(reader.peek(2)) == MAGIC or name.endswith(".dat"):
                    kind = "dat"
                else:
                    kind = "quant" if name.rsplit("/", 1)[-1] == "graph.quant" else "graph"
            state = {"dat": TensorHeader, "quant": Quantization, "graph": Version}[kind]
            return self.new_node(parent, reader=reader, value={"format": kind, "regions": []}, state=state)

    return Parser


def claim(listing):
    for anchor in listing.entries:
        match = anchor.matches.get(MODULE)
        if anchor.is_group or anchor.name != "graph.nnef" or not match or match.rank != Rank.STRUCTURE:
            continue
        prefix = anchor.path[: -len("graph.nnef")]
        members = {}
        for candidate in listing.entries:
            if candidate.is_group or candidate.path == anchor.path or not candidate.path.startswith(prefix):
                continue
            relative = candidate.path[len(prefix) :]
            match = candidate.matches.get(MODULE)
            if match and (relative == "graph.quant" or relative.lower().endswith(".dat")):
                members[relative] = candidate.path
        if members:
            yield Claim(MODULE, anchor.path, members, options={"encoding": "graph"})


def register(registry):
    registry.register_parser(
        MODULE,
        configure_pparser,
        ParserInfo(MODULE, probe=probe, claim=claim, label="NNEF", default_load=LoadPolicy("full"), partial_ok=True),
    )
    registry.register_type(NnefState)
