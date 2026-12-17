"""MXNet native NDArray streams and Symbol JSON checkpoint pairs."""

from __future__ import annotations

import re

import thirdparty.pparse.lib as pparse
from thirdparty.pparse.lazy.numpy import MODULE as NUMPY
from thirdparty.pparse.lazy.numpy import NumpyContainer
from thirdparty.pparse.lazy.numpy import probe as numpy_probe
from thirdparty.pparse.lib.identify import Claim, Listing, LoadPolicy, Match, ParserInfo, ProbeInput, Rank

from .state import MAGIC, MxnetStart, MxnetState

MODULE = "thirdparty.pparse.lazy.mxnet"
SYMBOL_SUFFIX = "-symbol.json"
EPOCH = re.compile(r"(.+)-([0-9]{4,})\.params\Z")


def matching_params(symbol_name: str, names) -> list[str]:
    """Return checkpoint candidates with the newest decimal epoch first."""
    prefix = symbol_name.removesuffix(SYMBOL_SUFFIX)
    matches = []
    for name in names:
        matched = EPOCH.fullmatch(name)
        if matched and matched[1] == prefix:
            epoch = matched[2].lstrip("0")
            matches.append((len(epoch), epoch, name))
    return [name for _, _, name in sorted(matches, reverse=True)]


def _symbol_probe(sample: ProbeInput) -> Match | None:
    if sample.first_byte() != b"{":
        return None
    head = sample.head[:4096]
    tail = sample.tail[-4096:] if sample.tail else sample.head[-4096:]
    pattern = rb'"%s"\s*:\s*\['
    if re.search(rb'"op"\s*:\s*"tvm_op"', head + tail):
        return None
    if all(
        re.search(pattern % key, head) or re.search(pattern % key, tail) for key in (b"nodes", b"arg_nodes", b"heads")
    ):
        return Match(Rank.STRUCTURE, "Symbol name and nodes, arg_nodes, heads", "MXNet Symbol")
    if sample.size is None or sample.size > len(sample.head):
        return Match(Rank.EXTENSION, f"suffix {SYMBOL_SUFFIX}", "MXNet Symbol")
    return None


def probe(sample: ProbeInput) -> Match | None:
    if sample.head.startswith(MAGIC) and (len(sample.head) < 16 or sample.head[8:16] == bytes(8)):
        return Match(Rank.MAGIC, "NDArray list magic 0x112", "MXNet parameters")
    if sample.name.lower().endswith(SYMBOL_SUFFIX):
        return _symbol_probe(sample)
    if sample.suffix == ".params" and sample.head.startswith(b"PK"):
        match = numpy_probe(sample)
        if match is not None and match.rank == Rank.STRUCTURE:
            return Match(Rank.STRUCTURE, "NumPy archive with .params suffix", "MXNet NumPy parameters")
    return None


def claim(listing: Listing):
    entries = {entry.name: entry for entry in listing.entries if not entry.is_group}
    for name, anchor in entries.items():
        if not name.lower().endswith(SYMBOL_SUFFIX):
            continue
        match = anchor.matches.get(MODULE)
        if match is None or match.rank < Rank.STRUCTURE:
            continue
        for param_name in matching_params(name, entries):
            params = entries[param_name]
            if MODULE in params.matches or NUMPY in params.matches:
                yield Claim(MODULE, anchor.path, {"params": params.path}, frozenset({"params"}), Rank.STRUCTURE)
                break


@pparse.parser_factory(MODULE)
def configure_pparser() -> type[pparse.Parser]:
    class Parser(pparse.Parser):
        def __init__(self, source: pparse.Extraction, id: str = "mxnet") -> None:
            super().__init__(source, id, MxnetState)

        @staticmethod
        def match_extension(fname: str) -> bool:
            return fname.lower().endswith((".params", SYMBOL_SUFFIX))

        @staticmethod
        def match_magic(cursor: pparse.Cursor) -> bool:
            return bytes(cursor.peek(16)) == MAGIC + bytes(8)

        def make_root_node(self, parent: pparse.Node | None = None) -> pparse.Node:
            return self.new_node(parent, state=MxnetStart, reader=self.source().open(), value={})

    return Parser


INFO = ParserInfo(
    MODULE,
    probe=probe,
    claim=claim,
    label="MXNet",
    partial_ok=True,
    container=NumpyContainer(),
    supersedes=("thirdparty.pparse.lazy.json", NUMPY),
    default_load=LoadPolicy("depth", max_depth=64),
)


def register(registry: pparse.TypeRegistry) -> None:
    registry.register_parser(MODULE, configure_pparser, INFO)
    registry.register_type(MxnetState)
