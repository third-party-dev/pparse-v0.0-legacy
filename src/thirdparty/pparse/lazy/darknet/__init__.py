"""Darknet ``.weights`` files: a small header, then float32 tensors laid out by the ``.cfg``.

Value layout of the root (result key ``darknet``; offsets are relative to the extraction start)::

    header: {major, minor, revision, seen, seen_size, transpose, seen_rule_conflict}, data_start,
    cfg: Node | None (the ``darknet.cfg`` parse), cfg_source: "member" | "option" | "sibling" | None,
    layers: [{index, type, in: [c, h, w], out: [c, h, w], inputs: [layer index | -1], offset, nbytes,
              tensors: {name: Node (UNLOADED)}, shapes: {name: shape}, notes}],
    next_offset, floats, expected_bytes, trailing_bytes,
    unsupported: {layer, type, error, offset, length: None}      # only when layout stopped at a layer v1 cannot lay out
    payload: Node, float_count, misaligned_bytes                 # header-only mode (no cfg)

See docs/formats/FORMAT-darknet.md. Tensor names are ``<layer>.<part>`` (``0.biases``, ``0.weights``, ...).
"""

from __future__ import annotations

import struct
from typing import Any, Iterator, Optional, Type

import thirdparty.pparse.lib as pparse
from thirdparty.pparse.lazy.darknet import meta
from thirdparty.pparse.lazy.darknet.state import DarknetParsingHeader, DarknetParsingState
from thirdparty.pparse.lib.identify import Claim, Listing, LoadPolicy, Match, ParserInfo, ProbeInput, Rank

MODULE = "thirdparty.pparse.lazy.darknet"
CFG_MODULE = "thirdparty.pparse.lazy.darknet.cfg"


@pparse.parser_factory(MODULE)
def configure_pparser(cfg: Optional[str] = None, find_cfg: bool = True, **kwargs: Any) -> Type[pparse.Parser]:
    """``cfg``: path of the network description; ``find_cfg``: look for ``<stem>.cfg`` beside a file-backed weights file."""

    class Parser(pparse.Parser):

        @staticmethod
        def match_extension(fname: str) -> bool:
            return bool(fname) and fname.endswith(".weights")

        @staticmethod
        def match_magic(cursor: pparse.Cursor) -> bool:
            return False  # the header has no signature; probe() needs the suffix and the size

        def make_root_node(
            self,
            parent: Optional[pparse.Node] = None,
            init_state: Type[DarknetParsingState] = DarknetParsingHeader,
        ) -> pparse.Node:
            init_state = self._init_state_as_cls(init_state)
            root = pparse.Node(self._source.open(), self, default_value={}, parent=parent)
            root.ctx()._next_state(init_state)
            return root

        def __init__(self, source: pparse.Extraction, id: str = "darknet") -> None:
            super().__init__(source, id, DarknetParsingState)

        @staticmethod
        def from_reader(reader: pparse.Reader, parent: Optional[Any] = None, name: str = "data.weights") -> pparse.Parser:
            return Parser(pparse.BytesExtraction.for_reader(name, reader, parent=parent))

    return Parser


def probe(sample: ProbeInput) -> Optional[Match]:
    """``.weights`` with a plausible header and a size that is a whole number of floats (STRUCTURE); no suffix, no match."""
    if sample.name.lower().endswith(".espresso.weights"):
        return None  # Apple Espresso blob table, not a Darknet header
    if sample.suffix != ".weights" or len(sample.head) < meta.HEADER_BYTES:
        return None
    major, minor, revision = struct.unpack_from("<iii", sample.head)
    if min(major, minor, revision) < 0 or max(major, minor, revision) > 1 << 20:
        return None
    seen_size = meta.header_layout(major, minor)[0]
    if sample.size is not None and (sample.size < meta.HEADER_BYTES + seen_size or sample.size % 4):
        return None
    return Match(Rank.STRUCTURE, f"Darknet weights header {major}.{minor}.{revision}", "Darknet weights")


def claim(listing: Listing) -> Iterator[Claim]:
    """Pair ``.weights`` with the cfg of the same stem (STRUCTURE), or with the only cfg of the directory.

    In the second case the cfg is laid out and its expected size compared with the weights: equal gives
    STRUCTURE, a shorter (truncated) weights file MAGIC, a longer one no claim (plan §7).
    """
    cfgs = [e for e in listing.entries if not e.is_group and (e.matches.get(CFG_MODULE) is not None)]
    weights = [
        e for e in listing.entries if not e.is_group and e.matches.get(MODULE) is not None and e.matches[MODULE].rank >= Rank.STRUCTURE
    ]
    for entry in weights:
        stem = entry.name.rsplit(".", 1)[0]
        same = [c for c in cfgs if c.name.rsplit(".", 1)[0] == stem]
        if same:
            yield Claim(MODULE, entry.path, {"cfg": same[0].path}, frozenset({"cfg"}), Rank.STRUCTURE)
            continue
        if len(cfgs) == 1 and len(weights) == 1 and entry.size is not None:
            fit = _fit(listing, cfgs[0], entry)
            if fit is not None:
                yield Claim(MODULE, entry.path, {"cfg": cfgs[0].path}, frozenset({"cfg"}), fit)


def _fit(listing: Listing, cfg: Any, weights: Any) -> Optional[Rank]:
    try:
        text = listing.read(cfg.path, 1 << 20).decode("utf-8", errors="replace")
        sample = listing.sample(weights.path)
        header = struct.unpack_from("<iii", sample.head) if sample else None
        if header is None:
            return None
        seen_size, transpose, _conflict = meta.header_layout(header[0], header[1])
        expected = meta.HEADER_BYTES + seen_size + 4 * meta.total_floats(meta.plan_layout(meta.sections_from_text(text), transpose))
    except (ValueError, struct.error, pparse.UnsupportedFormatException):
        return None
    if weights.size == expected:
        return Rank.STRUCTURE
    return Rank.MAGIC if weights.size < expected else None


INFO = ParserInfo(
    MODULE,
    probe=probe,
    label="Darknet weights",
    default_load=LoadPolicy("lazy"),
    partial_ok=True,
    claim=claim,
)


def register(registry: pparse.TypeRegistry) -> None:
    registry.register_parser(MODULE, configure_pparser, INFO)
    registry.register_type(DarknetParsingState)
