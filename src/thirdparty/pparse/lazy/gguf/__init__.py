
# gguf/__init__.py

"""GGUF model files (llama.cpp / ggml): header, KV metadata, tensor infos, aligned tensor data.

Value layout of the root (result key ``gguf``; offsets are relative to the GGUF start)::

    magic, version, version_evidence, endian ("<" or ">"), header_length,
    tensor_count, metadata_count,
    metadata: {key: value | Node}, metadata_types: {key: value type}, duplicate_keys: [{key, offset}],
    tensors: [{index, name, n_dims, dims, shape, ggml_type, type, offset, abs_offset, n_elements,
               block: [elems, bytes] | None, nbytes | None, data: Node (UNLOADED) | None, errors}],
    kv_end, infos_end, alignment, alignment_error, data_start, data_end, data_size, tiled,
    regions: [{kind, name, offset, length, evidence, ...}], metadata_summary, split,
    shards: {number: Node}      # only on a scanner group: the other shards, each the root of its own file

A KV value is a plain value, or a ``Node`` for an array that is not small and scalar: its value is
``{elem_type, elem_name, count, items | None, offset, nbytes, data}``. See docs/formats/FORMAT-gguf.md.
"""

from __future__ import annotations

import logging
import re
import struct
from typing import Any, Dict, Iterable, Iterator, Optional, Tuple, Type

log = logging.getLogger(__name__)

import thirdparty.pparse.lib as pparse
from thirdparty.pparse.lazy.gguf import meta
from thirdparty.pparse.lazy.gguf.state import (
    GgufParsingHeader,
    GgufParsingState,
)
from thirdparty.pparse.lib.identify import Claim, Listing, LoadPolicy, Match, ParserInfo, ProbeInput, Rank

MODULE = "thirdparty.pparse.lazy.gguf"
_SHARD = re.compile(r"(?P<base>.*)-(?P<no>\d{5})-of-(?P<count>\d{5})\.gguf")


@pparse.parser_factory(MODULE)
def configure_pparser(**kwargs: Any) -> Type[pparse.Parser]:

    class Parser(pparse.Parser):

        @staticmethod
        def match_extension(fname: str) -> bool:
            return bool(fname) and fname.endswith(".gguf")

        @staticmethod
        def match_magic(cursor: pparse.Cursor) -> bool:
            head = cursor.peek(8)
            return head[:4] == meta.MAGIC and len(head) == 8 and meta.decode_version(head[4:8]) is not None

        def make_root_node(
            self,
            parent: Optional[pparse.Node] = None,
            init_state: Type[GgufParsingState] = GgufParsingHeader,
        ) -> pparse.Node:
            init_state = self._init_state_as_cls(init_state)

            root = pparse.Node(self._source.open(), self, default_value={}, parent=parent)
            root.ctx()._next_state(init_state)
            return root

        def __init__(self, source: pparse.Extraction, id: str = "gguf") -> None:
            super().__init__(source, id, GgufParsingState)

        @staticmethod
        def from_reader(
            reader: pparse.Reader, parent: Optional[Any] = None, name: str = "data.gguf"
        ) -> pparse.Parser:
            """Create a parser over ``reader``; with ``parent`` the extraction is linked as a child."""
            extraction = pparse.BytesExtraction.for_reader(name, reader, parent=parent)
            return Parser(extraction)

    return Parser


def probe(sample: ProbeInput) -> Optional[Match]:
    """GGUF: ``GGUF`` magic; ``STRUCTURE`` with a valid version and counts that fit the size (FORMAT "Identification")."""
    head = sample.head
    if head[:4] == meta.MAGIC:
        decoded = meta.decode_version(head[4:8]) if len(head) >= 8 else None
        if decoded is None:
            return Match(Rank.MAGIC, "magic GGUF", "GGUF model")
        version, endian = decoded
        width = meta.VERSION_WIDTHS[version]
        label = f"magic GGUF v{version}" + (" big-endian" if endian == ">" else "")
        if len(head) < 8 + 2 * width:
            return Match(Rank.MAGIC, label, "GGUF model")
        code = "I" if width == 4 else "Q"
        tensors, kvs = struct.unpack_from(endian + code + code, head, 8)
        if sample.size is not None:
            needed = kvs * meta.MIN_KV[width] + tensors * meta.MIN_TENSOR_INFO[width]
            if needed > sample.size - 8 - 2 * width:
                return Match(Rank.MAGIC, label + ", counts exceed the size", "GGUF model")
        return Match(Rank.STRUCTURE, label, "GGUF model")
    if sample.suffix == ".gguf":
        return Match(Rank.EXTENSION, "extension .gguf", "GGUF model")
    return None


def shard_sets(names: Iterable[str]) -> Dict[Tuple[str, int], Dict[int, str]]:
    """``{(base, count): {number: name}}`` of the names llama-gguf-split gives shards; numbers start at 1."""
    found: Dict[Tuple[str, int], Dict[int, str]] = {}
    for name in names:
        match = _SHARD.fullmatch(name)
        if match and 1 <= int(match["no"]) <= int(match["count"]):
            found.setdefault((match["base"], int(match["count"])), {})[int(match["no"])] = name
    return found


def claim(listing: Listing) -> Iterator[Claim]:
    """Group shards on the first one, which holds the metadata; a set with holes is a weaker claim."""
    entries = {
        e.name: e for e in listing.entries if not e.is_group and MODULE in e.matches and e.matches[MODULE].rank >= Rank.MAGIC
    }
    for (_base, count), names in shard_sets(entries).items():
        if 1 in names and len(names) > 1:
            members = {f"shard{no}": entries[names[no]].path for no in sorted(names) if no != 1}
            yield Claim(MODULE, entries[names[1]].path, members, rank=Rank.STRUCTURE if len(names) == count else Rank.MAGIC)


INFO = ParserInfo(
    MODULE,
    probe=probe,
    label="GGUF model",
    default_load=LoadPolicy("identify"),
    partial_ok=True,
    claim=claim,
)


def register(registry: pparse.TypeRegistry) -> None:
    """Register the GGUF parser and its classes with ``registry``."""
    registry.register_parser(MODULE, configure_pparser, INFO)
    registry.register_type(GgufParsingState)
