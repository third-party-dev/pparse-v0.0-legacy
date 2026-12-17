"""HDF5 container (docs/formats/FORMAT-hdf5.md).

Old-style files (everything default h5py writes): superblock 0 and 1, version 1
object headers, symbol-table groups, compact, contiguous and chunked (version 1
B-tree) datasets. New-style files (``libver="latest"``): superblock 2 and 3,
version 2 object headers with their checksums, link messages, dense link and
attribute storage (a fractal heap indexed by version 2 B-trees: a group with
more than 8 links, an object with more than 8 attributes), and every chunk
index of Data Layout version 4 and 5 (single chunk, implicit, fixed array,
extensible array, version 2 B-tree).

Value layout:

- The root is ``{"superblock": {...}, "root": object node}``.
- An object node (``ctx().kind == "object"``) holds ``{"kind", "address",
  "attributes", "messages", ...}``. ``kind`` is ``group``, ``dataset``,
  ``datatype`` or ``unknown``. ``messages`` lists every header message as
  ``[type, flags, address, length]``.
- A group adds ``"links"``: name -> object node, ``{"soft": path}``,
  ``{"external": [file, path]}`` or ``{"hard": address}``. An object has one
  node; any other link to it is the ``hard`` form, so the tree stays a tree
  whatever the file links. A link of a user-defined type is ``{"type": n}``.
- A version 2 object header that stores them adds ``"times"``: access,
  modification, change and birth time, in seconds.
- A dataset adds ``"shape"`` (``None`` for a null dataspace), ``"maxshape"``,
  ``"dtype"``, ``"layout"``, ``"filters"``, ``"fill"`` and ``"data"``.
- ``data`` is never decoded: ``bytes`` (compact), an unloaded node over the
  range (contiguous), a ``chunks`` node holding the list of unloaded chunk
  nodes (their ``ctx()`` has ``offset``, ``size`` and ``mask``), or ``None``
  (nothing stored, or a layout that is not supported).
- An attribute value is decoded for integers, floats, strings, enumerations of
  integers and arrays of these (nested lists for a simple dataspace). Other
  types are ``{"dtype", "shape", "raw"}``. A variable-length string longer than
  ``defer_bytes`` is an unloaded node. An attribute in dense storage whose
  message is longer than ``defer_bytes`` is ``{"dtype", "shape", "raw"}`` with
  an unloaded node over its bytes as ``raw``, whatever its type; the view's
  ``attrs()`` decodes it.
- Links and attributes in dense storage are in the same ``links`` and
  ``attributes`` as those of header messages. A dense group lists its links
  by name hash, not by name.

Addresses in values count from the base address (``superblock["offset"]``);
``Node.tell()`` is the offset in the data.

Each node's ``ctx()`` lists the structures read for it (``regions``), what was
found and not parsed (``unsupported``) and what was wrong (``problems``). A bad
address or count never stops the parse, and neither does a checksum that does
not match: it is a problem on the node whose structure it is.

Not parsed, and reported in ``unsupported`` with their byte ranges: a filtered
fractal heap, shared messages, filtered chunks whose edge chunks are not
filtered, virtual and external storage, Data Layout versions 1 and 2.

Options:

- ``defer_bytes`` (default 64 KiB): longest variable-length attribute string,
  and longest attribute message of dense storage, read during the parse.
"""

from __future__ import annotations

from typing import Any, Dict, List, Optional, Tuple, Type

import thirdparty.pparse.lib as pparse
from thirdparty.pparse.lib.derive import SourceWindow
from thirdparty.pparse.lib.identify import LoadPolicy, Match, ParserInfo, ProbeInput, Rank
from thirdparty.pparse.lazy.hdf5 import meta
from thirdparty.pparse.lazy.hdf5.node import NodeContext as Hdf5Context
from thirdparty.pparse.lazy.hdf5 import state as states
from thirdparty.pparse.lazy.hdf5.state import Hdf5ParsingState, Hdf5ParsingSuperblock

# Region names of the structures a walk may enter only once.
_ONCE = (
    "object header continuation",
    "group B-tree node",
    "symbol table node",
    "chunk B-tree node",
    "fixed array header",
    "fixed array data block",
    states.HEAP_HEADER,
    states.HEAP_DIRECT,
    states.HEAP_INDIRECT,
    states.TREE2_HEADER,
    states.TREE2_NODE,
    states.ARRAY_HEADER,
    states.ARRAY_INDEX,
    states.ARRAY_SUPER,
    states.ARRAY_DATA,
)
# Global heap collections kept decoded.
_HEAP_CACHE = 256
# Global heap object headers one parser reads. A collection is walked once while it is
# cached, so a file needs far fewer; the limit stops collections crafted to overlap.
_HEAP_WALK = 1 << 22
# Chunks of implicit indexes one parser makes nodes for. An implicit index has no index bytes,
# so many small datasets could each claim the same large run of chunks.
_IMPLICIT_CHUNKS = 1 << 22


@pparse.parser_factory("thirdparty.pparse.lazy.hdf5")
def configure_pparser(**kwargs: Any) -> Type[pparse.Parser]:

    defer_bytes_option = int(kwargs.get("defer_bytes", 64 * 1024))

    class Parser(pparse.Parser):
        CONTEXT_CLASS = Hdf5Context
        defer_bytes = defer_bytes_option


        # RULE: Parser knows extensions
        @staticmethod
        def match_extension(fname: str) -> bool:
            return bool(fname) and fname.lower().endswith(meta.EXTENSIONS)


        # RULE: Parser knows magic
        @staticmethod
        def match_magic(cursor: pparse.Cursor) -> bool:
            return cursor.peek(len(meta.SIGNATURE)) == meta.SIGNATURE


        def make_root_node(self, parent: Optional[pparse.Node] = None) -> pparse.Node:
            root = pparse.Node(
                self._source.open(), self, default_value={}, parent=parent, ctx_class=Hdf5Context
            )
            root.ctx()._next_state(Hdf5ParsingSuperblock)
            self._root = root
            return root


        def __init__(self, source: pparse.Extraction, id: str = "hdf5") -> None:
            super().__init__(source, id, Hdf5ParsingState)
            self._root: Optional[pparse.Node] = None
            self._window: Optional[SourceWindow] = None
            self._geometry: Optional[meta.Geometry] = None
            self._limit: Optional[int] = None
            # address -> (address of the owning node, epoch of its walk); see claim().
            self._tables: Optional[Dict[str, Dict[int, Tuple[int, Any]]]] = None
            self._epoch = 0
            self._heaps: Dict[int, Dict[str, Any]] = {}
            self._heap_walk = _HEAP_WALK
            self._implicit: Dict[int, int] = {}
            self._implicit_chunks = _IMPLICIT_CHUNKS


        @staticmethod
        def from_reader(reader: pparse.Reader, parent: Optional[Any] = None, name: str = "data.h5") -> pparse.Parser:
            """Create a parser over ``reader``; with ``parent`` the extraction is linked as a child."""
            return Parser(pparse.BytesExtraction.for_reader(name, reader, parent=parent))


        # ----- what the states share (none of it is saved: it is rebuilt from the tree) -----


        def window(self) -> SourceWindow:
            """The extraction's bytes, for reads at absolute offsets."""
            if self._window is None:
                self._window = SourceWindow(self.source())
            return self._window


        def root(self) -> Optional[pparse.Node]:
            if self._root is None:
                self._root = self.source().results().get(self.id())
            return self._root


        def set_superblock(self, fields: Dict[str, Any]) -> None:
            window = self.window()
            # The end-of-file address counts from the start of the file, not from the base address.
            limit = fields["eof_address"]
            if limit is not None:
                limit = max(0, limit - fields["offset"])
            end, total = window.end(), getattr(window.data, "length", None)
            if end is not None and total is not None and end < total:
                # The file is a slice of larger data: nothing of it is past the slice.
                inside = end - window.start - fields["offset"]
                limit = inside if limit is None else min(limit, inside)
            self._limit = limit
            self._geometry = meta.Geometry(
                origin=window.start + fields["offset"],
                o=fields["size_of_offsets"],
                n=fields["size_of_lengths"],
                leaf_k=fields.get("group_leaf_k", 4),
                internal_k=fields.get("group_internal_k", 16),
                chunk_k=fields.get("chunk_k", meta.DEFAULT_CHUNK_K),
                eof=fields["eof_address"],
            )


        def geometry(self) -> meta.Geometry:
            if self._geometry is None:
                self.set_superblock(self.root()._value["superblock"])
            assert self._geometry is not None
            return self._geometry


        def limit(self) -> Optional[int]:
            """The first address past the file, when it is known."""
            self.geometry()
            return self._limit


        def heap_cache(self, address: int) -> Dict[str, Any]:
            """Scratch dict for the global heap collection at ``address``."""
            if address not in self._heaps:
                if len(self._heaps) >= _HEAP_CACHE:
                    self._heaps.clear()
                self._heaps[address] = {}
            return self._heaps[address]


        def spend_heap_walk(self) -> bool:
            """Count one global heap object header read; ``False`` once the limit is reached."""
            self._heap_walk -= 1
            return self._heap_walk >= 0


        def spend_implicit(self, address: int, count: int) -> bool:
            """Count the ``count`` chunks of the implicit index at ``address``; ``False`` if all indexes together have too many.

            An index parsed again is counted once.
            """
            others = sum(self._implicit.values()) - self._implicit.get(address, 0)
            if others + count > self._implicit_chunks:
                return False
            self._implicit[address] = count
            return True


        def _load_tables(self) -> Dict[str, Dict[int, Tuple[int, Any]]]:
            """The claims made so far, read back from the tree (a loaded XML state has only the tree)."""
            if self._tables is not None:
                return self._tables
            tables: Dict[str, Dict[int, Tuple[int, Any]]] = {"objects": {}, "structs": {}, "indexes": {}}
            root = self.root()
            stack: List[pparse.Node] = [] if root is None else [root]
            while stack:
                node = stack.pop()
                ctx = node._ctx
                if ctx is None or not isinstance(ctx, Hdf5Context):
                    continue
                epoch = ctx.walk.get("epoch")
                if isinstance(epoch, int):
                    self._epoch = max(self._epoch, epoch)
                for name, address, _length in ctx.regions:
                    if name in _ONCE:
                        tables["structs"][address] = (ctx.address, epoch)
                value = node._value
                if not isinstance(value, dict):
                    continue
                links = value.get("links")
                children = [value.get("root"), value.get("data"), *(links.values() if isinstance(links, dict) else ())]
                for child in children:
                    if isinstance(child, pparse.Node) and isinstance(child._ctx, Hdf5Context):
                        if child._ctx.kind == "object":
                            tables["objects"][child._ctx.address] = (ctx.address, epoch)
                        if child._ctx.kind == "chunks":
                            tables["indexes"][child._ctx.address] = (ctx.address, epoch)
                        if child._ctx.kind in ("object", "chunks"):
                            stack.append(child)
            self._tables = tables
            return tables


        def next_epoch(self) -> int:
            """A number for one walk of one node (see ``claim``)."""
            self._load_tables()
            self._epoch += 1
            return self._epoch


        def claim(self, table: str, address: int, owner: int, epoch: int) -> bool:
            """Claim ``address`` for the walk ``epoch`` of the node at ``owner``.

            Each object header gets one node, each chunk index belongs to
            one dataset, and each B-tree node, symbol table node, continuation
            block and fixed array block is read once, so shared or cyclic
            addresses cannot repeat work. ``False`` means another node has it,
            or this walk had it already. A node that is parsed again (a new
            epoch) may claim again what an earlier walk of it claimed.
            """
            claims = self._load_tables()[table]
            held = claims.get(address)
            if held is not None and (held[0] != owner or held[1] == epoch):
                return False
            claims[address] = (owner, epoch)
            return True

    return Parser


def probe(sample: ProbeInput) -> Optional[Match]:
    """HDF5: STRUCTURE for a signature with a valid superblock, also after a user block.

    MAGIC when the signature is at offset 0 and the superblock is not valid;
    EXTENSION for the name alone.
    """
    head = sample.head
    for offset in meta.signature_offsets(len(head)):
        if head[offset : offset + len(meta.SIGNATURE)] != meta.SIGNATURE:
            continue
        try:
            fields = meta.superblock(head[offset : offset + 256])
        except (meta.Short, ValueError):
            break
        end = fields["eof_address"]
        # The end-of-file address counts from the start of the file, user block included.
        fits = end is None or sample.size is None or offset <= end <= sample.size
        if fits and fields.get("checksum_ok", True):
            from thirdparty.pparse.view.hickle import probe_hdf5_head

            hickle_version = probe_hdf5_head(head)
            if hickle_version is not None:
                return Match(Rank.STRUCTURE, f"HDF5 with Hickle {hickle_version} root attributes", "Hickle")
            return Match(Rank.STRUCTURE, f"HDF5 superblock v{fields['version']}", "HDF5 data")
        break
    if head.startswith(meta.SIGNATURE):
        return Match(Rank.MAGIC, "HDF5 signature", "HDF5 data")
    if sample.suffix in meta.EXTENSIONS:
        return Match(Rank.EXTENSION, f"extension {sample.suffix}", "HDF5 data")
    return None


INFO = ParserInfo(
    "thirdparty.pparse.lazy.hdf5",
    probe=probe,
    label="HDF5 data",
    default_load=LoadPolicy("depth", max_depth=16),
    partial_ok=True,
)


def register(registry: pparse.TypeRegistry) -> None:
    """Register the HDF5 parser and its classes with ``registry``."""
    registry.register_parser("thirdparty.pparse.lazy.hdf5", configure_pparser, INFO)
    registry.register_type(Hdf5Context)
    registry.register_type(Hdf5ParsingState)
