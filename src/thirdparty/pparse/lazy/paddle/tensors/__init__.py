"""Paddle DenseTensor streams (``.pdiparams``, ``__params__``, per-variable files): concatenated records of
a fixed header, a protobuf ``TensorDesc`` and the raw data (docs/formats/FORMAT-paddle.md, P2).

Value layout of the root (result key ``paddle_tensors``; offsets are relative to the extraction start)::

    records: [Node, ...]          one record node per tensor, in file order
    end_offset                    where the stream ended (only when it ended between two records)

Value layout of a record node::

    index, offset, version, lod_level, lod: [{byte_size, offsets | None}], tensor_version,
    desc_offset, desc_size, desc: Node (the TensorDesc parse), dtype (pparse name | None), dtype_code,
    dims, elem_count, nbytes, data_offset, data: Node (UNLOADED: the raw bytes), end

The stream stores no names: the group parser and views pair records with the program's persistable variables.
A record that cannot be laid out (unknown dtype, dynamic dims, bad header) raises ``UnsupportedFormatException``;
the earlier records stay in the tree.
"""

from __future__ import annotations

import struct
from typing import Any, Callable, List, Optional, Tuple, Type

import thirdparty.pparse.lib as pparse
from thirdparty.pparse.lazy.paddle import meta
from thirdparty.pparse.lazy.paddle.tensors.state import PdTensorsNext, PdTensorsParsingState
from thirdparty.pparse.lib.identify import PROBE_HEAD, LoadPolicy, Match, ParserInfo, ProbeInput, Rank

MODULE = "thirdparty.pparse.lazy.paddle.tensors"
EXTENSION_NAMES = (".pdiparams", "__params__")
EXTENSION_BARE = ("params",)


@pparse.parser_factory(MODULE)
def configure_pparser(**kwargs: Any) -> Type[pparse.Parser]:
    class Parser(pparse.Parser):
        @staticmethod
        def match_extension(fname: str) -> bool:
            return bool(fname) and (fname.endswith(".pdiparams") or fname.rsplit("/", 1)[-1] == "__params__")

        @staticmethod
        def match_magic(cursor: pparse.Cursor) -> bool:
            length = cursor.data().length
            size = None if length is None else length - cursor.tell()
            return stream_start(cursor.peek(PROBE_HEAD), size) is not None

        @staticmethod
        def from_reader(reader: pparse.Reader, parent: Optional[Any] = None, name: str = "data.pdiparams") -> pparse.Parser:
            return Parser(pparse.BytesExtraction.for_reader(name, reader, parent=parent))

        def make_root_node(
            self, parent: Optional[pparse.Node] = None, init_state: Type[PdTensorsParsingState] = PdTensorsNext
        ) -> pparse.Node:
            init_state = self._init_state_as_cls(init_state)
            root = pparse.Node(self._source.open(), self, default_value={}, parent=parent)
            root.ctx()._next_state(init_state)
            return root

        def __init__(self, source: pparse.Extraction, id: str = "paddle_tensors") -> None:
            super().__init__(source, id, PdTensorsParsingState)

    return Parser


def _varint(data: bytes, pos: int) -> Optional[Tuple[int, int]]:
    value = 0
    for i in range(10):
        if pos + i >= len(data):
            return None
        byte = data[pos + i]
        value |= (byte & 0x7F) << (7 * i)
        if not byte & 0x80:
            return value, pos + i + 1
    return None


def _desc(raw: bytes) -> Optional[Tuple[int, List[int]]]:
    """Decode a ``TensorDesc`` (data_type = 1, dims = 2; unpacked or packed) or ``None`` if it does not fit."""
    pos, code, dims = 0, None, []
    while pos < len(raw):
        key = _varint(raw, pos)
        if key is None:
            return None
        pos = key[1]
        number, wire = key[0] >> 3, key[0] & 7
        if wire == 0:
            val = _varint(raw, pos)
            if val is None:
                return None
            pos = val[1]
            if number == 1:
                code = val[0]
            elif number == 2:
                dims.append(val[0] - (1 << 64) if val[0] >= 1 << 63 else val[0])
        elif wire == 2 and number == 2:
            ln = _varint(raw, pos)
            if ln is None or ln[1] + ln[0] > len(raw):
                return None
            pos, end = ln[1], ln[1] + ln[0]
            while pos < end:
                val = _varint(raw, pos)
                if val is None:
                    return None
                pos = val[1]
                dims.append(val[0] - (1 << 64) if val[0] >= 1 << 63 else val[0])
        else:
            return None
    return (code, dims) if code is not None else None


def stream_start(
    head: bytes, size: Optional[int], read_at: Optional[Callable[[int, int], bytes]] = None
) -> Optional[Tuple[str, List[int], int]]:
    """Check the first record: ``(dtype name, dims, record end offset)`` or ``None``.

    The record must decode, its dtype must be known, its data must fit in ``size`` and either end the file or be
    followed by a plausible next header (``u32 0``, ``u64 lod_level <= MAX_LOD_LEVEL``): E4 in the FORMAT doc.
    """
    if len(head) < 24 or head[:4] != b"\0\0\0\0":
        return None
    lod_level = struct.unpack_from("<Q", head, 4)[0]
    if lod_level > meta.MAX_LOD_LEVEL:
        return None
    pos = 12
    for _ in range(lod_level):
        if pos + 8 > len(head):
            return None
        byte_size = struct.unpack_from("<Q", head, pos)[0]
        pos += 8 + byte_size
    if pos + 8 > len(head) or struct.unpack_from("<I", head, pos)[0] != 0:
        return None
    desc_size = struct.unpack_from("<i", head, pos + 4)[0]
    pos += 8
    if not 0 < desc_size <= meta.MAX_DESC_SIZE or pos + desc_size > len(head):
        return None
    decoded = _desc(head[pos : pos + desc_size])
    info = meta.dtype_info(decoded[0]) if decoded else None
    if decoded is None or info is None:
        return None
    count = meta.element_count(decoded[1])
    if count is None:
        return None
    end = pos + desc_size + count * info[1]
    if size is not None and end > size:
        return None
    if size is not None and end == size:
        return info[0], decoded[1], end
    following = head[end : end + 12]
    if len(following) < 12 and read_at is not None and end < len(head) + (size or 0):
        following = read_at(end, 12)
    if len(following) == 12:
        if following[:4] == b"\0\0\0\0" and struct.unpack_from("<Q", following, 4)[0] <= meta.MAX_LOD_LEVEL:
            return info[0], decoded[1], end
        return None
    # The next header is out of reach: only a file whose size is known and ends in the data is certain.
    return None


def probe(sample: ProbeInput) -> Optional[Match]:
    """STRUCTURE by content (any name); a ``.pdiparams``/``__params__``/``params`` name alone is EXTENSION."""
    found = stream_start(sample.head, sample.size, sample.read_at)
    if found is not None:
        dtype, dims, _end = found
        reason = f"DenseTensor stream, first record {dtype} {dims}"
        return Match(Rank.STRUCTURE, reason, "Paddle tensor stream")
    if sample.suffix == ".pdiparams" or sample.name in ("__params__", "params"):
        return Match(Rank.EXTENSION, f"name {sample.name}", "Paddle tensor stream")
    return None


INFO = ParserInfo(
    MODULE,
    probe=probe,
    label="Paddle tensor stream",
    default_load=LoadPolicy("lazy"),
    partial_ok=False,
)


def register(registry: pparse.TypeRegistry) -> None:
    registry.register_parser(MODULE, configure_pparser, INFO)
    registry.register_type(PdTensorsParsingState)
