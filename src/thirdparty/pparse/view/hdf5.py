#!/usr/bin/env python3

from __future__ import annotations

import itertools
import logging
from typing import Any, Dict, Iterator, List, NamedTuple, Optional, Tuple

log = logging.getLogger(__name__)

import thirdparty.pparse.lib as pparse
from thirdparty.pparse.lazy.hdf5 import meta
from thirdparty.pparse.lib.codecs import codec
from thirdparty.pparse.view.base import View

# Soft links followed for one path.
MAX_HOPS = 32


class Dataset(NamedTuple):
    """One dataset.

    Attributes:
        path: Its first path in the file.
        dtype: The datatype (``dtype.get("name")`` is the pparse dtype name, if it has one).
        shape: Dimensions; ``[]`` for a scalar, ``None`` for a null dataspace.
        layout: ``compact``, ``contiguous``, ``chunked``, or ``None`` when the layout is not supported.
        filters: Filter ids, in pipeline order.
        ranges: ``(offset, length)`` of the stored bytes, in the data: one for a
            contiguous or compact dataset, one per chunk for a chunked one.
            ``None`` while the chunk index is not loaded.
    """

    path: str
    dtype: Optional[Dict[str, Any]]
    shape: Optional[List[int]]
    layout: Optional[str]
    filters: List[int]
    ranges: Optional[List[Tuple[int, int]]]


class Hdf5(View):
    """HDF5 files.

    Listing (``walk``, ``datasets``, ``regions``, ``coverage``, ``problems``,
    ``unsupported``) reports the tree as far as it is parsed and loads nothing.
    ``get``, ``attrs`` and ``read`` load what they are asked for.

    Args:
        defer_bytes: The parser option of the same name.
        max_bytes: Largest dataset ``read`` assembles.
    """

    PARSER_MODULE = "thirdparty.pparse.lazy.hdf5"
    RESULT_KEY = "hdf5"
    DEFAULT_NAME = "unnamed.h5"


    def __init__(
        self,
        extraction: Optional[pparse.BytesExtraction] = None,
        tolerant: bool = True,
        defer_bytes: Optional[int] = None,
        max_bytes: int = 1 << 30,
    ) -> None:
        super().__init__(extraction, tolerant=tolerant)
        self._defer_bytes = defer_bytes
        self.max_bytes = max_bytes
        self._index: Dict[int, pparse.Node] = {}


    def parser_options(self, fname: str) -> Dict[str, Any]:
        return {} if self._defer_bytes is None else {"defer_bytes": self._defer_bytes}


    # ----- the tree -----


    @property
    def superblock(self) -> Optional[Dict[str, Any]]:
        """The superblock fields, or ``None`` if it was not read."""
        value = self.root_node()._value
        return value.get("superblock") if isinstance(value, dict) else None


    @property
    def root(self) -> Optional[pparse.Node]:
        """The root group's node, or ``None``."""
        value = self.root_node()._value
        return value.get("root") if isinstance(value, dict) else None


    def _origin(self) -> int:
        """Offset in the data that addresses count from."""
        return self.root_node().ctx().parser().geometry().origin


    def _nodes(self) -> Iterator[Tuple[str, pparse.Node]]:
        """``(path, node)`` of the root, every object and every chunk index, parents first (a loop: any depth)."""
        top = self.root_node()
        yield "", top
        stack: List[Tuple[str, Any]] = [("/", self.root)]
        while stack:
            path, node = stack.pop()
            if not isinstance(node, pparse.Node):
                continue
            yield path, node
            value = node._value
            if not isinstance(value, dict):
                continue
            if isinstance(value.get("data"), pparse.Node) and value["data"].ctx().kind == "chunks":
                yield path, value["data"]
            prefix = path.rstrip("/") + "/"
            children = [(prefix + name, item) for name, item in value.get("links", {}).items()]
            stack.extend(reversed(children))


    def walk(self) -> Iterator[Tuple[str, pparse.Node]]:
        """``(path, node)`` of every object, parents first, each once (at its first path)."""
        for path, node in self._nodes():
            if node.ctx().kind == "object":
                yield path, node


    def _by_address(self, address: int) -> Optional[pparse.Node]:
        if address not in self._index:
            self._index = {node.ctx().address: node for _, node in self.walk()}
        return self._index.get(address)


    def _loaded(self, node: Any) -> Any:
        """``node``'s value, loading it if needed; ``None`` when it cannot be loaded yet."""
        if not isinstance(node, pparse.Node):
            return None
        try:
            value = node.value
        except pparse.EndOfDataException:
            return None
        return value if isinstance(value, dict) else None


    def get(self, path: str, follow: bool = True) -> Any:
        """The object node at ``path`` (``/`` separated), or ``None``.

        Hard links to an object that has its node elsewhere resolve to that
        node. Soft links are followed inside the file when ``follow`` is set;
        otherwise a soft link is returned as ``{"soft": target}``.
        """
        parts = [part for part in path.split("/") if part]
        node: Any = self.root
        hops = 0
        position = 0
        while position < len(parts):
            value = self._loaded(node)
            if value is None or parts[position] not in value.get("links", {}):
                return None
            item = value["links"][parts[position]]
            position += 1
            if isinstance(item, pparse.Node):
                node = item
            elif "hard" in item:
                node = self._by_address(item["hard"])
            elif "soft" in item:
                if not follow:
                    return item if position == len(parts) else None
                hops += 1
                if hops > MAX_HOPS:
                    return None
                target = [part for part in item["soft"].split("/") if part]
                if item["soft"].startswith("/"):
                    node = self.root
                    parts, position = target + parts[position:], 0
                else:
                    parts = parts[: position - 1] + target + parts[position:]
                    # Walk again from the root: the path is now a different one.
                    node, position = self.root, 0
            else:
                return item if position == len(parts) else None
        return node if isinstance(node, pparse.Node) else None


    def attrs(self, path: str = "/") -> Dict[str, Any]:
        """The attributes of the object at ``path``; values left unloaded by the parser are read."""
        value = self._loaded(self.get(path))
        if value is None:
            raise KeyError(path)
        out = dict(value["attributes"])
        # Unloaded strings can be anywhere in the nested lists of a non-scalar attribute.
        work: List[Tuple[Any, Any]] = [(out, name) for name in out]
        while work:
            holder, key = work.pop()
            item = holder[key]
            if isinstance(item, pparse.Node):
                holder[key] = item.value
            elif isinstance(item, dict) and isinstance(item.get("raw"), pparse.Node):
                holder[key] = self._deferred(item)
            elif isinstance(item, list):
                holder[key] = list(item)
                work.extend((holder[key], index) for index in range(len(item)))
        return out


    def _deferred(self, item: Dict[str, Any]) -> Any:
        """The value of an attribute whose bytes the parser left unloaded (a long attribute in dense storage)."""
        dtype, shape = item["dtype"], item["shape"]
        raw = bytes(item["raw"].value)
        if shape is None:
            return None
        if meta.decodable(dtype) and not any(part["class"] == "vlen" for part in self._types(dtype)):
            flat = meta.decode(dtype, raw, meta.element_count(shape), self.root_node().ctx().parser().geometry().o)
            return meta.nest(flat, shape) if shape else flat[0]
        return {"dtype": dtype, "shape": shape, "raw": raw}


    @staticmethod
    def _types(dtype: Dict[str, Any]) -> Iterator[Dict[str, Any]]:
        """``dtype`` and the base types it is made of (enumeration, array)."""
        for _ in range(meta.MAX_TYPE_DEPTH + 1):
            yield dtype
            if "base" not in dtype:
                return
            dtype = dtype["base"]


    # ----- datasets -----


    def _ranges(self, value: Dict[str, Any]) -> Optional[List[Tuple[int, int]]]:
        data, layout = value.get("data"), value.get("layout") or {}
        if layout.get("class") == "compact" and layout.get("supported"):
            return [(self._origin() + layout["address"], layout["size"])]
        if not isinstance(data, pparse.Node):
            return []
        if data.ctx().kind == "data":
            return [(data.tell(), data.ctx().size)]
        if not data.is_complete():
            return None
        return [(chunk.tell(), chunk.ctx().size) for chunk in data._value]


    def datasets(self) -> Iterator[Dataset]:
        """Every dataset that is parsed, with where its bytes are."""
        for path, node in self.walk():
            value = node._value
            if isinstance(value, dict) and value.get("kind") == "dataset":
                layout = value["layout"].get("class") if value["layout"].get("supported") else None
                filters = [item["id"] for item in value["filters"]]
                yield Dataset(path, value["dtype"], value["shape"], layout, filters, self._ranges(value))


    def _dataset(self, path: str) -> Dict[str, Any]:
        value = self._loaded(self.get(path))
        if value is None or value.get("kind") != "dataset":
            raise KeyError(f"{path} is not a dataset")
        if value["dtype"] is None or not value["layout"].get("supported"):
            raise pparse.UnsupportedFormatException(f"{path}: the datatype or the data layout is not supported")
        return value


    def read(self, path: str, verify: bool = True) -> bytes:
        """The elements of the dataset at ``path``, in file byte order and row-major.

        Chunks are decoded (deflate, shuffle, fletcher32); parts that are not
        stored hold the fill value, or zeros. ``verify`` checks fletcher32
        checksums.

        Raises:
            KeyError: ``path`` is not a dataset.
            UnsupportedFormatException: Another filter, an unsupported layout,
                chunk data that does not decode, or more than ``max_bytes``.
        """
        value = self._dataset(path)
        size = value["dtype"]["size"]
        shape = value["shape"] or []
        count = meta.element_count(value["shape"])
        total = count * size
        if total > self.max_bytes:
            raise pparse.UnsupportedFormatException(f"{path} holds {total} bytes, more than max_bytes")
        data = value["data"]
        if isinstance(data, bytes):
            if len(data) != total:
                raise pparse.UnsupportedFormatException(f"{path} stores {len(data)} bytes, its shape needs {total}")
            return data
        fill = value["fill"]
        if data is None:
            return bytes(fill) * count if fill and len(fill) == size else bytes(total)
        if data.ctx().kind == "data":
            if data.ctx().size != total:
                raise pparse.UnsupportedFormatException(
                    f"{path} stores {data.ctx().size} bytes, its shape needs {total}"
                )
            return bytes(data.value)

        chunk_shape = value["layout"]["chunk"]
        if not chunk_shape or len(chunk_shape) != len(shape) or not all(chunk_shape):
            raise pparse.UnsupportedFormatException(f"{path}: chunk dimensions do not fit the shape")
        out = bytearray(bytes(fill) * count if fill and len(fill) == size and any(fill) else total)
        chunk_bytes = meta.element_count(chunk_shape) * size
        if chunk_bytes > self.max_bytes:
            raise pparse.UnsupportedFormatException(f"{path}: a chunk holds {chunk_bytes} bytes, more than max_bytes")
        placed = set()
        for chunk in data.value:
            offset = tuple(chunk.ctx().offset)
            # A chunk is decoded once, and only if it is on the chunk grid inside the dataset:
            # what an index lists is not trusted to be the chunks the shape needs.
            on_grid = len(offset) == len(shape) and all(
                start < dim and start % extent == 0 for start, dim, extent in zip(offset, shape, chunk_shape)
            )
            if not on_grid or offset in placed:
                continue
            placed.add(offset)
            raw = self._decode(path, chunk, value["filters"], chunk_bytes, size, verify)
            chunk.unload()
            self._place(out, raw, shape, chunk_shape, chunk.ctx().offset, size)
        return bytes(out)


    def _decode(
        self, path: str, chunk: pparse.Node, filters: List[Dict[str, Any]], chunk_bytes: int, size: int, verify: bool
    ) -> bytes:
        if chunk.ctx().size > self.max_bytes:
            raise pparse.UnsupportedFormatException(
                f"{path}: chunk at {chunk.tell()} stores {chunk.ctx().size} bytes, more than max_bytes"
            )
        raw = bytes(chunk.value)
        mask = chunk.ctx().mask
        for index in reversed(range(len(filters))):
            if mask >> index & 1:
                continue
            ident, values = filters[index]["id"], filters[index]["values"]
            if ident == meta.FILTER_FLETCHER32:
                if len(raw) < 4:
                    raise pparse.UnsupportedFormatException(f"{path}: chunk at {chunk.tell()} has no checksum")
                raw, stored = raw[:-4], int.from_bytes(raw[-4:], "little")
                if verify and meta.fletcher32(raw) != stored:
                    raise pparse.UnsupportedFormatException(f"{path}: fletcher32 mismatch in chunk at {chunk.tell()}")
            elif ident == meta.FILTER_DEFLATE:
                decoder = codec("zlib").new_decoder()
                try:
                    out = decoder.decompress(raw, chunk_bytes + 4 * len(filters) + 1)
                except Exception as error:
                    raise pparse.UnsupportedFormatException(f"{path}: chunk at {chunk.tell()}: {error}") from None
                if decoder.unconsumed_tail or not decoder.eof:
                    raise pparse.UnsupportedFormatException(
                        f"{path}: chunk at {chunk.tell()} does not inflate to its size"
                    )
                raw = out
            elif ident == meta.FILTER_SHUFFLE:
                raw = meta.unshuffle(raw, values[0] if values else size)
            else:
                name = filters[index]["name"] or "unknown"
                raise pparse.UnsupportedFormatException(f"{path}: filter {ident} ({name}) is not supported")
        if len(raw) != chunk_bytes:
            raise pparse.UnsupportedFormatException(
                f"{path}: chunk at {chunk.tell()} decodes to {len(raw)} bytes, not {chunk_bytes}"
            )
        return raw


    @staticmethod
    def _place(
        out: bytearray, raw: bytes, shape: List[int], chunk_shape: List[int], offset: List[int], size: int
    ) -> None:
        """Copy the part of a chunk that is inside the dataset into ``out``."""
        spans = [min(extent, dim - start) for extent, dim, start in zip(chunk_shape, shape, offset)]
        row = spans[-1] * size
        for index in itertools.product(*(range(span) for span in spans[:-1])):
            source = target = 0
            for i, step in enumerate(index):
                source = source * chunk_shape[i] + step
                target = target * shape[i] + offset[i] + step
            source = source * chunk_shape[-1] * size
            target = (target * shape[-1] + offset[-1]) * size
            out[target : target + row] = raw[source : source + row]


    def array(self, path: str) -> Any:
        """The dataset at ``path`` as a numpy array (integer and float types only)."""
        import numpy

        value = self._dataset(path)
        dtype = value["dtype"]
        if "name" not in dtype or value["shape"] is None:
            raise pparse.UnsupportedFormatException(f"{path}: no numpy type for datatype class {dtype['class']}")
        kind = "f" if dtype["class"] == "float" else "i" if dtype["signed"] else "u"
        return numpy.frombuffer(self.read(path), dtype=f"{dtype['order']}{kind}{dtype['size']}").reshape(value["shape"])


    # ----- what is parsed -----


    def regions(self) -> List[Tuple[int, int, str]]:
        """``(offset, length, name)`` of everything located, sorted; offsets are in the data."""
        top = self.root_node()
        if not isinstance(top._value, dict) or "superblock" not in top._value:
            return []
        origin = self._origin()
        found: List[Tuple[int, int, str]] = []
        if origin > top.tell():
            found.append((top.tell(), origin - top.tell(), "user block"))
        for _, node in self._nodes():
            ctx = node.ctx()
            found.extend((origin + address, length, name) for name, address, length in ctx.regions)
            value = node._value
            if ctx.kind == "chunks" and isinstance(value, list):
                found.extend((chunk.tell(), chunk.ctx().size, "chunk") for chunk in value)
            elif isinstance(value, dict) and isinstance(value.get("data"), pparse.Node):
                if value["data"].ctx().kind == "data":
                    found.append((value["data"].tell(), value["data"].ctx().size, "dataset data"))
        return sorted(found)


    def gaps(self) -> List[Tuple[int, int]]:
        """``(offset, length)`` of the bytes in no region, as far as the data is known."""
        top = self.root_node()
        end = top.tell()
        stop = end + (top._reader.known_length() if isinstance(top._reader, pparse.Range) else 0)
        found = []
        for offset, length, _ in self.regions():
            if offset > end:
                found.append((end, min(offset, stop) - end))
            end = max(end, offset + length)
            if end >= stop:
                break
        if end < stop:
            found.append((end, stop - end))
        return found


    def gap_regions(self) -> List[Dict[str, Any]]:
        """The gaps as unknown regions (the shape of Backlog decision-1): ``kind``, ``name``, ``offset``, ``length``, ``evidence``.

        Every gap is ``opaque``: nothing located says what it is, so nothing is
        assumed about it. It may be free space, or a structure this parser does
        not read yet. ``zero`` records what its bytes are now (``True`` all
        zero, ``False`` not, ``None`` when they could not all be read); that is
        an observation, not a reason to treat the region as empty. This reads
        the gaps' bytes, in blocks.
        """
        window = self.root_node().ctx().parser().window()
        found = []
        for offset, length in self.gaps():
            zero: Optional[bool] = True
            position = offset
            while zero and position < offset + length:
                block = window.read(position, min(1 << 16, offset + length - position))
                if not block:
                    zero = None
                    break
                zero = not any(block)
                position += len(block)
            evidence = {True: "no located structure covers it; its bytes are all zero", False: "no located structure covers it; it holds data", None: "no located structure covers it; not all of it could be read"}[zero]
            found.append({"kind": "opaque", "name": "unknown", "offset": offset, "length": length, "zero": zero, "evidence": evidence})
        return found


    def coverage(self) -> Dict[str, int]:
        """How much of the data is located.

        Returns:
            ``total`` bytes (as far as known), ``parsed`` bytes (in a located
            structure or data range) and the ``unparsed`` rest: the unknown
            regions of ``gap_regions``. An unknown region is never counted as
            parsed, whatever its bytes are.
        """
        top = self.root_node()
        total = top._reader.known_length() if isinstance(top._reader, pparse.Range) else 0
        unparsed = sum(length for _, length in self.gaps())
        return {"total": total, "parsed": total - unparsed, "unparsed": unparsed}


    def problems(self) -> List[Tuple[str, str]]:
        """``(path, text)`` of every structure that was wrong (bad address, count, signature, ...)."""
        return [(path, text) for path, node in self._nodes() for text in node.ctx().problems]


    def unsupported(self) -> List[Tuple[str, str, int, int]]:
        """``(path, what, offset, length)`` of what was found and is not parsed; a length of 0 is unknown."""
        top = self.root_node()
        if not isinstance(top._value, dict) or "superblock" not in top._value:
            return []
        origin = self._origin()
        return [
            (path, what, origin + address, length)
            for path, node in self._nodes()
            for what, address, length in node.ctx().unsupported
        ]
