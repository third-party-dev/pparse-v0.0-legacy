"""HDF5 parser states.

HDF5 structures are found by address, so a state reads at absolute offsets
instead of from its node's position. A step reads one structure, and reads all
of it before it changes anything: after ``EndOfDataException`` the step runs
again and reads the same bytes.

Every address, count and size is checked before use. A structure that is
outside the file, malformed or already read is recorded in the node's
``ctx().problems`` and not followed; the rest of the file is still parsed.
What is valid but not parsed yet is listed in ``ctx().unsupported``.

Nested groups are child nodes, queued and never loaded from a state, so depth
costs no call stack.
"""

from __future__ import annotations

from typing import Any, Dict, List, Optional, Tuple

import thirdparty.pparse.lib as pparse
from thirdparty.pparse.lazy.hdf5 import meta
from thirdparty.pparse.lib.memory import admit

# Longest link name read from a local heap.
MAX_NAME = 1 << 16
# Objects looked at in one global heap collection (an index is 16 bits).
MAX_HEAP_OBJECTS = 1 << 16
# Messages read from one object header. A version 1 header counts them in 16 bits; a
# version 2 header has no count, so a large chunk of empty messages needs a limit.
MAX_MESSAGES = 1 << 16
# Chunks of an implicit index: it has no index bytes, so only the dataspace says how many there are.
MAX_IMPLICIT_CHUNKS = 1 << 20
# Chunk nodes made in one step.
CHUNK_BATCH = 1024


class Bad(ValueError):
    """A structure that cannot be used: recorded on the node, never fatal."""


def _wait(position: int, needed: int, available: int, what: str) -> pparse.EndOfDataException:
    """The error for bytes that are not there yet.

    A node's own position never moves: structures are read at absolute
    offsets, and a resumed parse must leave the node as an uninterrupted one does.
    """
    return pparse.EndOfDataException(
        f"Not enough data to parse {what} (need {needed} bytes at offset {position}, have {available})",
        offset=position,
        needed=needed,
        available=available,
    )


def _check(ctx: pparse.NodeContext, address: Optional[int], length: int, what: str) -> int:
    """``address`` if ``length`` bytes there are inside the file, else ``Bad``."""
    if address is None:
        raise Bad(f"{what}: the address is undefined")
    limit = ctx.parser().limit()
    if length < 0 or (limit is not None and address + length > limit):
        raise Bad(f"{what} at {address} (+{length}) is outside the file")
    return address


def _read(ctx: pparse.NodeContext, address: Optional[int], length: int, what: str) -> bytes:
    """``length`` bytes at file ``address``; waits (``EndOfDataException``) while they are not there."""
    parser = ctx.parser()
    position = parser.geometry().origin + _check(ctx, address, length, what)
    admit(length, what)
    data = bytes(parser.window().data.open(position).peek(length))
    if len(data) < length:
        raise _wait(position, length, len(data), what)
    return data


def _child(node: pparse.Node, address: int, **kwargs: Any) -> pparse.Node:
    """A node at file ``address``."""
    parser = node.ctx().parser()
    reader = parser.window().data.open(parser.geometry().origin + address)
    return parser.new_node(node, reader=reader, address=address, **kwargs)


def _leaf(node: pparse.Node, address: int, size: int, kind: str, **kwargs: Any) -> pparse.Node:
    """An unloaded node over exactly ``size`` bytes at ``address``."""
    return _child(node, address, length=size, state=Hdf5ParsingBytes, kind=kind, size=size, **kwargs)


def _problem(ctx: pparse.NodeContext, error: Any) -> None:
    ctx.problems.append(str(error))


def _region(ctx: pparse.NodeContext, name: str, address: int, length: int) -> None:
    ctx.regions.append([name, address, length])


def _enter(ctx: pparse.NodeContext, address: int, what: str) -> None:
    """Claim the structure at ``address`` for this node's walk; ``Bad`` if it was read before."""
    if not ctx.parser().claim("structs", address, ctx.address, ctx.walk["epoch"]):
        raise Bad(f"{what} at {address} is referenced more than once")


def _located(ctx: pparse.NodeContext, address: Optional[int], signature: bytes, size: Any) -> int:
    """Bytes of the header at ``address``, or 0 when they cannot be told.

    The length is given only when the signature is there and the header's own
    checksum confirms it. ``size`` is the length, or a function of the first 9
    bytes that gives it.
    """
    try:
        head = _read(ctx, address, 9, "header")
        length = size(head) if callable(size) else size
        if head[:4] != signature or length < 9:
            return 0
        return length if meta.checksum_ok(_read(ctx, address, length, "header")) else 0
    except (Bad, ValueError):
        return 0


def _heap_object(ctx: pparse.NodeContext, address: int, index: int) -> Tuple[int, int]:
    """``(address, size)`` of the data of object ``index`` in the global heap collection at ``address``."""
    geo = ctx.parser().geometry()
    cache = ctx.parser().heap_cache(address)
    head = 8 + geo.n
    if "size" not in cache:
        header = _read(ctx, address, head, "global heap collection")
        if header[:4] != b"GCOL":
            raise Bad(f"no GCOL signature at {address}")
        size = meta.uint(header, 8, geo.n)
        _check(ctx, address, size, "global heap collection")
        cache.update(size=size, next=head, objects={}, count=0)
    objects = cache["objects"]
    while index not in objects and cache["next"] + head <= cache["size"] and cache["count"] < MAX_HEAP_OBJECTS:
        position = cache["next"]
        if not ctx.parser().spend_heap_walk():
            raise Bad("too many global heap objects were looked at; the rest are not read")
        entry = _read(ctx, address + position, head, "global heap object")
        ident, size = meta.uint(entry, 0, 2), meta.uint(entry, 8, geo.n)
        if ident == 0 or position + head + size > cache["size"]:
            cache["next"] = cache["size"]
            break
        objects.setdefault(ident, (address + position + head, size))
        cache["next"] = position + head + meta.pad8(size)
        cache["count"] += 1
    if index not in objects:
        raise Bad(f"global heap collection at {address} has no object {index}")
    if not any(region[1] == address and region[0] == "global heap collection" for region in ctx.regions):
        _region(ctx, "global heap collection", address, cache["size"])
    return objects[index]


def _heap_name(ctx: pparse.NodeContext, offset: int) -> str:
    """The NUL-terminated name at ``offset`` of this group's local heap."""
    start, size = ctx.walk["heap"]
    if offset >= size:
        raise Bad(f"name offset {offset} is outside the local heap")
    most = min(size - offset, MAX_NAME)
    window = min(most, 256)
    while True:
        data = _read(ctx, start + offset, window, "link name")
        end = data.find(b"\x00")
        if end >= 0:
            return meta.text(data[:end])
        if window >= most:
            raise Bad(f"link name at heap offset {offset} is not terminated")
        window = min(most, window * 4)


class Hdf5ParsingState(pparse.State):
    """Base class of HDF5 parser states."""


class Hdf5ParsingComplete(Hdf5ParsingState, pparse.CompleteState):
    """Terminal state: the node is complete."""


def _done(ctx: pparse.NodeContext) -> int:
    ctx._next_state(Hdf5ParsingComplete)
    return pparse.ASCEND


class Hdf5ParsingSuperblock(Hdf5ParsingState):
    """Root: find the signature, read the superblock, queue the root object."""


    def parse_data(self, node: pparse.Node) -> int:
        ctx = node.ctx()
        parser = ctx.parser()
        window = parser.window()
        found = None
        for offset in meta.signature_offsets(meta.MAX_SIGNATURE_OFFSET + 1):
            position = window.start + offset
            data = window.read(position, len(meta.SIGNATURE))
            if data == meta.SIGNATURE:
                found = offset
                break
            if len(data) < len(meta.SIGNATURE):
                # The end of a file that may still grow: wait if a signature can still appear here.
                starts = meta.SIGNATURE.startswith(data) and bool(data or not offset)
                if window.ends_at(position + len(data)) and not starts:
                    break
                raise _wait(position, len(meta.SIGNATURE), len(data), "HDF5 signature")
        if found is None:
            raise pparse.UnsupportedFormatException("no HDF5 signature", offset=window.start)

        needed = 16
        while True:
            data = window.read(window.start + found, needed)
            if len(data) < needed:
                raise _wait(window.start + found, needed, len(data), "HDF5 superblock")
            try:
                fields = meta.superblock(data)
                break
            except meta.Short as short:
                needed = short.needed
            except ValueError as error:
                raise pparse.UnsupportedFormatException(str(error), offset=window.start + found) from None

        fields["offset"] = found
        node._value = {"superblock": fields, "root": None}
        parser.set_superblock(fields)
        ctx.walk = {"epoch": parser.next_epoch()}
        ctx.address = -1
        _region(ctx, "superblock", 0, fields["length"])
        if fields.get("checksum_ok") is False:
            _problem(ctx, "superblock checksum does not match")
        for name, what in (("extension_address", "superblock extension"), ("driver_address", "driver information")):
            if fields.get(name) is not None:
                ctx.unsupported.append([what, fields[name], 0])
        try:
            root = _check(ctx, fields["root_address"], 4, "root object header")
            parser.claim("objects", root, ctx.address, ctx.walk["epoch"])
            node._value["root"] = _child(node, root, state=Hdf5ParsingObject, queue=True, kind="object")
        except Bad as error:
            _problem(ctx, error)
        return _done(ctx)


class Hdf5ParsingObject(Hdf5ParsingState):
    """Object header prefix, version 1 or 2 (``OHDR``)."""


    def parse_data(self, node: pparse.Node) -> int:
        ctx = node.ctx()
        parser = ctx.parser()
        address = ctx.address
        value: Dict[str, Any] = {"kind": "unknown", "address": address, "attributes": {}, "messages": []}
        try:
            start = _read(ctx, address, 4, "object header")
            if start == b"OHDR":
                head = _read(ctx, address, 6, "object header")
                if head[4] != 2:
                    raise Bad(f"object header version {head[4]} at {address} is not known")
                flags = head[5]
                position = 6 + (16 if flags & 0x20 else 0) + (4 if flags & 0x10 else 0)
                width = 1 << (flags & 3)
                head = _read(ctx, address, position + width, "object header")
                first = position + width
                length = first + meta.uint(head, position, width) + 4
                _check(ctx, address, length, "object header")
                # The whole first chunk, for its checksum.
                block = _read(ctx, address, length, "object header")
                if flags & 0x20:
                    value["times"] = [meta.uint(head, 6 + 4 * i, 4) for i in range(4)]
                node._value = value
                node.set_length(length)
                ctx.walk = {
                    "epoch": parser.next_epoch(),
                    "version": 2,
                    "order": bool(flags & 4),
                    "left": 0,
                    "position": address + first,
                    "end": address + length - 4,
                    "blocks": [],
                }
                _region(ctx, "object header", address, length)
                if not meta.checksum_ok(block):
                    _problem(ctx, f"object header checksum at {address} does not match")
                ctx._next_state(Hdf5ParsingMessages)
                return pparse.AGAIN
            head = _read(ctx, address, 16, "object header")
            if head[0] != 1:
                raise Bad(f"object header version {head[0]} at {address} is not known")
            count, size = meta.uint(head, 2, 2), meta.uint(head, 8, 4)
            _check(ctx, address, 16 + size, "object header")
        except Bad as error:
            node._value = value
            ctx.walk = {"epoch": parser.next_epoch()}
            _problem(ctx, error)
            return _done(ctx)

        node._value = value
        node.set_length(16 + size)
        ctx.walk = {
            "epoch": parser.next_epoch(),
            "left": count,
            "position": address + 16,
            "end": address + 16 + size,
            "blocks": [],
        }
        _region(ctx, "object header", address, 16 + size)
        ctx._next_state(Hdf5ParsingMessages)
        return pparse.AGAIN


class Hdf5ParsingMessages(Hdf5ParsingState):
    """Object header messages, one per step, through the continuation blocks."""


    def parse_data(self, node: pparse.Node) -> int:
        ctx = node.ctx()
        walk = ctx.walk
        # A version 1 header counts its messages; a version 2 header is read to the end of its chunks.
        new = walk.get("version") == 2
        prefix = (6 if walk["order"] else 4) if new else 8
        if not new and walk["left"] <= 0:
            ctx._next_state(Hdf5ParsingObjectKind)
            return pparse.AGAIN
        position = walk["position"]
        if position + prefix > walk["end"]:
            if not walk["blocks"]:
                if new:
                    ctx._next_state(Hdf5ParsingObjectKind)
                    return pparse.AGAIN
                _problem(ctx, f"object header ends with {walk['left']} messages missing")
                walk["left"] = 0
                return pparse.AGAIN
            walk["position"], walk["end"] = walk["blocks"][0]
            walk["blocks"] = walk["blocks"][1:]
            return pparse.AGAIN
        if len(node._value["messages"]) >= MAX_MESSAGES:
            _problem(ctx, f"object header has more than {MAX_MESSAGES} messages; the rest are not read")
            walk["left"], walk["blocks"], walk["position"] = 0, [], walk["end"]
            return pparse.AGAIN

        head = _read(ctx, position, prefix, "object header message")
        if new:
            kind, size, flags = head[0], meta.uint(head, 1, 2), head[3]
        else:
            kind, size, flags = meta.uint(head, 0, 2), meta.uint(head, 2, 2), head[4]
        start = position + prefix
        if start + size > walk["end"]:
            _problem(ctx, f"message at {position} runs past its header block")
            walk["position"] = walk["end"]
            return pparse.AGAIN
        body = _read(ctx, start, size, "object header message")
        name = meta.MESSAGE_NAMES.get(kind, f"type {kind:#x}")
        try:
            if flags & 2 and kind != meta.MSG_NIL:
                ctx.unsupported.append([f"shared {name} message", start, size])
            else:
                self._message(node, kind, body, start)
        except Bad as error:
            _problem(ctx, error)
        except (ValueError, IndexError, meta.Short) as error:
            _problem(ctx, f"{name} message at {start}: {error}")
        node._value["messages"].append([kind, flags, start, size])
        walk["left"] -= 1
        walk["position"] = start + size
        return pparse.AGAIN


    def _message(self, node: pparse.Node, kind: int, body: bytes, address: int) -> None:
        """Use one message. Everything is read and decoded before the node is changed."""
        ctx = node.ctx()
        walk, value = ctx.walk, node._value
        geo = ctx.parser().geometry()
        if kind == meta.MSG_DATASPACE:
            space = meta.dataspace(body, geo.n)
            value["shape"], value["maxshape"] = space["shape"], space["maxshape"]
            walk["space"] = True
        elif kind == meta.MSG_DATATYPE:
            value["dtype"] = meta.datatype(body)[0]
        elif kind in (meta.MSG_FILL, meta.MSG_FILL_OLD):
            fill = meta.fill_value(body, kind == meta.MSG_FILL_OLD)
            if kind == meta.MSG_FILL or "fill" not in value:
                value["fill"] = fill
        elif kind == meta.MSG_LAYOUT:
            layout = meta.layout(body, geo.o, geo.n)
            data = None
            if layout.get("class") == "compact":
                start = layout.pop("data_offset")
                layout["address"] = address + start
                data = body[start : start + layout["size"]]
            value["layout"] = layout
            walk["layout"] = [address, len(body)]
            if data is not None:
                value["data"] = data
        elif kind == meta.MSG_FILTERS:
            value["filters"] = meta.filter_pipeline(body)
        elif kind == meta.MSG_ATTRIBUTE:
            self._attribute(node, body, address)
        elif kind == meta.MSG_CONTINUATION:
            start, length = meta.address(body, 0, geo.o), meta.uint(body, geo.o, geo.n)
            _check(ctx, start, length, "object header continuation")
            block = [start, start + length]
            good = True
            if walk.get("version") == 2:
                # An OCHK block: signature, messages, checksum.
                if length < 8:
                    raise Bad(f"object header continuation at {start} is too short")
                data = _read(ctx, start, length, "object header continuation")
                if data[:4] != b"OCHK":
                    raise Bad(f"no OCHK signature at {start}")
                good = meta.checksum_ok(data)
                block = [start + 4, start + length - 4]
            _enter(ctx, start, "object header continuation")
            walk["blocks"] = walk["blocks"] + [block]
            _region(ctx, "object header continuation", start, length)
            if not good:
                _problem(ctx, f"object header continuation checksum at {start} does not match")
        elif kind == meta.MSG_SYMBOL_TABLE:
            walk["symbols"] = [meta.address(body, 0, geo.o), meta.address(body, geo.o, geo.o)]
        elif kind == meta.MSG_LINK:
            self._link(node, body, address)
        elif kind in (meta.MSG_LINK_INFO, meta.MSG_ATTRIBUTE_INFO):
            links = kind == meta.MSG_LINK_INFO
            info = meta.storage_info(body, geo.o, 8 if links else 2)
            found = self._dense(ctx, "dense link storage" if links else "dense attribute storage", info, address, len(body))
            # Nothing is read past this point.
            ctx.unsupported.extend(found)
            if links:
                walk["links"] = True
        elif kind == meta.MSG_EXTERNAL_FILES:
            ctx.unsupported.append([f"{meta.MESSAGE_NAMES[kind]} message", address, len(body)])


    def _link(self, node: pparse.Node, body: bytes, address: int) -> None:
        """A Link message: one link of a new-style group (compact storage)."""
        ctx = node.ctx()
        parser = ctx.parser()
        link = meta.link(body, parser.geometry().o)
        if link.name in node._value.get("links", {}):
            raise Bad(f"link {link.name!r} is repeated")
        if link.kind == "hard":
            _check(ctx, link.target, 4, f"object header of {link.name!r}")
        links = node._value.setdefault("links", {})
        ctx.walk["links"] = True
        if link.kind in ("soft", "external"):
            links[link.name] = {link.kind: link.target}
        elif link.kind != "hard":
            links[link.name] = {"type": link.kind}
            ctx.unsupported.append([f"link of type {link.kind}", address, len(body)])
        elif parser.claim("objects", link.target, ctx.address, ctx.walk["epoch"]):
            links[link.name] = _child(node, link.target, state=Hdf5ParsingObject, queue=True, kind="object")
        else:
            links[link.name] = {"hard": link.target}


    def _dense(self, ctx: pparse.NodeContext, what: str, info: Dict[str, Any], address: int, size: int) -> List[List[Any]]:
        """What to report for dense storage (a fractal heap and version 2 B-trees), which is not read.

        Nothing when the storage is compact (no heap). Else the message and the
        header of each structure it names; a header's length is 0 when its
        signature or checksum does not confirm it.
        """
        if info["heap"] is None:
            return []
        geo = ctx.parser().geometry()
        found = [[what, address, size]]
        length = _located(ctx, info["heap"], b"FRHP", lambda head: meta.fractal_heap_header_size(head, geo.o, geo.n))
        found.append([f"{what}: fractal heap header", info["heap"], length])
        for name in ("name_tree", "order_tree"):
            if info[name] is not None:
                length = _located(ctx, info[name], b"BTHD", meta.btree2_header_size(geo.o, geo.n))
                found.append([f"{what}: version 2 B-tree header", info[name], length])
        return found


    def _attribute(self, node: pparse.Node, body: bytes, address: int) -> None:
        ctx = node.ctx()
        parser = ctx.parser()
        geo = parser.geometry()
        attribute = meta.attribute(body, geo.n)
        if attribute.name in node._value["attributes"]:
            raise Bad(f"attribute {attribute.name!r} is repeated")
        dtype, shape = attribute.dtype, attribute.space["shape"]
        count = meta.element_count(shape)
        start = attribute.data_offset
        length = count * dtype["size"]
        if start + length > len(body):
            raise ValueError("attribute data runs past its message")
        data = body[start : start + length]

        result: Any
        deferred: List[Tuple[int, int, int]] = []  # (index in flat, address, length)
        if shape is None:
            result = None
        elif not meta.decodable(dtype):
            result = {"dtype": dtype, "shape": shape, "raw": data}
        else:
            flat = meta.decode(dtype, data, count, geo.o)
            if not shape and len(flat) != 1:
                raise ValueError("scalar attribute without a value")
            for i, item in enumerate(flat):
                if isinstance(item, meta.Vlen):
                    flat[i] = ""
                    if item.length:
                        where, size = _heap_object(ctx, item.address, item.index)
                        if item.length > size:
                            raise Bad(f"variable-length string of {item.length} bytes in a heap object of {size}")
                        if item.length > parser.defer_bytes:
                            deferred.append((i, where, item.length))
                        else:
                            flat[i] = meta.string(_read(ctx, where, item.length, "string"), dtype.get("padding"))
            # Nothing is read past this point.
            for i, where, size in deferred:
                flat[i] = _leaf(node, where, size, "value", text=True)
            result = meta.nest(flat, shape) if shape else flat[0]
        node._value["attributes"][attribute.name] = result


class Hdf5ParsingObjectKind(Hdf5ParsingState):
    """All messages are read: decide what the object is, and set up its data or links."""


    def parse_data(self, node: pparse.Node) -> int:
        ctx = node.ctx()
        walk, value = ctx.walk, node._value
        if "symbols" in walk or "links" in walk:
            value["kind"] = "group"
            value.setdefault("links", {})
            if "symbols" in walk:
                ctx._next_state(Hdf5ParsingGroupHeap)
                return pparse.AGAIN
            return _done(ctx)
        if "layout" not in value and not ("dtype" in value and "space" in walk):
            if "dtype" in value:
                value["kind"] = "datatype"
            return _done(ctx)

        value["kind"] = "dataset"
        for name, default in (("shape", None), ("maxshape", None), ("dtype", None), ("filters", []), ("fill", None)):
            value.setdefault(name, default)
        layout = value.setdefault("layout", {"supported": False})
        value.setdefault("data", None)
        cls = layout.get("class")
        index = layout.get("index")
        try:
            if layout["supported"] and cls == "chunked" and layout.get("flags", 0) & 1 and value["filters"]:
                # Edge chunks are then stored unfiltered; no sample of it, so it is not read.
                layout["supported"] = False
            if not layout["supported"]:
                where = walk.get("layout")
                if where:
                    what = f"data layout version {layout['version']}"
                    if cls == "chunked" and index is not None:
                        what += f" (chunked, {index} index)"
                    elif cls is not None:
                        what += f" ({cls})"
                    found = [[what, where[0], where[1]]]
                    signature = meta.INDEX_HEADERS.get(index)
                    if signature and layout.get("address") is not None:
                        geo = ctx.parser().geometry()
                        size = (
                            meta.btree2_header_size(geo.o, geo.n)
                            if signature == b"BTHD"
                            else meta.extensible_array_header_size(geo.o, geo.n)
                        )
                        length = _located(ctx, layout["address"], signature, size)
                        found.append([f"{index} chunk index header", layout["address"], length])
                    # Nothing is read past this point.
                    for item in found:
                        if item not in ctx.unsupported:
                            ctx.unsupported.append(item)
            elif cls == "contiguous" and layout["address"] is not None:
                _check(ctx, layout["address"], layout["size"], "dataset data")
                size = layout["size"]
                if value["dtype"] is not None and "space" in walk:
                    size = meta.element_count(value["shape"]) * value["dtype"]["size"]
                if size != layout["size"]:
                    _problem(ctx, f"layout size {layout['size']} is not the {size} bytes of the shape and datatype")
                value["data"] = _leaf(node, layout["address"], layout["size"], "data")
            elif cls == "chunked" and layout["address"] is not None and index != "btree_v1":
                chunk = layout["chunk"]
                shape = value["shape"]
                if shape is None or len(shape) != len(chunk) or not all(chunk) or not layout["element_size"]:
                    raise Bad("chunk dimensions do not fit the dataspace")
                # The index covers the largest size the dataset may have.
                most = value["maxshape"] or shape
                grid = [-(-(dim if top is None else top) // extent) for dim, top, extent in zip(shape, most, chunk)]
                about = {
                    "index": index,
                    "chunk": chunk,
                    "grid": grid,
                    "bytes": meta.element_count(chunk) * layout["element_size"],
                }
                if "filtered_size" in layout:
                    about.update(size=layout["filtered_size"], mask=layout["filter_mask"])
                _check(ctx, layout["address"], 1, "chunk index")
                self._own_index(ctx, layout["address"])
                value["data"] = _child(
                    node,
                    layout["address"],
                    value=[],
                    state=Hdf5ParsingChunkIndex,
                    queue=True,
                    kind="chunks",
                    walk=about,
                )
            elif cls == "chunked" and layout["address"] is not None:
                _check(ctx, layout["address"], 8, "chunk B-tree")
                self._own_index(ctx, layout["address"])
                value["data"] = _child(
                    node,
                    layout["address"],
                    value=[],
                    state=Hdf5ParsingChunkTree,
                    queue=True,
                    kind="chunks",
                    walk={"rank": len(layout["chunk"]) + 1},
                )
        except Bad as error:
            _problem(ctx, error)
        return _done(ctx)


    @staticmethod
    def _own_index(ctx: pparse.NodeContext, address: int) -> None:
        """Claim the chunk index at ``address`` for this dataset: an index is walked for one dataset only."""
        if not ctx.parser().claim("indexes", address, ctx.address, ctx.walk["epoch"]):
            raise Bad(f"chunk index at {address} belongs to another dataset")


class Hdf5ParsingGroupHeap(Hdf5ParsingState):
    """Old-style group: the local heap header, which says where the link names are."""


    def parse_data(self, node: pparse.Node) -> int:
        ctx = node.ctx()
        geo = ctx.parser().geometry()
        tree, heap = ctx.walk["symbols"]
        try:
            size = 8 + 2 * geo.n + geo.o
            head = _read(ctx, heap, size, "local heap")
            if head[:4] != b"HEAP":
                raise Bad(f"no HEAP signature at {heap}")
            length, start = meta.uint(head, 8, geo.n), meta.address(head, 8 + 2 * geo.n, geo.o)
            _check(ctx, start, length, "local heap data")
            _check(ctx, tree, 8, "group B-tree")
        except Bad as error:
            _problem(ctx, error)
            return _done(ctx)
        ctx.walk["heap"] = [start, length]
        _region(ctx, "local heap", heap, size)
        _region(ctx, "local heap data", start, length)
        ctx.work = [["tree", tree, -1]]
        ctx._next_state(Hdf5ParsingGroupTree)
        return pparse.AGAIN


class Hdf5ParsingGroupTree(Hdf5ParsingState):
    """Old-style group: one B-tree node or symbol table node per step."""


    def parse_data(self, node: pparse.Node) -> int:
        ctx = node.ctx()
        if not ctx.work:
            return _done(ctx)
        kind, address, above = ctx.work[-1]
        try:
            if kind == "tree":
                self._tree(ctx, address, above)
            else:
                self._symbols(node, address)
        except Bad as error:
            _problem(ctx, error)
            ctx.work.pop()
        except (ValueError, IndexError, meta.Short) as error:
            _problem(ctx, f"group structure at {address}: {error}")
            ctx.work.pop()
        return pparse.AGAIN


    def _tree(self, ctx: pparse.NodeContext, address: int, above: int) -> None:
        geo = ctx.parser().geometry()
        header = meta.tree_header(_read(ctx, address, 8, "group B-tree node"))
        if header.type != 0:
            raise Bad(f"B-tree node at {address} is not a group node")
        if above >= 0 and header.level >= above:
            raise Bad(f"B-tree node at {address} is not below its parent")
        if header.used > 2 * geo.internal_k:
            raise Bad(f"B-tree node at {address} has {header.used} entries, more than 2K")
        first = 8 + 2 * geo.o + geo.n
        used = first + header.used * (geo.n + geo.o)
        data = _read(ctx, address, used - geo.n if header.used else first, "group B-tree node")
        children = [meta.address(data, first + i * (geo.n + geo.o), geo.o) for i in range(header.used)]
        _enter(ctx, address, "B-tree node")
        size = meta.tree_node_size(geo.internal_k, geo.n, geo.o)
        limit = ctx.parser().limit()
        _region(ctx, "group B-tree node", address, size if limit is None or address + size <= limit else used)
        ctx.work.pop()
        kind = "tree" if header.level else "symbols"
        ctx.work.extend([kind, child, header.level] for child in reversed(children))


    def _symbols(self, node: pparse.Node, address: int) -> None:
        ctx = node.ctx()
        parser = ctx.parser()
        geo = parser.geometry()
        entry = meta.symbol_entry_size(geo.o)
        head = _read(ctx, address, 8, "symbol table node")
        if head[:4] != b"SNOD":
            raise Bad(f"no SNOD signature at {address}")
        count = meta.uint(head, 6, 2)
        if count > 2 * geo.leaf_k:
            raise Bad(f"symbol table node at {address} has {count} entries, more than 2K")
        data = _read(ctx, address + 8, count * entry, "symbol table node")
        found: List[Tuple[str, Any]] = []
        for item in meta.symbol_entries(data, count, geo.o):
            try:
                name = _heap_name(ctx, item.name_offset)
                if item.cache_type == 2:
                    found.append((name, {"soft": _heap_name(ctx, meta.uint(item.scratch, 0, 4))}))
                else:
                    found.append((name, _check(ctx, item.address, 4, f"object header of {name!r}")))
            except Bad as error:
                found.append(("", error))
        # Nothing is read past this point.
        _enter(ctx, address, "symbol table node")
        size = 8 + 2 * geo.leaf_k * entry
        limit = parser.limit()
        _region(ctx, "symbol table node", address, size if limit is None or address + size <= limit else 8 + count * entry)
        ctx.work.pop()
        links = node._value["links"]
        for name, target in found:
            if isinstance(target, Bad):
                _problem(ctx, target)
            elif name in links:
                _problem(ctx, f"link {name!r} is repeated")
            elif isinstance(target, dict):
                links[name] = target
            elif parser.claim("objects", target, ctx.address, ctx.walk["epoch"]):
                links[name] = _child(node, target, state=Hdf5ParsingObject, queue=True, kind="object")
            else:
                links[name] = {"hard": target}


class Hdf5ParsingChunkTree(Hdf5ParsingState):
    """Chunk index (version 1 B-tree): one node per step; the value is the list of chunk nodes."""


    def parse_data(self, node: pparse.Node) -> int:
        ctx = node.ctx()
        if "epoch" not in ctx.walk:
            ctx.walk = dict(ctx.walk, epoch=ctx.parser().next_epoch())
            ctx.work = [[ctx.address, -1]]
        if not ctx.work:
            return _done(ctx)
        address, above = ctx.work[-1]
        try:
            self._tree(node, address, above)
        except Bad as error:
            _problem(ctx, error)
            ctx.work.pop()
        except (ValueError, IndexError, meta.Short) as error:
            _problem(ctx, f"chunk B-tree node at {address}: {error}")
            ctx.work.pop()
        return pparse.AGAIN


    def _tree(self, node: pparse.Node, address: int, above: int) -> None:
        ctx = node.ctx()
        geo = ctx.parser().geometry()
        rank = ctx.walk["rank"]
        header = meta.tree_header(_read(ctx, address, 8, "chunk B-tree node"))
        if header.type != 1:
            raise Bad(f"B-tree node at {address} is not a chunk node")
        if above >= 0 and header.level >= above:
            raise Bad(f"B-tree node at {address} is not below its parent")
        if header.used > 2 * geo.chunk_k:
            raise Bad(f"B-tree node at {address} has {header.used} entries, more than 2K")
        key = 8 + 8 * rank
        first = 8 + 2 * geo.o
        used = first + header.used * (key + geo.o) + key
        data = _read(ctx, address, used - key if header.used else first, "chunk B-tree node")
        entries = []
        for position in range(first, first + header.used * (key + geo.o), key + geo.o):
            entries.append(
                (
                    meta.uint(data, position, 4),
                    meta.uint(data, position + 4, 4),
                    [meta.uint(data, position + 8 + 8 * i, 8) for i in range(rank - 1)],
                    meta.address(data, position + key, geo.o),
                )
            )
        _enter(ctx, address, "B-tree node")
        size = meta.tree_node_size(geo.chunk_k, key, geo.o)
        limit = ctx.parser().limit()
        _region(ctx, "chunk B-tree node", address, size if limit is None or address + size <= limit else used)
        ctx.work.pop()
        if header.level:
            ctx.work.extend([child, header.level] for _, _, _, child in reversed(entries))
            return
        for size, mask, offset, child in entries:
            try:
                _check(ctx, child, size, "chunk")
            except Bad as error:
                _problem(ctx, error)
                continue
            node._value.append(_leaf(node, child, size, "chunk", offset=offset, mask=mask))


class Hdf5ParsingChunkIndex(Hdf5ParsingState):
    """Chunk index of Data Layout version 4 and 5: single chunk, implicit or fixed array.

    The value is the list of chunk nodes, as for the version 1 B-tree. A step
    reads one structure (the array header, a data block or page, a batch of
    entries) and makes at most ``CHUNK_BATCH`` chunk nodes.
    """


    def parse_data(self, node: pparse.Node) -> int:
        ctx = node.ctx()
        if "epoch" not in ctx.walk:
            ctx.walk = dict(ctx.walk, epoch=ctx.parser().next_epoch(), step="start", done=0)
        step = getattr(self, "_" + str(ctx.walk["index"]), None)
        try:
            if step is None:
                raise Bad(f"chunk index {ctx.walk['index']!r} is not read")
            return step(node)
        except Bad as error:
            _problem(ctx, error)
        except (ValueError, IndexError, meta.Short) as error:
            _problem(ctx, f"chunk index at {ctx.address}: {error}")
        return _done(ctx)


    @staticmethod
    def _offset(walk: Dict[str, Any], number: int) -> Optional[List[int]]:
        """Position, in elements, of chunk ``number`` of the grid (row-major); ``None`` past the grid."""
        grid, chunk = walk["grid"], walk["chunk"]
        if number >= meta.element_count(grid):
            return None
        offset = [0] * len(grid)
        for i in reversed(range(len(grid))):
            number, step = divmod(number, grid[i])
            offset[i] = step * chunk[i]
        return offset


    def _single(self, node: pparse.Node) -> int:
        ctx = node.ctx()
        walk = ctx.walk
        size = walk.get("size", walk["bytes"])
        _check(ctx, ctx.address, size, "chunk")
        node._value.append(
            _leaf(node, ctx.address, size, "chunk", offset=[0] * len(walk["chunk"]), mask=walk.get("mask", 0))
        )
        return _done(ctx)


    def _implicit(self, node: pparse.Node) -> int:
        ctx = node.ctx()
        walk = ctx.walk
        count, size = meta.element_count(walk["grid"]), walk["bytes"]
        if walk["step"] == "start":
            if count > MAX_IMPLICIT_CHUNKS:
                raise Bad(f"implicit chunk index of {count} chunks, more than {MAX_IMPLICIT_CHUNKS}")
            _check(ctx, ctx.address, count * size, "implicit chunks")
            if not ctx.parser().spend_implicit(ctx.address, count):
                raise Bad("too many chunks in implicit chunk indexes; this one is not read")
            walk["step"] = "chunks"
        first = walk["done"]
        last = min(count, first + CHUNK_BATCH)
        for number in range(first, last):
            node._value.append(
                _leaf(node, ctx.address + number * size, size, "chunk", offset=self._offset(walk, number), mask=0)
            )
        walk["done"] = last
        return pparse.AGAIN if last < count else _done(ctx)


    def _fixed_array(self, node: pparse.Node) -> int:
        ctx = node.ctx()
        walk = ctx.walk
        geo = ctx.parser().geometry()
        prefix = 6 + geo.o  # signature, version, client, header address
        if walk["step"] == "start":
            size = meta.fixed_array_header_size(geo.o, geo.n)
            header = meta.fixed_array_header(_read(ctx, ctx.address, size, "fixed array header"), geo.o, geo.n)
            page = 1 << header.page_bits
            pages = -(-header.count // page) if header.count > page else 0
            bitmap = -(-pages // 8)
            if header.data_address is not None:
                # Entries are never fewer bytes than this, so the count is bounded by the file.
                total = prefix + header.count * header.entry_size + 4 + (bitmap + 4 * pages if pages else 0)
                _check(ctx, header.data_address, total, "fixed array data block")
            _enter(ctx, ctx.address, "fixed array header")
            _region(ctx, "fixed array header", ctx.address, size)
            if not header.checksum_ok:
                _problem(ctx, f"fixed array header checksum at {ctx.address} does not match")
            if header.count != meta.element_count(walk["grid"]):
                _problem(ctx, f"fixed array of {header.count} entries for {meta.element_count(walk['grid'])} chunks")
            walk.update(
                step="block",
                client=header.client,
                entry=header.entry_size,
                count=header.count,
                block=header.data_address,
                page=page,
                pages=pages,
                bitmap=bitmap,
                number=0,
            )
            if header.data_address is None or not header.count:
                return _done(ctx)
            return pparse.AGAIN

        block, entry, count = walk["block"], walk["entry"], walk["count"]
        if walk["step"] == "block":
            # The data block: with its entries, or (paged) with the bitmap of the pages that are written.
            size = prefix + walk["bitmap"] + 4 if walk["pages"] else prefix + count * entry + 4
            data = _read(ctx, block, size, "fixed array data block")
            if data[:4] != b"FADB":
                raise Bad(f"no FADB signature at {block}")
            _enter(ctx, block, "fixed array data block")
            _region(ctx, "fixed array data block", block, size)
            if not meta.checksum_ok(data):
                _problem(ctx, f"fixed array data block checksum at {block} does not match")
            if walk["pages"]:
                walk.update(step="page")
            else:
                walk.update(step="entries", at=block + prefix, done=0, until=count)
            return pparse.AGAIN

        if walk["step"] == "page":
            number = walk["number"]
            if number >= walk["pages"]:
                return _done(ctx)
            # Bit ``number`` of the bitmap, most significant bit first: set when the page is written.
            flag = _read(ctx, block + prefix + number // 8, 1, "fixed array page bitmap")[0]
            first = number * walk["page"]
            here = min(walk["page"], count - first)
            # Every page but the last has room for a whole page of entries, written or not.
            at = block + prefix + walk["bitmap"] + 4 + number * (walk["page"] * entry + 4)
            if not flag & (0x80 >> (number % 8)):
                walk["number"] = number + 1
                return pparse.AGAIN
            data = _read(ctx, at, here * entry + 4, "fixed array page")
            _region(ctx, "fixed array page", at, here * entry + 4)
            if not meta.checksum_ok(data):
                _problem(ctx, f"fixed array page checksum at {at} does not match")
            walk.update(step="entries", at=at, done=first, until=first + here, number=number + 1)
            return pparse.AGAIN

        # A batch of entries. ``at`` is where the entries of this block or page start; ``done`` counts from the array's start.
        first, until = walk["done"], walk["until"]
        last = min(until, first + CHUNK_BATCH)
        start = first - (walk["number"] - 1) * walk["page"] if walk["pages"] else first
        data = _read(ctx, walk["at"] + start * entry, (last - first) * entry, "fixed array entries")
        for i in range(last - first):
            position = i * entry
            where = meta.address(data, position, geo.o)
            offset = self._offset(walk, first + i)
            if where is None or offset is None:
                continue  # a chunk that is not stored, or an entry past the chunk grid
            size, mask = walk["bytes"], 0
            if walk["client"]:
                size = meta.uint(data, position + geo.o, entry - geo.o - 4)
                mask = meta.uint(data, position + entry - 4, 4)
            try:
                _check(ctx, where, size, "chunk")
            except Bad as error:
                _problem(ctx, error)
                continue
            node._value.append(_leaf(node, where, size, "chunk", offset=offset, mask=mask))
        walk["done"] = last
        if last < until:
            return pparse.AGAIN
        if walk["pages"]:
            walk["step"] = "page"
            return pparse.AGAIN
        return _done(ctx)


class Hdf5ParsingBytes(Hdf5ParsingState):
    """Leaf over the bytes of a chunk, a contiguous dataset or a long attribute string."""


    def parse_data(self, node: pparse.Node) -> int:
        ctx = node.ctx()
        data = bytes(ctx.read_exact(ctx.size, "HDF5 data")) if ctx.size else b""
        node._value = meta.string(data, "nullterm") if ctx.text else data
        return _done(ctx)
