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

from bisect import bisect_right
from typing import Any, Callable, Dict, List, Optional, Tuple

import thirdparty.pparse.lib as pparse
from thirdparty.pparse.lazy.hdf5 import meta
from thirdparty.pparse.lib.memory import admit

# No file offset is larger: positions are signed 64-bit numbers, and the data may start past offset 0.
MAX_OFFSET = (1 << 62) - 1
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
# Region names of the structures of dense storage and of the newer chunk indexes (each is entered once).
HEAP_HEADER = "fractal heap header"
HEAP_DIRECT = "fractal heap direct block"
HEAP_INDIRECT = "fractal heap indirect block"
TREE2_HEADER = "version 2 B-tree header"
TREE2_NODE = "version 2 B-tree node"
ARRAY_HEADER = "extensible array header"
ARRAY_INDEX = "extensible array index block"
ARRAY_SUPER = "extensible array super block"
ARRAY_DATA = "extensible array data block"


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
    # The end-of-file address may be missing, or damaged: an offset that no file has is still not one.
    if length < 0 or address + length > (MAX_OFFSET if limit is None else min(limit, MAX_OFFSET)):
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


def _tree2_open(ctx: pparse.NodeContext, address: Optional[int], types: Tuple[int, ...], what: str) -> Dict[str, Any]:
    """Read the header of the version 2 B-tree at ``address`` and put its root node on ``ctx.work``.

    Returns the state of the walk: record type and size, node size, the level
    table of ``meta.btree2_levels``, the header's record total and the records
    ``seen`` so far. Everything is read before anything is changed.
    """
    geo = ctx.parser().geometry()
    size = meta.btree2_header_size(geo.o, geo.n)
    header = meta.btree2_header(_read(ctx, address, size, what), geo.o, geo.n)
    if header.type not in types:
        raise Bad(f"{what} at {address} has records of type {header.type}")
    levels = meta.btree2_levels(header.node_size, header.record_size, header.depth, geo.o)
    assert address is not None
    _enter(ctx, address, what)
    _region(ctx, TREE2_HEADER, address, size)
    if not header.checksum_ok:
        _problem(ctx, f"{what} checksum at {address} does not match")
    if header.root is not None:
        ctx.work.append(["node", header.root, header.root_records, header.depth, 0])
    return {
        "type": header.type,
        "node": header.node_size,
        "record": header.record_size,
        "levels": levels,
        "total": header.total,
        "seen": 0,
    }


def _tree2_batch(ctx: pparse.NodeContext, tree: Dict[str, Any], most: int) -> Tuple[List[bytes], int, Callable[[], None]]:
    """The next records (at most ``most``) of the node on top of ``ctx.work``.

    Returns the records, the address of the first of them, and ``commit``.
    Nothing is changed until the caller, having read all it needs for these
    records, calls ``commit``: the node is then claimed (``Bad`` when it was
    read before), and, once all its records were handed out, replaced on the
    stack by its children.
    """
    _, address, count, level, done = ctx.work[-1]
    geo = ctx.parser().geometry()
    most_records, count_width, total_width = tree["levels"][level]
    if count > most_records:
        raise Bad(f"version 2 B-tree node at {address} has {count} records, more than {most_records}")
    used = meta.btree2_node_size(count, level, tree["record"], geo.o, count_width, total_width)
    data = _read(ctx, address, used, "version 2 B-tree node")
    records, children, good = meta.btree2_node(
        data, tree["type"], level, count, tree["record"], geo.o, count_width, total_width
    )
    batch = records[done : done + most]

    def commit() -> None:
        top = ctx.work[-1]
        if done == 0:
            _enter(ctx, address, "version 2 B-tree node")
            limit = ctx.parser().limit()
            whole = tree["node"] if limit is None or address + tree["node"] <= limit else used
            _region(ctx, TREE2_NODE, address, max(whole, used))
            if not good:
                _problem(ctx, f"version 2 B-tree node checksum at {address} does not match")
        top[4] = done + len(batch)
        tree["seen"] += len(batch)
        if top[4] < count:
            return
        ctx.work.pop()
        for child, records_below in reversed(children):
            try:
                ctx.work.append(["node", _check(ctx, child, 10, "version 2 B-tree node"), records_below, level - 1, 0])
            except Bad as error:
                _problem(ctx, error)

    return batch, address + 6 + done * tree["record"], commit


def _dense_report(ctx: pparse.NodeContext, what: str, storage: List[Any]) -> List[List[Any]]:
    """What to report for dense storage that is not read: the message and the header of each structure it names.

    A header's length is 0 when its signature or checksum does not confirm it.
    """
    _, heap, name_tree, order_tree, address, size = storage
    geo = ctx.parser().geometry()
    found = [[what, address, size]]
    length = _located(ctx, heap, b"FRHP", lambda head: meta.fractal_heap_header_size(head, geo.o, geo.n))
    found.append([f"{what}: fractal heap header", heap, length])
    for tree in (name_tree, order_tree):
        if tree is not None:
            length = _located(ctx, tree, b"BTHD", meta.btree2_header_size(geo.o, geo.n))
            found.append([f"{what}: version 2 B-tree header", tree, length])
    return found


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
            ctx._next_state(Hdf5ParsingDense)
            return pparse.AGAIN
        position = walk["position"]
        if position + prefix > walk["end"]:
            if not walk["blocks"]:
                if new:
                    ctx._next_state(Hdf5ParsingDense)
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
            if info["heap"] is not None:
                # Dense storage: read by Hdf5ParsingDense once the messages are done.
                storage = ["links" if links else "attributes", info["heap"], info["name_tree"], info["order_tree"]]
                walk["dense"] = walk.get("dense", []) + [storage + [address, len(body)]]
            if links:
                walk["links"] = True
        elif kind == meta.MSG_EXTERNAL_FILES:
            ctx.unsupported.append([f"{meta.MESSAGE_NAMES[kind]} message", address, len(body)])


    @staticmethod
    def _link(node: pparse.Node, body: bytes, address: int) -> None:
        """A Link message: one link of a new-style group (a header message, or an object of dense storage)."""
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


    @staticmethod
    def _attribute(node: pparse.Node, body: bytes, address: int) -> None:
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

class Hdf5ParsingDense(Hdf5ParsingState):
    """Dense link and attribute storage: a fractal heap holds the messages, version 2 B-trees index them.

    Runs after the header messages, for each Link Info or Attribute Info
    message that names a heap. A step reads one structure: the heap header, a
    node of the heap's huge-object B-tree, a heap block, or one record of the
    name B-tree with the link or attribute message it points at. That message
    goes through the code of the compact form, so both give the same value.
    The creation-order B-tree, when there is one, is read for its blocks and
    its record count.

    ``walk["dense"]`` lists the storages still to read, ``walk["d"]`` is the
    state of the one being read; both are gone when the state is left.
    """


    def parse_data(self, node: pparse.Node) -> int:
        ctx = node.ctx()
        walk = ctx.walk
        if not walk.get("dense"):
            walk.pop("dense", None)
            walk.pop("d", None)
            ctx._next_state(Hdf5ParsingObjectKind)
            return pparse.AGAIN
        state = walk.get("d")
        try:
            if state is None:
                self._heap(node)
            else:
                getattr(self, "_" + state["step"])(node)
            return pparse.AGAIN
        except Bad as error:
            _problem(ctx, error)
        except (ValueError, IndexError, meta.Short) as error:
            _problem(ctx, f"{self._what(walk)} at {walk['dense'][0][1]}: {error}")
        # A structure of a walk under way is skipped; anything else ends this storage.
        state = walk.get("d")
        if state is not None and state["open"] and ctx.work:
            ctx.work.pop()
        else:
            self._leave(ctx)
        return pparse.AGAIN


    @staticmethod
    def _what(walk: Dict[str, Any]) -> str:
        return "dense link storage" if walk["dense"][0][0] == "links" else "dense attribute storage"


    @staticmethod
    def _leave(ctx: pparse.NodeContext) -> None:
        """This storage is done, or cannot be read further."""
        ctx.work = []
        ctx.walk["dense"] = ctx.walk["dense"][1:]
        ctx.walk.pop("d", None)


    def _heap(self, node: pparse.Node) -> None:
        """The fractal heap header."""
        ctx = node.ctx()
        walk = ctx.walk
        geo = ctx.parser().geometry()
        storage = walk["dense"][0]
        address = storage[1]
        head = _read(ctx, address, 9, "fractal heap header")
        if head[:4] != b"FRHP":
            raise Bad(f"no FRHP signature at {address}")
        size = meta.fractal_heap_header_size(head, geo.o, geo.n)
        heap = meta.fractal_heap_header(_read(ctx, address, size, "fractal heap header"), geo.o, geo.n)
        if heap.filter_length:
            # The blocks of a filtered heap are compressed: no sample of it, so it is not read.
            found = _dense_report(ctx, f"{self._what(walk)} (filtered heap)", storage)
            # Nothing is read past this point.
            ctx.unsupported.extend(found)
            self._leave(ctx)
            return
        # The B-tree records hold IDs of a fixed length: 7 bytes for a link, 8 for an attribute.
        if heap.id_length != (7 if storage[0] == "links" else 8):
            raise Bad(f"fractal heap at {address} has IDs of {heap.id_length} bytes")
        _enter(ctx, address, "fractal heap header")
        _region(ctx, HEAP_HEADER, address, size)
        if not heap.checksum_ok:
            _problem(ctx, f"fractal heap header checksum at {address} does not match")
        walk["d"] = {
            "step": "huge" if heap.huge_tree is not None else "blocks",
            "open": False,
            "ids": [heap.id_length, heap.offset_size, heap.length_size, 0],
            "start": heap.start,
            "width": heap.width,
            "direct_rows": heap.direct_rows,
            "header": heap.block_header,
            "checked": bool(heap.flags & 2),
            "root": [heap.root, heap.rows],
            "huge_tree": heap.huge_tree,
            # Direct blocks, by heap offset: ``offsets[i]`` is the heap offset of ``blocks[i]`` = [size, address].
            "offsets": [],
            "blocks": [],
            # Huge objects by the number in their heap ID: str(number) -> [address, length].
            "huge": {},
            "tree": None,
            "names": 0,
        }


    def _huge(self, node: pparse.Node) -> None:
        """The B-tree of the heap's huge objects: one node per step."""
        ctx = node.ctx()
        state = ctx.walk["d"]
        geo = ctx.parser().geometry()
        if not state["open"]:
            try:
                tree = _tree2_open(ctx, state["huge_tree"], meta.TREE_HUGE, "huge object B-tree")
            except (Bad, ValueError, meta.Short) as error:
                # Without it only the huge objects are lost: the rest of the heap is still read.
                _problem(ctx, f"huge object B-tree of the heap at {ctx.walk['dense'][0][1]}: {error}")
                ctx.work = []
                state.update(step="blocks", open=False, tree=None)
                return
            state.update(tree=tree, open=True)
            return
        if not ctx.work:
            state.update(step="blocks", open=False, tree=None)
            return
        tree = state["tree"]
        records, _, commit = _tree2_batch(ctx, tree, CHUNK_BATCH)
        found = {}
        if tree["type"] == 1:
            if tree["record"] != geo.o + 2 * geo.n:
                raise Bad(f"huge object record of {tree['record']} bytes")
            for record in records:
                where = meta.address(record, 0, geo.o)
                if where is not None:
                    found[str(meta.uint(record, geo.o + geo.n, geo.n))] = [where, meta.uint(record, geo.o, geo.n)]
        commit()
        state["huge"].update(found)


    def _blocks(self, node: pparse.Node) -> None:
        """The heap's blocks: one direct or indirect block per step."""
        ctx = node.ctx()
        state = ctx.walk["d"]
        geo = ctx.parser().geometry()
        if not state["open"]:
            root, rows = state["root"]
            if root is not None:
                ctx.work.append(["indirect", root, 0, rows] if rows else ["direct", root, 0, state["start"]])
            state["open"] = True
            return
        if not ctx.work:
            state.update(step="names", open=False)
            return
        kind, address, offset, extent = ctx.work[-1]
        offset_size = state["ids"][1]
        if kind == "direct":
            _check(ctx, address, extent, "fractal heap direct block")
            if extent < state["header"]:
                raise Bad(f"fractal heap direct block at {address} is smaller than its header")
            head = _read(ctx, address, state["header"], "fractal heap direct block")
            if head[:4] != b"FHDB":
                raise Bad(f"no FHDB signature at {address}")
            good = True
            if state["checked"]:
                # The checksum is over the whole block, with its own field zero.
                block = bytearray(_read(ctx, address, extent, "fractal heap direct block"))
                at = state["header"] - 4
                stored = int.from_bytes(block[at : at + 4], "little")
                block[at : at + 4] = bytes(4)
                good = meta.lookup3(bytes(block)) == stored
            _enter(ctx, address, "fractal heap direct block")
            _region(ctx, HEAP_DIRECT, address, extent)
            if not good:
                _problem(ctx, f"fractal heap direct block checksum at {address} does not match")
            if meta.uint(head, 5 + geo.o, offset_size) != offset:
                _problem(ctx, f"fractal heap direct block at {address} is not at heap offset {offset}")
            ctx.work.pop()
            place = bisect_right(state["offsets"], offset)
            state["offsets"].insert(place, offset)
            state["blocks"].insert(place, [extent, address])
            return

        rows, width, direct_rows = extent, state["width"], state["direct_rows"]
        if not 0 < rows <= meta.MAX_HEAP_ROWS:
            raise Bad(f"fractal heap indirect block at {address} of {rows} rows")
        first = 5 + geo.o + offset_size
        size = first + rows * width * geo.o + 4
        _check(ctx, address, size, "fractal heap indirect block")
        data = _read(ctx, address, size, "fractal heap indirect block")
        if data[:4] != b"FHIB":
            raise Bad(f"no FHIB signature at {address}")
        children = []
        for row in range(rows):
            below, extent = meta.heap_row(state["start"], width, row)
            for column in range(width):
                child = meta.address(data, first + (row * width + column) * geo.o, geo.o)
                if child is None:
                    continue
                at = offset + below + column * extent
                if row < direct_rows:
                    children.append(["direct", child, at, extent])
                else:
                    children.append(["indirect", child, at, meta.heap_child_rows(state["start"], width, extent)])
        _enter(ctx, address, "fractal heap indirect block")
        _region(ctx, HEAP_INDIRECT, address, size)
        if not meta.checksum_ok(data):
            _problem(ctx, f"fractal heap indirect block checksum at {address} does not match")
        ctx.work.pop()
        ctx.work.extend(reversed(children))


    def _object(self, ctx: pparse.NodeContext, ident: bytes, address: int) -> Tuple[int, int, bool]:
        """``(address, length, huge)`` of the heap object that the heap ID ``ident``, stored at ``address``, names."""
        state = ctx.walk["d"]
        geo = ctx.parser().geometry()
        found = meta.heap_id(ident, state["ids"], geo.o, geo.n)
        if found[0] == "tiny":
            return address + found[1], found[2], False
        if found[0] == "managed":
            _, offset, length = found
            place = bisect_right(state["offsets"], offset) - 1
            if place < 0:
                raise Bad(f"heap offset {offset} is in no direct block")
            start = state["offsets"][place]
            extent, block = state["blocks"][place]
            if offset - start < state["header"] or offset + length > start + extent:
                raise Bad(f"heap object at offset {offset} (+{length}) is not inside a direct block")
            return block + offset - start, length, False
        if found[0] == "key":
            if str(found[1]) not in state["huge"]:
                raise Bad(f"huge heap object {found[1]} is not in the heap's B-tree")
            where, length = state["huge"][str(found[1])]
        else:
            _, where, length = found
        return _check(ctx, where, length, "huge heap object"), length, True


    def _names(self, node: pparse.Node) -> None:
        """The name B-tree: one record, and the link or attribute message it points at, per step."""
        ctx = node.ctx()
        walk = ctx.walk
        state = walk["d"]
        storage = walk["dense"][0]
        links = storage[0] == "links"
        if not state["open"]:
            kind = meta.TREE_LINK_NAME if links else meta.TREE_ATTRIBUTE_NAME
            tree = _tree2_open(ctx, storage[2], (kind,), "name B-tree")
            if tree["record"] != (11 if links else 17):
                raise Bad(f"name B-tree record of {tree['record']} bytes")
            state.update(tree=tree, open=True)
            return
        tree = state["tree"]
        if not ctx.work:
            if tree["seen"] != tree["total"]:
                _problem(ctx, f"name B-tree at {storage[2]} has {tree['seen']} records, its header says {tree['total']}")
            state.update(step="order", open=False, names=tree["seen"], tree=None)
            return
        records, where, commit = _tree2_batch(ctx, tree, 1)
        for record in records:
            try:
                try:
                    plan = self._plan(node, record, where, links)
                except (ValueError, IndexError, meta.Short) as error:
                    raise Bad(f"dense storage record at {where}: {error}") from None
                # Nothing of this step was changed so far: a step that waits for data repeats it whole.
                # The message decodes, reads what its value needs (the global heap), and then changes the node.
                kind, start, length, huge = plan[:4]
                if kind == "shared":
                    ctx.unsupported.append(["shared attribute in dense storage", start, length])
                    continue
                try:
                    if kind == "deferred":
                        plan[4]()
                    elif links:
                        Hdf5ParsingMessages._link(node, plan[4], start)
                    else:
                        Hdf5ParsingMessages._attribute(node, plan[4], start)
                except (ValueError, IndexError, meta.Short) as error:
                    raise Bad(f"dense storage record at {where}: {error}") from None
                if huge:
                    _region(ctx, "fractal heap huge object", start, length)
            except Bad as error:
                # One record that cannot be used; the rest of the node is still read.
                _problem(ctx, error)
        commit()


    def _plan(self, node: pparse.Node, record: bytes, where: int, links: bool) -> Tuple[Any, ...]:
        """Read what the name record at ``where`` points at: ``(kind, address, length, huge, what to apply)``.

        ``kind`` is ``shared`` (an attribute kept elsewhere: not read),
        ``deferred`` (a long attribute; the last item makes its node) or
        ``message`` (the last item is the bytes of the link or attribute message).
        """
        ctx = node.ctx()
        # Links: hash, 7-byte heap ID. Attributes: 8-byte heap ID, message flags, creation order, hash.
        ident, at = (record[4:11], where + 4) if links else (record[:8], where)
        if not links and record[8] & 2:
            return ("shared", where, len(record), False)
        start, length, huge = self._object(ctx, ident, at)
        if not links and length > ctx.parser().defer_bytes:
            return ("deferred", start, length, huge, self._deferred(node, start, length))
        return ("message", start, length, huge, _read(ctx, start, length, "heap object"))


    @staticmethod
    def _deferred(node: pparse.Node, address: int, length: int) -> Callable[[], None]:
        """An attribute message too long to read during the parse: its value stays an unloaded node over the bytes."""
        ctx = node.ctx()
        geo = ctx.parser().geometry()
        head = _read(ctx, address, min(length, 9), "attribute")
        if len(head) < 9:
            raise Bad("attribute message is too short")
        sizes = [meta.uint(head, 2, 2), meta.uint(head, 4, 2), meta.uint(head, 6, 2)]
        most = 9 + sum(meta.pad8(size) for size in sizes)
        attribute = meta.attribute(_read(ctx, address, min(length, most), "attribute"), geo.n)
        shape = attribute.space["shape"]
        size = meta.element_count(shape) * attribute.dtype["size"]
        if attribute.data_offset + size > length:
            raise Bad(f"attribute {attribute.name!r}: its data runs past its message")

        def apply() -> None:
            if attribute.name in node._value["attributes"]:
                raise Bad(f"attribute {attribute.name!r} is repeated")
            raw = _leaf(node, address + attribute.data_offset, size, "value")
            node._value["attributes"][attribute.name] = {"dtype": attribute.dtype, "shape": shape, "raw": raw}

        return apply


    def _order(self, node: pparse.Node) -> None:
        """The creation-order B-tree, if there is one: read for its blocks, and its records are counted."""
        ctx = node.ctx()
        walk = ctx.walk
        state = walk["d"]
        storage = walk["dense"][0]
        links = storage[0] == "links"
        if storage[3] is None:
            self._leave(ctx)
            return
        if not state["open"]:
            kind = meta.TREE_LINK_ORDER if links else meta.TREE_ATTRIBUTE_ORDER
            tree = _tree2_open(ctx, storage[3], (kind,), "creation order B-tree")
            state.update(tree=tree, open=True)
            return
        tree = state["tree"]
        if not ctx.work:
            if tree["seen"] != state["names"]:
                _problem(ctx, f"creation order B-tree at {storage[3]} has {tree['seen']} records for {state['names']} names")
            self._leave(ctx)
            return
        _, _, commit = _tree2_batch(ctx, tree, CHUNK_BATCH)
        commit()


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
                if index == "extensible_array":
                    # Its elements are numbered with the one unlimited dimension counted first.
                    open_ended = [i for i, top in enumerate(most) if top is None]
                    about["unlimited"] = open_ended[0] if open_ended else 0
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
    """Chunk index of Data Layout version 4 and 5: single chunk, implicit, fixed array, extensible array or version 2 B-tree.

    The value is the list of chunk nodes, as for the version 1 B-tree. A step
    reads one structure (a header, a block, a page, a B-tree node, a batch of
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


    def _elements(self, node: pparse.Node, data: bytes, first: int, count: int) -> List[pparse.Node]:
        """Chunk nodes for the ``count`` extensible array elements in ``data``, the first being element ``first``."""
        ctx = node.ctx()
        walk = ctx.walk
        geo = ctx.parser().geometry()
        entry = walk["entry"]
        grid, chunk, unlimited = walk["grid"], walk["chunk"], walk["unlimited"]
        found = []
        for i in range(count):
            position = i * entry
            where = meta.address(data, position, geo.o)
            if where is None:
                continue  # a chunk that is not stored
            # The element number is the chunk's row-major number with the unlimited dimension counted first.
            number = first + i
            offset = [0] * len(grid)
            for dim in reversed(range(len(grid))):
                if dim != unlimited:
                    if not grid[dim]:
                        number = -1
                        break
                    number, step = divmod(number, grid[dim])
                    offset[dim] = step * chunk[dim]
            if number < 0:
                continue
            offset[unlimited] = number * chunk[unlimited]
            size, mask = walk["bytes"], 0
            if walk["client"]:
                size = meta.uint(data, position + geo.o, entry - geo.o - 4)
                mask = meta.uint(data, position + entry - 4, 4)
            try:
                _check(ctx, where, size, "chunk")
            except Bad as error:
                _problem(ctx, error)
                continue
            found.append(_leaf(node, where, size, "chunk", offset=offset, mask=mask))
        return found


    def _extensible_array(self, node: pparse.Node) -> int:
        ctx = node.ctx()
        walk = ctx.walk
        geo = ctx.parser().geometry()
        if walk["step"] == "start":
            size = meta.extensible_array_header_size(geo.o, geo.n)
            header = meta.extensible_array_header(_read(ctx, ctx.address, size, "extensible array header"), geo.o, geo.n)
            supers = max(0, header.supers - header.first_super)
            index = 6 + geo.o + header.index_elements * header.entry_size + (header.blocks + supers) * geo.o + 4
            if header.index_address is not None:
                _check(ctx, header.index_address, index, "extensible array index block")
            _enter(ctx, ctx.address, "extensible array header")
            _region(ctx, ARRAY_HEADER, ctx.address, size)
            if not header.checksum_ok:
                _problem(ctx, f"extensible array header checksum at {ctx.address} does not match")
            walk.update(
                step="index",
                client=header.client,
                entry=header.entry_size,
                low=header.min_elements,
                page=1 << header.page_bits,
                wide=header.offset_size,
                inside=header.index_elements,
                first=header.first_super,
                supers=header.supers,
                block=header.index_address,
                size=index,
            )
            return _done(ctx) if header.index_address is None else pparse.AGAIN

        entry, low, inside = walk["entry"], walk["low"], walk["inside"]
        prefix = 6 + geo.o  # signature, version, client, header address
        if walk["step"] == "index":
            # The index block: the first elements, the data blocks of the first super blocks, the other super blocks.
            block = walk["block"]
            data = _read(ctx, block, walk["size"], "extensible array index block")
            if data[:4] != b"EAIB":
                raise Bad(f"no EAIB signature at {block}")
            chunks = self._elements(node, data[prefix:], 0, inside)
            position = prefix + inside * entry
            work = []
            for number in range(walk["supers"]):
                blocks, elements, before = meta.extensible_array_super(number, low)
                if number >= walk["first"]:
                    where = meta.address(data, position, geo.o)
                    position += geo.o
                    if where is not None:
                        work.append(["super", where, number])
                    continue
                for i in range(blocks):
                    where = meta.address(data, position, geo.o)
                    position += geo.o
                    if where is not None:
                        work.append(["data", where, inside + before + i * elements, elements, -1, 0])
            _enter(ctx, block, "extensible array index block")
            _region(ctx, ARRAY_INDEX, block, walk["size"])
            if not meta.checksum_ok(data):
                _problem(ctx, f"extensible array index block checksum at {block} does not match")
            node._value.extend(chunks)
            ctx.work = list(reversed(work))
            walk["step"] = "blocks"
            return pparse.AGAIN

        if not ctx.work:
            return _done(ctx)
        try:
            self._array_block(node)
        except Bad as error:
            _problem(ctx, error)
            ctx.work.pop()
        except (ValueError, IndexError, meta.Short) as error:
            _problem(ctx, f"extensible array block at {ctx.work[-1][1]}: {error}")
            ctx.work.pop()
        return pparse.AGAIN


    def _array_block(self, node: pparse.Node) -> None:
        """One super block, data block or page of an extensible array (the top of ``ctx.work``)."""
        ctx = node.ctx()
        walk = ctx.walk
        geo = ctx.parser().geometry()
        entry, low, page = walk["entry"], walk["low"], walk["page"]
        prefix = 6 + geo.o + walk["wide"]  # signature, version, client, header address, block offset
        top = ctx.work[-1]
        kind, address = top[0], top[1]
        if kind == "super":
            blocks, elements, before = meta.extensible_array_super(top[2], low)
            # Paged data blocks have, here, a bit per page that is set when the page is written: one run of
            # bits for all the data blocks (most significant bit first), in room for whole bytes per block.
            pages = elements // page if elements > page else 0
            bitmap = (pages + 7) // 8
            size = prefix + blocks * (bitmap + geo.o) + 4
            _check(ctx, address, size, "extensible array super block")
            data = _read(ctx, address, size, "extensible array super block")
            if data[:4] != b"EASB":
                raise Bad(f"no EASB signature at {address}")
            work = []
            position = prefix + blocks * bitmap
            bits = int.from_bytes(data[prefix:position], "big")
            for i in range(blocks):
                where = meta.address(data, position + i * geo.o, geo.o)
                if where is None:
                    continue
                # The bits of data block ``i``: page 0 is the highest of them.
                written = (bits >> (8 * blocks * bitmap - (i + 1) * pages)) & ((1 << pages) - 1) if pages else -1
                work.append(["data", where, walk["inside"] + before + i * elements, elements, written, 0])
            _enter(ctx, address, "extensible array super block")
            _region(ctx, ARRAY_SUPER, address, size)
            if not meta.checksum_ok(data):
                _problem(ctx, f"extensible array super block checksum at {address} does not match")
            ctx.work.pop()
            ctx.work.extend(reversed(work))
            return

        if kind == "data" and top[3] > page:
            # A paged data block: its prefix, then pages of ``page`` elements, each with a checksum.
            first, count, written = top[2], top[3], top[4]
            if written < 0:
                raise Bad(f"extensible array data block at {address} is paged and has no page bitmap")
            pages = count // page
            step = page * entry + 4
            _check(ctx, address, prefix + 4 + pages * step, "extensible array data block")
            data = _read(ctx, address, prefix + 4, "extensible array data block")
            if data[:4] != b"EADB":
                raise Bad(f"no EADB signature at {address}")
            work = [
                ["page", address + prefix + 4 + number * step, first + number * page, page, 0]
                for number in range(pages)
                if written >> (pages - 1 - number) & 1
            ]
            _enter(ctx, address, "extensible array data block")
            _region(ctx, ARRAY_DATA, address, prefix + 4)
            if not meta.checksum_ok(data):
                _problem(ctx, f"extensible array data block checksum at {address} does not match")
            ctx.work.pop()
            ctx.work.extend(reversed(work))
            return

        # Elements: of a data block that is not paged, or of a page.
        first, count, done = top[2], top[3], top[-1]
        start = prefix if kind == "data" else 0
        size = start + count * entry + 4
        _check(ctx, address, size, "extensible array data block")
        data = _read(ctx, address, size, "extensible array data block")
        if kind == "data" and data[:4] != b"EADB":
            raise Bad(f"no EADB signature at {address}")
        last = min(count, done + CHUNK_BATCH)
        chunks = self._elements(node, data[start + done * entry : start + last * entry], first + done, last - done)
        if not done:
            if kind == "data":
                _enter(ctx, address, "extensible array data block")
            _region(ctx, ARRAY_DATA if kind == "data" else "extensible array page", address, size)
            if not meta.checksum_ok(data):
                _problem(ctx, f"extensible array {kind} block checksum at {address} does not match")
        node._value.extend(chunks)
        top[-1] = last
        if last >= count:
            ctx.work.pop()


    def _btree_v2(self, node: pparse.Node) -> int:
        ctx = node.ctx()
        walk = ctx.walk
        geo = ctx.parser().geometry()
        rank = len(walk["chunk"])
        if walk["step"] == "start":
            tree = _tree2_open(ctx, ctx.address, (meta.TREE_CHUNK, meta.TREE_CHUNK_FILTERED), "chunk B-tree")
            # A filtered record also has the chunk's stored size (as wide as the record leaves room for) and its mask.
            extra = tree["record"] - geo.o - 8 * rank
            if (extra != 0) if tree["type"] == meta.TREE_CHUNK else not 4 < extra <= 12:
                ctx.work = []
                raise Bad(f"chunk B-tree record of {tree['record']} bytes does not fit rank {rank}")
            walk.update(step="nodes", tree=tree)
            return pparse.AGAIN
        tree = walk["tree"]
        if not ctx.work:
            if tree["seen"] != tree["total"]:
                _problem(ctx, f"chunk B-tree at {ctx.address} has {tree['seen']} records, its header says {tree['total']}")
            return _done(ctx)
        try:
            records, _, commit = _tree2_batch(ctx, tree, CHUNK_BATCH)
            width = tree["record"] - geo.o - 8 * rank - 4
            chunks = []
            for record in records:
                where = meta.address(record, 0, geo.o)
                size, mask, position = walk["bytes"], 0, geo.o
                if tree["type"] == meta.TREE_CHUNK_FILTERED:
                    size, mask = meta.uint(record, geo.o, width), meta.uint(record, geo.o + width, 4)
                    position += width + 4
                offset = [meta.uint(record, position + 8 * i, 8) * walk["chunk"][i] for i in range(rank)]
                try:
                    chunks.append((_check(ctx, where, size, "chunk"), size, offset, mask))
                except Bad as error:
                    _problem(ctx, error)
            commit()
            for where, size, offset, mask in chunks:
                node._value.append(_leaf(node, where, size, "chunk", offset=offset, mask=mask))
        except Bad as error:
            _problem(ctx, error)
            ctx.work.pop()
        except (ValueError, IndexError, meta.Short) as error:
            _problem(ctx, f"chunk B-tree node at {ctx.work[-1][1]}: {error}")
            ctx.work.pop()
        return pparse.AGAIN


class Hdf5ParsingBytes(Hdf5ParsingState):
    """Leaf over the bytes of a chunk, a contiguous dataset or a long attribute string."""


    def parse_data(self, node: pparse.Node) -> int:
        ctx = node.ctx()
        data = bytes(ctx.read_exact(ctx.size, "HDF5 data")) if ctx.size else b""
        node._value = meta.string(data, "nullterm") if ctx.text else data
        return _done(ctx)
