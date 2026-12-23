"""Torch7 states: one value per step, with the open objects on an explicit stack (nesting costs no recursion)."""

from __future__ import annotations

import struct
from typing import Any, Dict, List, Optional

import thirdparty.pparse.lib as pparse
from thirdparty.pparse.lazy.torch7 import meta
from thirdparty.pparse.lib.derive import SourceWindow

_SCAN = 1 << 20


class Torch7State(pparse.State):
    """Base class of Torch7 parser states."""


class Complete(Torch7State, pparse.CompleteState):
    """Terminal state."""


class Payload(Torch7State):
    """Storage elements or a dumped Lua function, read on access."""

    def parse_data(self, node: pparse.Node) -> object:
        ctx = node.ctx()
        node._value = ctx.read_exact(ctx.left(), "torch7 payload")
        ctx._next_state(Complete)
        return pparse.ASCEND


def _bad(message: str) -> pparse.UnsupportedFormatException:
    return pparse.UnsupportedFormatException(message)


class Stream:
    """The scalar encodings of ``THDiskFile``, reading at the context's position."""

    def __init__(self, ctx: Any, root: Dict[str, Any]) -> None:
        self.ctx, self.root = ctx, root
        self.ascii = root["encoding"] == "ascii"
        self.order = "<" if root["byte_order"] == "little" else ">"

    def _token(self, what: str) -> str:
        """One number on its own line (each ``write`` call ends with a newline)."""
        return self.ctx.read_until(b"\n", max_len=meta.MAX_NUMBER, include=False).decode("ascii", "replace").strip()

    def int(self, what: str) -> int:
        if not self.ascii:
            return self.ctx.unpack(self.order + "i", what)[0]
        token = self._token(what)
        try:
            return int(token)
        except ValueError:
            raise _bad(f"torch7 {what}: {token!r} is not an integer") from None

    def double(self) -> Any:
        """A Lua number; an integral one is returned as ``int``."""
        if self.ascii:
            token = self._token("number")
            try:
                value = float(token)
            except ValueError:
                raise _bad(f"torch7 number: {token!r}") from None
        else:
            value = self.ctx.unpack(self.order + "d", "torch7 number")[0]
        return int(value) if value.is_integer() and abs(value) < 1 << 53 else value

    def longs(self, count: int, what: str) -> List[int]:
        if not count:
            return []
        if self.ascii:
            line = self.ctx.read_until(b"\n", max_len=24 * count + 2, include=False)
            try:
                values = [int(word) for word in line.split()]
            except ValueError:
                values = []
            if len(values) != count:
                raise _bad(f"torch7 {what}: expected {count} integers")
            return values
        code = "i" if self.root["long_size"] == 4 else "q"
        return list(self.ctx.unpack(f"{self.order}{count}{code}", what))

    def chars(self, count: int, what: str) -> bytes:
        """Raw characters; as text they are followed by a newline unless there are none."""
        if count < 0:
            raise _bad(f"torch7 {what}: length {count}")
        if self.ascii and count:
            data = self.ctx.read_exact(count + 1, what)
            if data[-1:] != b"\n":
                raise _bad(f"torch7 {what}: not {count} characters long")
            return bytes(data[:-1])
        return bytes(self.ctx.read_exact(count, what))

    def payload(self, node: pparse.Node, nbytes: int, what: str) -> pparse.Node:
        """An unloaded node over the next ``nbytes`` bytes, which must exist."""
        ctx = self.ctx
        window = SourceWindow(ctx.parser().source())
        start, total = ctx.tell(), nbytes + (1 if self.ascii and nbytes else 0)
        if total and not window.read(start + total - 1, 1):
            raise ctx.not_enough(total, window.remaining(start) or 0, what)
        made = ctx.parser().new_node(node, reader=window.data.open(start), length=nbytes, state=Payload)
        ctx.skip(total)
        return made


class Start(Torch7State):
    """There is no header: the first type tag shows the encoding and the byte order."""

    def parse_data(self, node: pparse.Node) -> object:
        ctx = node.ctx()
        head = bytes(ctx.peek_exact(2, "torch7 type tag"))
        if head[:1].isdigit() and head[1:] == b"\n":
            encoding, order = "ascii", None
        else:
            head = bytes(ctx.peek_exact(4, "torch7 type tag"))
            little = int.from_bytes(head, "little")
            encoding, order = "binary", "little" if little <= meta.RECUR_FUNCTION else "big"
            if order == "big" and int.from_bytes(head, "big") > meta.RECUR_FUNCTION:
                raise _bad(f"not a Torch7 type tag: {head.hex()}")
        forced = ctx.parser().options().get("long_size")
        if forced not in (None, 4, 8):
            raise _bad("long_size must be 4 or 8")
        node._value.update(
            encoding=encoding, byte_order=order, long_size=forced if encoding == "binary" else None, value=None,
            objects={}, regions=[], stack=[["root", None, 1, None, False]],
        )
        ctx._next_state(Value)
        return pparse.AGAIN


class Value(Torch7State):
    """Read one value and hand it to the innermost open object.

    A stack frame is ``[kind, object index, values left, pending key, key is pending]``.
    """

    def parse_data(self, node: pparse.Node) -> object:
        ctx = node.ctx()
        root = node._value
        stack = root["stack"]
        while stack and stack[-1][2] == 0:
            stack.pop()
        if not stack:
            ctx._next_state(Tail)
            return pparse.AGAIN
        start = ctx.tell()
        try:
            value, frame = self._read(node, Stream(ctx, root))
        except pparse.EndOfDataException:
            ctx.seek(start)  # nothing has been stored: the value is read again when more data arrives
            raise
        self._deliver(root, stack[-1], value)
        if frame is not None:
            stack.append(frame)
        return pparse.AGAIN

    @staticmethod
    def _deliver(root: Dict[str, Any], frame: List[Any], value: Any) -> None:
        kind, index = frame[0], frame[1]
        frame[2] -= 1
        if kind == "root":
            root["value"] = value
            return
        entry = root["objects"][index]
        if kind == "pairs":
            if not frame[4]:
                frame[3], frame[4] = value, True
            else:
                entry["items"].append([frame[3], value])
                frame[3], frame[4] = None, False
        elif kind == "items":
            entry["items"].append(value)
        else:
            entry[kind] = value

    def _read(self, node: pparse.Node, stream: Stream) -> Any:
        """``(value, frame of a newly opened object or None)``."""
        ctx = node.ctx()
        offset = ctx.tell() - SourceWindow(ctx.parser().source()).start
        tag = stream.int("type tag")
        if tag == meta.NIL:
            return None, None
        if tag == meta.NUMBER:
            return stream.double(), None
        if tag == meta.BOOLEAN:
            return bool(stream.int("boolean")), None
        if tag == meta.STRING:
            raw = stream.chars(stream.int("string length"), "string")
            try:
                return raw.decode("utf-8"), None
            except UnicodeDecodeError:
                return raw, None
        if tag not in (meta.TABLE, meta.TORCH, *meta.FUNCTIONS):
            raise _bad(f"torch7 type tag {tag} at offset {offset}")
        index = stream.int("object index")
        objects = node._value["objects"]
        if index in objects:
            return {"ref": index}, None
        entry: Dict[str, Any]
        if tag == meta.TABLE:
            count = stream.int("table size")
            if count < 0:
                raise _bad(f"torch7 table with {count} entries")
            entry = dict(kind="table", offset=offset, count=count, items=[])
            frame = ["pairs", index, 2 * count, None, False]
        elif tag == meta.TORCH:
            entry, frame = self._object(node, stream, index, offset)
        else:
            size = stream.int("function size")
            if size < 0:
                raise _bad(f"torch7 function of {size} bytes")
            entry = dict(kind="function", offset=offset, size=size)
            entry["data_offset"] = ctx.tell() - SourceWindow(ctx.parser().source()).start
            entry["data"] = stream.payload(node, size, "lua function")
            entry["upvalues"] = None
            frame = ["upvalues", index, 1, None, False]
        objects[index] = entry
        return {"ref": index}, frame

    def _object(self, node: pparse.Node, stream: Stream, index: int, offset: int) -> Any:
        version, name = 0, self._name(stream)
        if name.startswith("V "):
            number = name[2:].strip()
            if not number.lstrip("-").isdigit():
                raise _bad(f"torch7 object version {name!r}")
            version, name = int(number), self._name(stream)
        if not meta.CLASS_NAME.match(name.encode()):
            raise _bad(f"torch7 class name {name[:80]!r}")
        entry: Dict[str, Any] = dict(kind="object", offset=offset, version=version, **{"class": name})
        array = meta.array_class(name)
        if array is None:
            if name in ("tds.Hash", "tds.Vec"):  # tds writes a long count, then the elements
                self._settle_long(node, stream, "count")
                count = stream.longs(1, "tds count")[0]
                if count < 0:
                    raise _bad(f"{name} with {count} elements")
                entry.update(kind="table" if name == "tds.Hash" else "list", count=count, items=[])
                pairs = name == "tds.Hash"
                return entry, ["pairs" if pairs else "items", index, count * (2 if pairs else 1), None, False]
            entry["fields"] = None  # File.lua stores any other class as one table
            return entry, ["fields", index, 1, None, False]
        kind, dtype, width = array
        if kind == "Storage":
            self._settle_long(node, stream, "storage", width)
            if name.endswith("LongStorage") and not stream.ascii:
                width = node._value["long_size"] or 8
                dtype = "I32" if width == 4 else "I64"
            size = stream.longs(1, "storage size")[0]
            if size < 0:
                raise _bad(f"torch7 storage of {size} elements")
            ctx = node.ctx()
            entry.update(kind="storage", type=dtype, size=size)
            entry["data_offset"] = ctx.tell() - SourceWindow(ctx.parser().source()).start
            entry["nbytes"] = self._text_length(ctx, size) if stream.ascii and width > 1 else size * width
            # THDiskFile writes bytes and chars raw even in a text file
            entry["text"] = stream.ascii and dtype not in ("U8", "I8")
            entry["data"] = stream.payload(node, entry["nbytes"], f"torch7 {name}")
            return entry, None
        dims = stream.int("tensor dimensions")
        if not 0 <= dims <= meta.MAX_DIMS:
            raise _bad(f"torch7 tensor with {dims} dimensions")
        self._settle_long(node, stream, "tensor", dims)
        shape, strides = stream.longs(dims, "tensor size"), stream.longs(dims, "tensor stride")
        if any(value < 0 for value in shape):
            raise _bad(f"torch7 tensor shape {shape}")
        first = stream.longs(1, "tensor offset")[0]
        entry.update(kind="tensor", type=dtype, shape=shape, strides=strides, storage_offset=first - 1, storage=None)
        return entry, ["storage", index, 1, None, False]

    @staticmethod
    def _name(stream: Stream) -> str:
        length = stream.int("name length")
        if not 0 < length <= meta.MAX_NAME:
            raise _bad(f"torch7 class name of {length} characters")
        return stream.chars(length, "class name").decode("utf-8", "replace")

    @staticmethod
    def _text_length(ctx: Any, count: int) -> int:
        """Length of a line of ``count`` numbers, newline excluded."""
        if not count:
            return 0
        window = SourceWindow(ctx.parser().source())
        start = ctx.tell()
        position = start + 2 * count - 1  # every number takes at least a digit and a separator
        while True:
            data = window.read(position, _SCAN)
            found = data.find(b"\n")
            if found >= 0:
                return position + found - start
            if len(data) < _SCAN:
                raise ctx.not_enough(position + len(data) + 1 - start, window.remaining(start) or 0, "torch7 storage")
            position += len(data)

    @staticmethod
    def _settle_long(node: pparse.Node, stream: Stream, what: str, extra: int = 0) -> None:
        """Decide whether ``long`` is 8 or 4 bytes at the first one in a binary file: nothing else records it.

        After a tensor's longs comes its storage, whose tag and index (and ``V <n>``) identify the right width;
        a bare storage must fit in the file. ``long_size`` stays ``None``, read as 8, until something is conclusive.
        """
        root = node._value
        if stream.ascii or root["long_size"] is not None:
            return
        ctx = node.ctx()
        window = SourceWindow(ctx.parser().source())
        start = ctx.tell()
        if what == "tensor":
            heads = {width: window.read(start + width * (2 * extra + 1), 16) for width in (8, 4)}
            for width, head in heads.items():
                words = struct.unpack(f"{stream.order}{len(head) // 4}i", head[: len(head) // 4 * 4])
                known = len(words) > 1 and words[0] == meta.TORCH and words[1] in root["objects"]
                if known or (len(words) == 4 and words[0] == meta.TORCH and head[12:14] == b"V "):
                    root["long_size"] = width
                    return
            if len(heads[8]) < 16 and heads[8][:4] != bytes(4):  # not the nil that may end a file
                needed = 8 * (2 * extra + 1) + 16
                raise ctx.not_enough(needed, window.remaining(start) or 0, "torch7 tensor")
        elif what == "storage":
            left: Optional[int] = window.remaining(start)
            head = bytes(ctx.peek_exact(8, "torch7 storage size")) if left is None or left >= 8 else b""
            if left is None or not head:
                return
            narrow, wide = struct.unpack(stream.order + "i", head[:4])[0], struct.unpack(stream.order + "q", head)[0]
            if not 0 <= wide * extra <= left - 8 and 0 < narrow != wide and narrow * extra <= left - 4:
                root["long_size"] = 4


class Tail(Torch7State):
    """``torch.save`` writes one object; anything after it is kept as a region."""

    def parse_data(self, node: pparse.Node) -> object:
        ctx = node.ctx()
        root = node._value
        window = SourceWindow(ctx.parser().source())
        length = window.remaining(ctx.tell())
        if length is None:
            raise ctx.not_enough(1, 0, "torch7 length")
        if length:
            root["regions"].append(
                dict(
                    kind="opaque", name="after the object", offset=ctx.tell() - window.start, length=length,
                    evidence="torch.save writes one object",
                )
            )
        root.pop("stack")
        ctx._next_state(Complete)
        return pparse.ASCEND
