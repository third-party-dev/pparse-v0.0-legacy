"""TNN states: one text record, resource header, buffer or constant per step, each re-runnable on short data."""

from __future__ import annotations

from typing import Any, Dict, List, Optional, Tuple

import thirdparty.pparse.lib as pparse
from thirdparty.pparse.lazy.tnn import meta
from thirdparty.pparse.lib.derive import SourceWindow


class TnnState(pparse.State):
    """Base class of TNN parser states."""


class Complete(TnnState, pparse.CompleteState):
    """Terminal state."""


class TensorData(TnnState):
    def parse_data(self, node: pparse.Node) -> object:
        ctx = node.ctx()
        node._value = ctx.read_exact(ctx.left(), "TNN buffer")
        ctx._next_state(Complete)
        return pparse.ASCEND


def _bad(message: str) -> pparse.UnsupportedFormatException:
    return pparse.UnsupportedFormatException(message)


def _window(node: pparse.Node) -> SourceWindow:
    return SourceWindow(node.ctx().parser().source())


def _relative(node: pparse.Node) -> int:
    return node.ctx().tell() - _window(node).start


class Start(TnnState):
    """A quote opens a ``.tnnproto``; anything else is a ``.tnnmodel``, whose magic older files leave out."""

    def parse_data(self, node: pparse.Node) -> object:
        ctx = node.ctx()
        head = bytes(ctx.peek_exact(4, "TNN header"))
        ctx._next_state(TextHeader if head[:1] == b'"' else ModelHeader)
        return pparse.AGAIN


# ----- .tnnproto: records of space-separated words, each ended by a comma -----
def _peek_record(ctx: Any) -> Tuple[List[str], int]:
    """The words up to the next comma and the bytes it takes. The loader drops every quote and newline first."""
    window = 1024
    while True:
        data = bytes(ctx.peek(window))
        found = data.find(b",")
        if found >= 0:
            text = data[:found].replace(b'"', b"").replace(b"\n", b"")
            return text.decode("utf-8", errors="replace").split(), found + 1
        if len(data) > meta.MAX_RECORD:
            raise _bad(f"TNN record longer than {meta.MAX_RECORD} bytes")
        if len(data) < window:
            raise ctx.not_enough(len(data) + 1, len(data), "TNN record")
        window *= 4


def _integer(word: str, what: str) -> int:
    if not word.lstrip("-").isdigit() or len(word) > 18:
        raise _bad(f"TNN {what} is not a number: {word[:40]!r}")
    return int(word)


class TextHeader(TnnState):
    """``1 <blobs> 1 [magic]``; files from before the magic have three words."""

    def parse_data(self, node: pparse.Node) -> object:
        ctx = node.ctx()
        words, used = _peek_record(ctx)
        magic = _integer(words[3], "magic") if len(words) == 4 else None
        if len(words) not in (3, 4) or words[0] != "1" or words[2] != "1" or (magic is not None and magic not in meta.VERSIONS):
            raise _bad("not a TNN graph: no '1 <blobs> 1 <magic>' record")
        node._value.update(
            kind="graph", version=meta.VERSIONS[magic] if magic is not None else 0, blob_count=_integer(words[1], "blob count"),
            inputs=[], blobs=[], outputs=[], layer_count=None, layers=[], regions=[],
        )
        ctx.skip(used)
        ctx._next_state(TextInputs)
        return pparse.AGAIN


class TextInputs(TnnState):
    """``name dims...`` (version 1) or ``name rank dims... dtype`` (version 2), separated by colons."""

    def parse_data(self, node: pparse.Node) -> object:
        ctx = node.ctx()
        words, used = _peek_record(ctx)
        found: List[Dict[str, Any]] = []
        group: List[str] = []
        for word in words + [":"]:
            if word != ":":
                group.append(word)
            elif group:
                found.append(self._input(node._value["version"], group))
                group = []
        node._value["inputs"] = found
        ctx.skip(used)
        ctx._next_state(TextBlobs)
        return pparse.AGAIN

    @staticmethod
    def _input(version: int, words: List[str]) -> Dict[str, Any]:
        numbers = [_integer(word, "input dimension") for word in words[1:]]
        if version < 2:
            return dict(name=words[0], shape=numbers, type="F32")
        if len(numbers) < 2 or numbers[0] != len(numbers) - 2:
            raise _bad(f"TNN input {words[0]}: rank does not match its dimensions")
        return dict(name=words[0], shape=numbers[1:-1], type=meta.DTYPES.get(numbers[-1], (f"type {numbers[-1]}", 0))[0])


class TextBlobs(TnnState):
    def parse_data(self, node: pparse.Node) -> object:
        ctx = node.ctx()
        node._value["blobs"], used = _peek_record(ctx)
        ctx.skip(used)
        ctx._next_state(TextOutputs)
        return pparse.AGAIN


class TextOutputs(TnnState):
    def parse_data(self, node: pparse.Node) -> object:
        ctx = node.ctx()
        node._value["outputs"], used = _peek_record(ctx)
        ctx.skip(used)
        ctx._next_state(TextCount)
        return pparse.AGAIN


class TextCount(TnnState):
    def parse_data(self, node: pparse.Node) -> object:
        ctx = node.ctx()
        words, used = _peek_record(ctx)
        if len(words) != 1:
            raise _bad("TNN graph without a layer count")
        node._value["layer_count"] = _integer(words[0], "layer count")
        ctx.skip(used)
        ctx._next_state(TextLayer)
        return pparse.AGAIN


class TextLayer(TnnState):
    """One layer. The loader ignores the count and reads to the end of the file, and so does this."""

    def parse_data(self, node: pparse.Node) -> object:
        ctx = node.ctx()
        layers = node._value["layers"]
        if len(layers) >= node._value["layer_count"]:
            window = _window(node)
            tail = window.read(ctx.tell(), 4096)
            if not tail.strip(b'" \r\n\t\0') and len(tail) < 4096:
                left = window.remaining(ctx.tell())
                if left is None:
                    raise ctx.not_enough(1, 0, "TNN graph length")
                ctx.skip(left)
                ctx._next_state(Complete)
                return pparse.ASCEND
        start = _relative(node)
        words, used = _peek_record(ctx)
        if words:
            layers.append(self._layer(len(layers), words, start, used))
        ctx.skip(used)
        return pparse.AGAIN

    @staticmethod
    def _layer(index: int, words: List[str], offset: int, length: int) -> Dict[str, Any]:
        if len(words) < 4:
            raise _bad(f"TNN layer {index}: expected '<type> <name> <inputs> <outputs> ...'")
        inputs, outputs = _integer(words[2], "input count"), _integer(words[3], "output count")
        rest = words[4:]
        if inputs < 0 or outputs < 0 or inputs + outputs > len(rest):
            raise _bad(f"TNN layer {index} ({words[1]}): {inputs} + {outputs} blobs do not fit its record")
        return dict(
            index=index, type=words[0], name=words[1], inputs=rest[:inputs], outputs=rest[inputs : inputs + outputs],
            params=rest[inputs + outputs :], offset=offset, length=length,
        )


# ----- .tnnmodel: resources without a table; the type string of each says what it holds -----
def _peek_string(ctx: Any, at: int, what: str) -> Tuple[str, int]:
    """The string at ``at`` bytes from the cursor and the position after it."""
    size = int.from_bytes(bytes(ctx.peek_exact(at + 4, what))[at:], "little", signed=True)
    if not 0 <= size <= meta.MAX_STRING:
        raise _bad(f"{what}: string of {size} bytes")
    raw = bytes(ctx.peek_exact(at + 4 + size, what))[at + 4 :]
    return raw.decode("utf-8", errors="replace"), at + 4 + size


class ModelHeader(TnnState):
    def parse_data(self, node: pparse.Node) -> object:
        ctx = node.ctx()
        first, second = ctx.peek_unpack("<II", "TNN model header")
        version = meta.VERSIONS.get(first, 0)
        word = second if version else first
        count = word & 0x1FFFFFFF  # model_interpreter.h; nothing says what the top bits are
        if count >= meta.MAX_LAYERS:
            raise _bad(f"not a TNN model: {count} resources")
        node._value.update(kind="weights", version=version, resource_count=count, resources=[], constants=[], regions=[])
        if word != count:
            node._value["count_flags"] = word >> 29
        ctx.skip(8 if version else 4)
        ctx._next_state(Resource)
        return pparse.AGAIN


def _stop(node: pparse.Node, reason: str) -> object:
    """Nothing says where the next resource starts: the rest of the file stays one region."""
    node._value["unsupported"] = reason
    node.ctx()._next_state(Tail)
    return pparse.AGAIN


class Resource(TnnState):
    """``i32 type, string type, string name``; the layer's own reader decides what follows."""

    def parse_data(self, node: pparse.Node) -> object:
        ctx = node.ctx()
        root = node._value
        index = len(root["resources"])
        if index >= root["resource_count"]:
            ctx._next_state(Constants)
            return pparse.AGAIN
        what = f"TNN resource {index}"
        number = ctx.peek_int("i32")
        try:
            kind, used = _peek_string(ctx, 4, what)
            steps = meta.layout(kind)
            if steps is None:
                return _stop(node, f"resource {index}: no known layout for layer type {kind[:80]!r}")
            name, used = _peek_string(ctx, used, what)
        except pparse.UnsupportedFormatException as error:
            if not index:
                raise  # not a TNN model at all
            return _stop(node, str(error))
        record = dict(index=index, type_id=number, type=kind, name=name, fields={}, buffers=[], offset=_relative(node), length=None)
        root["resources"].append(record)
        root["steps"] = steps
        ctx.skip(used)
        ctx._next_state(ResourceStep)
        return pparse.AGAIN


def _buffer(node: pparse.Node, name: str) -> Dict[str, Any]:
    """Read one buffer record: ``u32 magic, i32 dtype, i32 bytes, [i32 rank, dims (version 2)], data``."""
    ctx = node.ctx()
    magic, kind, nbytes = ctx.peek_unpack("<Iii", f"TNN buffer {name}")
    if magic not in meta.VERSIONS or kind not in meta.DTYPES:
        raise _bad(f"{name}: no buffer record (magic {magic:#x}, type {kind})")
    dtype, width = meta.DTYPES[kind]
    record: Dict[str, Any] = dict(name=name, type=dtype, shape=None, elem_count=max(nbytes, 0) // width, nbytes=max(nbytes, 0))
    head = 12
    if nbytes > 0 and magic == meta.MAGIC_V2:
        rank = ctx.peek_unpack("<Iiii", f"TNN buffer {name}")[3]
        if not 0 <= rank <= meta.MAX_RANK:
            raise _bad(f"{name}: rank {rank}")
        head = 16 + 4 * rank
        record["shape"] = list(ctx.peek_unpack(f"<{4 + rank}i", f"TNN buffer {name}")[4:])
    window = _window(node)
    start = ctx.tell()
    total = head + record["nbytes"]
    if not window.read(start + total - 1, 1):
        raise ctx.not_enough(total, window.remaining(start) or 0, f"TNN buffer {name}")
    record["offset"] = start + head - window.start
    if record["nbytes"]:
        reader = window.data.open(start + head)
        record["data"] = ctx.parser().new_node(node, reader=reader, length=record["nbytes"], state=TensorData)
    ctx.skip(total)
    return record


class ResourceStep(TnnState):
    """One field or buffer of the current resource; ``steps`` holds what is left of it."""

    def parse_data(self, node: pparse.Node) -> object:
        ctx = node.ctx()
        root = node._value
        record, steps = root["resources"][-1], root["steps"]
        if not steps:
            record["length"] = _relative(node) - record["offset"]
            root.pop("steps")
            ctx._next_state(Resource)
            return pparse.AGAIN
        how, rest = steps[0].split(":")
        name, _, condition = rest.partition("?")
        try:
            if condition and not self._holds(record, condition):
                pass
            elif how == "s":
                record["fields"][name], used = _peek_string(ctx, 0, f"TNN resource {record['name']}")
                ctx.skip(used)
            elif how == "i":
                record["fields"][name] = ctx.read_i32()
            elif how == "b":
                record["fields"][name] = ctx.read_u8()
            elif how == "r":
                record["buffers"].append(_buffer(node, name))
            else:
                buffer = _buffer(node, "scale")
                record["buffers"].append(buffer)
                if buffer["type"] == "I8" and buffer["nbytes"]:
                    buffer["name"] = "zero_point"
                    steps.insert(1, "r:scale")
        except pparse.UnsupportedFormatException as error:
            root.pop("steps")
            return _stop(node, f"resource {record['index']} ({record['name']}): {error}")
        steps.pop(0)
        return pparse.AGAIN

    @staticmethod
    def _holds(record: Dict[str, Any], condition: str) -> bool:
        field, _, dtype = condition.partition("=")
        if dtype:
            return any(b["name"] == field and b["type"] == dtype and b["nbytes"] for b in record["buffers"])
        return bool(record["fields"][field])


class Constants(TnnState):
    """Optional: ``u32 magic, i32 count``, then named buffers."""

    def parse_data(self, node: pparse.Node) -> object:
        ctx = node.ctx()
        window = _window(node)
        left: Optional[int] = window.remaining(ctx.tell())
        if left is None:
            raise ctx.not_enough(1, 0, "TNN model length")
        if left == 0:
            ctx._next_state(Tail)
            return pparse.AGAIN
        head = window.read(ctx.tell(), 8)
        if int.from_bytes(head[:4], "little") not in meta.VERSIONS and len(head) >= 4:
            return _stop(node, "no constant map after the last resource")
        magic, count = ctx.peek_unpack("<Ii", "TNN constant map")
        node._value["constant_count"] = count
        ctx.skip(8)
        ctx._next_state(Constant)
        return pparse.AGAIN


class Constant(TnnState):
    def parse_data(self, node: pparse.Node) -> object:
        ctx = node.ctx()
        root = node._value
        if len(root["constants"]) >= root["constant_count"]:
            ctx._next_state(Tail)
            return pparse.AGAIN
        start = ctx.tell()
        try:
            name, used = _peek_string(ctx, 0, "TNN constant")
            ctx.skip(used)
            root["constants"].append(_buffer(node, name))
        except pparse.EndOfDataException:
            ctx.seek(start)  # name and buffer are read again together
            raise
        except pparse.UnsupportedFormatException as error:
            ctx.seek(start)
            return _stop(node, str(error))
        return pparse.AGAIN


class Tail(TnnState):
    def parse_data(self, node: pparse.Node) -> object:
        ctx = node.ctx()
        root = node._value
        left = _window(node).remaining(ctx.tell())
        if left is None:
            raise ctx.not_enough(1, 0, "TNN model length")
        if left:
            root["regions"].append(
                dict(kind="opaque", name="unread", offset=_relative(node), length=left,
                     evidence=root.get("unsupported", "after the constant map"))
            )
        ctx._next_state(Complete)
        return pparse.ASCEND
