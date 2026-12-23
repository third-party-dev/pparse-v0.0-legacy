"""Decides which TensorFlow message a file holds and queues the protobuf parser with the shipped schema."""

from __future__ import annotations

import re
from typing import Any, Dict, Iterator, List, Optional, Tuple

import thirdparty.pparse.lib as pparse
from thirdparty.pparse.lazy.protobuf.wire import fields, varint
from thirdparty.pparse.lib.derive import SourceWindow

MESSAGES = {
    "saved_model": ".tensorflow.SavedModel",
    "meta_graph": ".tensorflow.MetaGraphDef",
    "graph": ".tensorflow.GraphDef",
    "fingerprint": ".tensorflow.FingerprintDef",
}
ROOT_GRAPH = b"memmapped_package://."  # memmapped_file_system.h
HEAD = 1 << 16
MAX_DIRECTORY = 1 << 26
# Field number -> wire type.
_GRAPH = {1: 2, 2: 2, 3: 0, 4: 2, 5: 2}
_NODE = {1: 2, 2: 2, 3: 2, 4: 2, 5: 2, 6: 2, 7: 2}
_META_INFO = {1: 2, 2: 2, 3: 2, 4: 2, 5: 2, 6: 2, 7: 0, 8: 2}
_FINGERPRINT = {1: 0, 2: 0, 3: 0, 4: 0, 5: 0, 6: 2, 7: 2}
_OP = re.compile(rb"[A-Za-z_][\w>./-]*\Z")
_NAME = re.compile(rb"[\w.][\w.\\/>\-:]*\Z")
_INPUT = re.compile(rb"\^?[\w.][\w.\\/>\-:]*\Z")
_COMMENT = re.compile(rb"#[^\n]*")
_FIELD_FIRST = re.compile(rb"\s*[A-Za-z_]\w*\s*(?::|\{|<)")
_START = rb"(?:\A|[\s},;])"
_TEXT_SAVED = re.compile(_START + rb"(?:saved_model_schema_version\s*:|meta_graphs\s*:?\s*\{)")
_TEXT_META = re.compile(_START + rb"(?:meta_info_def|graph_def)\s*:?\s*\{")
_TEXT_NODE = re.compile(
    _START + rb"node\s*:?\s*\{\s*(?:name\s*:\s*[\"'][^\"'\n]*[\"']\s*[,;]?\s*)op\s*:\s*[\"'][A-Za-z_][\w>./-]*[\"']"
)


def _parts(data: bytes, size: Optional[int]) -> Iterator[Tuple[int, int, bytes, bool]]:
    """``(number, wire, body, whole)``; the last field may be cut, and then ``body`` is what there is of it."""
    for number, wire, body in fields(data, size):
        yield number, wire, _cut(data) if body is None else body, body is not None


def _cut(data: bytes) -> bytes:
    """The body of the top-level field that the end of ``data`` cuts."""
    at = 0
    while True:
        key = varint(data, at)
        value = varint(data, key[1]) if key is not None else None
        if key is None or value is None or key[0] & 7 not in (0, 2):
            return b""
        at = value[1] + (value[0] if key[0] & 7 == 2 else 0)
        if at > len(data):
            return data[value[1] :]


def _is_node(body: bytes, whole: bool) -> Optional[bool]:
    """Whether ``body`` starts a NodeDef; ``None`` when it is cut before its op name."""
    name = op = None
    attrs = inputs = 0
    for number, wire, text, complete in _parts(body, len(body) if whole else None):
        if _NODE.get(number) != wire:
            return False
        if number == 5:
            attrs += 1
            if text[:1] not in (b"\x0a", b""):  # a map entry starts with its key
                return False
        if not complete:
            break
        if number == 1:
            name = text
        elif number == 2:
            op = text
        elif number == 3:
            inputs += 1
            if not _INPUT.match(text):
                return False
    if name is not None and not _NAME.match(name) or op is not None and not _OP.match(op):
        return False
    if name is None or op is None:
        return False if whole else None
    # A MediaPipe node has the same first fields; it names a calculator and has streams, never attributes.
    return bool(attrs) or not (inputs and op.endswith((b"Calculator", b"Subgraph")))


def _is_graph(head: bytes, size: Optional[int]) -> bool:
    nodes = 0
    versions = False
    for number, wire, body, whole in _parts(head, size):
        if _GRAPH.get(number) != wire:
            return False
        if number == 1:
            found = _is_node(body, whole)
            if found is False:
                return False
            nodes += bool(found)
        elif number == 4 and whole:
            versions = next(((n in (1, 2, 3) and w in (0, 2)) for n, w, _b in fields(body, len(body))), False)
            if not versions:
                return False
    return nodes > 0 or (versions and size is not None and size <= len(head))


def _is_op_list(data: bytes) -> bool:
    """``OpList{op{name, ...}}``: the stripped op definitions every saver writes."""
    number, wire, body, whole = next(_parts(data, None), (0, 0, b"", False))
    inner = next(_parts(body, len(body) if whole else None), None)
    return number == 1 and wire == 2 and inner is not None and inner[:2] == (1, 2) and _OP.match(inner[2]) is not None


def _is_meta_graph(head: bytes, size: Optional[int]) -> bool:
    """``meta_info_def``, then ``graph_def``."""
    seen = False
    for index, (number, wire, body, whole) in enumerate(_parts(head, size)):
        if not 0 < number <= 7 or wire != 2:
            return False
        if number == 1:
            inner = list(_parts(body, len(body) if whole else None))
            if index or not inner or any(_META_INFO.get(n) != w for n, w, _b, _c in inner):
                return False
            seen = any(n == 2 and _is_op_list(b) or n == 5 and b[:1].isdigit() for n, _w, b, _c in inner)
        elif number == 2 and body:
            return seen or _is_graph(body, len(body) if whole else None)
    return seen


def message_kind(head: bytes, size: Optional[int], name: str) -> Optional[str]:
    """Which message ``head`` starts, judged by its fields."""
    if name.rsplit("/", 1)[-1] == "fingerprint.pb":
        found = list(fields(head, size))
        return "fingerprint" if found and all(_FINGERPRINT.get(n) == w for n, w, _b in found) else None
    if head[:1] in (b"\x08", b"\x12"):  # saved_model_schema_version, then the meta graphs
        for number, wire, body, whole in _parts(head, size):
            if number == 2 and wire == 2:
                return "saved_model" if _is_meta_graph(body, len(body) if whole else None) else None
            if (number, wire) != (1, 0):
                return None
    if head[:1] in (b"\x0a", b"\x22") and _is_graph(head, size):
        return "graph"
    return "meta_graph" if head[:1] == b"\x0a" and _is_meta_graph(head, size) else None


def text_kind(head: bytes) -> Optional[str]:
    if b"\0" in head:
        return None
    text = _COMMENT.sub(b"", head)
    if not _FIELD_FIRST.match(text):
        return None
    for kind, pattern in (("saved_model", _TEXT_SAVED), ("meta_graph", _TEXT_META), ("graph", _TEXT_NODE)):
        if pattern.search(text):
            return kind
    return None


def directory_offset(tail: bytes, size: int) -> Optional[int]:
    """The last eight bytes of a memory-mapped file: where its directory starts."""
    if len(tail) < 8 or size < 16:
        return None
    offset = int.from_bytes(tail[-8:], "little")
    if not 0 < offset < size - 8 or size - 8 - offset > MAX_DIRECTORY:
        return None
    at = len(tail) - (size - offset)
    return offset if at < 0 or tail[at : at + 1] == b"\x0a" else None


class TfState(pparse.State):
    """Base class of TensorFlow parser states."""


class Complete(TfState, pparse.CompleteState):
    """Terminal state."""


def _protobuf(message: str) -> Any:
    from thirdparty.pparse.lazy.protobuf import configure_pparser

    return configure_pparser(pkg_namespace="thirdparty.pparse.data", relative_path="proto/tf/tf.pb", init_msgtype=message)


class Start(TfState):
    def parse_data(self, node: pparse.Node) -> object:
        ctx = node.ctx()
        source = ctx.parser().source()
        window = SourceWindow(source)
        head = window.read(window.start, HEAD)
        size = window.remaining(window.start)
        kind, encoding = message_kind(head, size, source.name()), "binary"
        if kind is None:
            kind, encoding = text_kind(head), "text"
        if kind is None:
            if size is not None and self._memmapped(node, window, size):
                ctx._next_state(Complete)
                return pparse.ASCEND
            if size is None or size < HEAD or source.name().lower().endswith(".pbmm"):
                raise ctx.not_enough(len(head) + 1, len(head), "TensorFlow message that can be told apart")
            raise pparse.UnsupportedFormatException("no TensorFlow graph, meta graph or SavedModel")
        if encoding == "text":
            from thirdparty.pparse.lazy.protobuf_text import configure_pparser

            parser = configure_pparser()
        else:
            parser = _protobuf(MESSAGES[kind])
        node._value.update(kind=kind, encoding=encoding)
        node._value["message"] = parser(source).new_result_root(parent=node)
        ctx.queue(node._value["message"], required=True)
        ctx._next_state(Complete)
        return pparse.ASCEND

    @staticmethod
    def _memmapped(node: pparse.Node, window: SourceWindow, size: int) -> bool:
        """The directory at the end names every region; ``memmapped_package://.`` is the graph."""
        ctx = node.ctx()
        start = directory_offset(window.read(window.start + max(0, size - HEAD), HEAD), size)
        if start is None or window.read(window.start + start, 1) != b"\x0a":
            return False
        elements = _directory(window.read(window.start + start, size - 8 - start))
        if not elements:
            return False
        for index, item in enumerate(elements):
            if not item["length"]:  # not written by the first releases: up to the next region
                item["length"] = max(0, (elements[index + 1]["offset"] if index + 1 < len(elements) else start) - item["offset"])
            if item["offset"] + item["length"] > start:
                raise pparse.UnsupportedFormatException(f"memory-mapped region {item['name']!r} runs into the directory")
        graph = next((item for item in elements if item["name"] == ROOT_GRAPH.decode()), None)
        if graph is None:
            raise pparse.UnsupportedFormatException("memory-mapped file without a graph")
        source = ctx.parser().source()
        reader = pparse.Range(window.data.open(window.start + graph["offset"]), graph["length"])
        child = pparse.BytesExtraction.child_of(source, f"{source.name()}/graph", reader)
        node._value.update(kind="graph", encoding="memmapped", elements=elements, directory=start)
        node._value["message"] = _protobuf(MESSAGES["graph"])(child).new_result_root(parent=node)
        ctx.queue(node._value["message"], required=True)
        return True


def _directory(data: bytes) -> List[Dict[str, Any]]:
    """MemmappedFileSystemDirectory: ``element{offset = 1, name = 2, length = 3}``, in file order; empty when it is not one."""
    found = []
    for number, wire, body in fields(data, len(data)):
        if (number, wire) != (1, 2) or body is None:
            return []
        item: Dict[str, Any] = dict(name="", offset=0, length=0)
        at = 0
        while at < len(body):
            key = varint(body, at)
            value = varint(body, key[1]) if key is not None else None
            if key is None or value is None:
                return []
            at = value[1]
            if key[0] == 1 << 3:
                item["offset"] = value[0]
            elif key[0] == 3 << 3:
                item["length"] = value[0]
            elif key[0] == (2 << 3 | 2) and at + value[0] <= len(body):
                item["name"] = body[at : at + value[0]].decode("utf-8", "replace")
                at += value[0]
            else:
                return []
        found.append(item)
    return sorted(found, key=lambda item: item["offset"])
