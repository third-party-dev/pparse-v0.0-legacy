"""CNTK states.

v1 node payloads depend on the op type and the model version, so they are not decoded. What is self-describing is
read: the header, every matrix record (``BMAT`` ... ``EMAT``, one per step), the relation list (one node per
step) and the root node groups. Layout from ComputationNetwork.cpp and CPUMatrix.h; see FORMAT-cntk.md.
"""

from __future__ import annotations

import thirdparty.pparse.lib as pparse
from thirdparty.pparse.lazy.protobuf import configure_pparser as protobuf_parser

_PROTO = dict(pkg_namespace="thirdparty.pparse", relative_path="data/proto/cntk.pb",
              init_msgtype=".CNTK.proto.Dictionary", defer_bytes=0)


def wide(text: str) -> bytes:
    return (text + "\0").encode("utf-16-le")


V1_MAGIC = wide("BCN")
KTNC_MAGIC = b"ktnc"
_MATRIX = wide("BMAT")
_NODES_END = wide("ENodeList")
_CHUNK = 1 << 16
_MAX_NAME = 2048  # bytes of a marker or name string


class CntkState(pparse.State):
    """Base class of CNTK parser states."""


class Complete(CntkState, pparse.CompleteState):
    """Terminal state."""


def _wstring(ctx: pparse.NodeContext) -> str:
    data = bytes(ctx.peek(_MAX_NAME))
    for end in range(0, len(data) - 1, 2):
        if data[end : end + 2] == b"\0\0":
            ctx.skip(end + 2)
            return data[:end].decode("utf-16-le", "replace")
    if len(data) < _MAX_NAME:
        raise ctx.not_enough(len(data) + 2, len(data), "CNTK string")
    raise pparse.UnsupportedFormatException("CNTK string is not terminated")


def _marker(ctx: pparse.NodeContext, *expected: str) -> str:
    found = _wstring(ctx)
    if found not in expected:
        raise pparse.UnsupportedFormatException(f"expected CNTK marker {' or '.join(expected)}, found {found[:40]!r}")
    return found


class Start(CntkState):
    def parse_data(self, node: pparse.Node) -> object:
        ctx = node.ctx()
        head = bytes(ctx.peek_exact(8, "CNTK header"))
        node._value.update(regions=[])
        if head == V1_MAGIC:
            ctx._next_state(V1Header)
            return pparse.AGAIN
        length = None
        if head.startswith(KTNC_MAGIC):
            length = int.from_bytes(head[4:8], "little")
            ctx.skip(8)
        source = ctx.parser().source()
        if length is not None:
            reader = source.open()
            reader.seek(ctx.tell())
            source = pparse.BytesExtraction.for_reader("model.pb", pparse.Range(reader, length), parent=source)
        document = protobuf_parser(**_PROTO)(source).new_result_root(parent=node)
        node._value.update(format="v2", model=document)
        if length is not None:
            node._value["regions"].append(dict(kind="opaque", name="tensor payloads", offset=8 + length, length=None,
                                               evidence="ktnc layout: raw data after the message (Serialization.cpp)"))
        ctx.queue(document, required=True)
        ctx._next_state(Complete)
        return pparse.ASCEND


class V1Header(CntkState):
    def parse_data(self, node: pparse.Node) -> object:
        ctx = node.ctx()
        start = ctx.tell()
        try:
            _marker(ctx, "BCN")
            version, marker = 1, _wstring(ctx)
            if marker == "BVersion":
                version = ctx.read_int("u64")
                _marker(ctx, "EVersion")
                count = ctx.read_int("u64")
                _marker(ctx, "BNodeList")
            else:
                raise pparse.UnsupportedFormatException("CNTK v1 without a version block is not supported")
        except pparse.EndOfDataException:
            ctx.seek(start)
            raise
        node._value.update(format="v1", version=version, node_count=count, matrices=[], relations=[], groups={},
                           node_list=ctx.tell() - start, origin=start)
        ctx._next_state(V1Matrices)
        return pparse.AGAIN


class V1Matrices(CntkState):
    """Search the node list for the next matrix record or its end."""

    def parse_data(self, node: pparse.Node) -> object:
        ctx = node.ctx()
        data = bytes(ctx.peek(_CHUNK))
        found = [(at, mark) for mark in (_MATRIX, _NODES_END) if (at := data.find(mark)) >= 0]
        if not found:
            if len(data) < _CHUNK:
                raise ctx.not_enough(len(data) + 1, len(data), "CNTK node list")
            ctx.skip(_CHUNK - 64)
            return pparse.AGAIN
        at, mark = min(found)
        start = ctx.tell()
        try:
            ctx.skip(at + len(mark))
            if mark == _NODES_END:
                node._value["node_list_end"] = start + at - node._value["origin"]
                _marker(ctx, "BRelation")
                ctx._next_state(V1Relations)
                return pparse.AGAIN
            size = ctx.read_int("u64")
            if size not in (2, 4, 8):
                return pparse.AGAIN  # the text "BMAT" inside something else
            name = _wstring(ctx)
            ctx.read_int("i32")  # storage format
            rows, cols = ctx.read_int("u64"), ctx.read_int("u64")
            nbytes = rows * cols * size
            offset = ctx.tell()
            end = wide("EMAT")
            ctx.skip(nbytes)
            if ctx.peek_exact(len(end), "CNTK matrix end") != end:
                raise pparse.UnsupportedFormatException("CNTK matrix does not end with EMAT")
            ctx.skip(len(end))
        except pparse.EndOfDataException:
            ctx.seek(start)
            raise
        node._value["matrices"].append(dict(name=name, rows=rows, cols=cols, elem_size=size,
                                            offset=offset - node._value["origin"], nbytes=nbytes))
        return pparse.AGAIN


class V1Relations(CntkState):
    """One ``name, child count, child names`` entry per step."""

    def parse_data(self, node: pparse.Node) -> object:
        ctx = node.ctx()
        relations = node._value["relations"]
        start = ctx.tell()
        try:
            if len(relations) >= node._value["node_count"]:
                _marker(ctx, "ERelation")
                _marker(ctx, "BRootNodes")
                ctx._next_state(V1Groups)
                return pparse.AGAIN
            name = _wstring(ctx)
            count = ctx.read_int("u64")
            if count > 100_000:
                raise pparse.UnsupportedFormatException(f"CNTK node with {count} inputs")
            children = [_wstring(ctx) for _ in range(count)]
        except pparse.EndOfDataException:
            ctx.seek(start)
            raise
        relations.append((name, children))
        return pparse.AGAIN


class V1Groups(CntkState):
    """One root node group (features, labels, criteria, ...) per step."""

    def parse_data(self, node: pparse.Node) -> object:
        ctx = node.ctx()
        start = ctx.tell()
        try:
            marker = _wstring(ctx)
            if marker == "ERootNodes":
                _marker(ctx, "ECN")
                ctx._next_state(Complete)
                return pparse.ASCEND
            if not marker.startswith("B") or not marker.endswith("Nodes"):
                raise pparse.UnsupportedFormatException(f"unexpected CNTK root group {marker[:40]!r}")
            count = ctx.read_int("u64")
            if count > node._value["node_count"]:
                raise pparse.UnsupportedFormatException("CNTK root group is larger than the node list")
            names = [_wstring(ctx) for _ in range(count)]
            _marker(ctx, "E" + marker[1:])
        except pparse.EndOfDataException:
            ctx.seek(start)
            raise
        node._value["groups"][marker[1:-5] or "root"] = names
        return pparse.AGAIN
