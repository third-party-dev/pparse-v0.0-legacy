"""``[mgbtest0 count] size mgv2-buffer``, ``packed_model`` + buffer, or a v1 header."""

from __future__ import annotations

from typing import Any

import thirdparty.pparse.lib as pparse
from thirdparty.pparse.lazy.flatbuffers.embed import embed
from thirdparty.pparse.lib.derive import SourceWindow

SCHEMA = "fbs/megengine/schema.json"
PACK_SCHEMA = "fbs/megengine/pack_model.json"
TEST = b"mgbtest0"
PACKED = b"packed_model"
# serializer_oss_common.h MGB_MAGIC and MAGIC_V0 (header bytes before the tensor region).
V1_MAGICS = {b"MGBC": 24, b"MGBS": 16}


class MegEngineState(pparse.State):
    """Base class of MegEngine parser states."""


class Complete(MegEngineState, pparse.CompleteState):
    """Terminal state."""


def _region(node: pparse.Node, kind: str, name: str, offset: int, length: Any, evidence: str) -> None:
    node._value["regions"].append(dict(kind=kind, name=name, offset=offset, length=length, evidence=evidence))


class Header(MegEngineState):
    def parse_data(self, node: pparse.Node) -> object:
        ctx = node.ctx()
        window = SourceWindow(ctx.parser().source())
        head = bytes(ctx.peek_exact(12, "MegEngine header"))
        if head[:4] in V1_MAGICS:
            return self._v1(node, head[:4], window)
        if head == PACKED:
            available = window.remaining(ctx.tell() + 12)
            if not available:
                raise ctx.not_enough(8, 0, "MegEngine packed model")
            node._value.update(format="packed", test_cases=None, buffer_offset=12, buffer_length=available, regions=[])
            ctx.skip(12)
            try:
                node._value["model"] = embed(node, "pack", available, PACK_SCHEMA, "MegEngine PackModel")
            except pparse.EndOfDataException:
                ctx.seek(window.start)
                raise
            ctx._next_state(Complete)
            return pparse.ASCEND

        cases, start = None, 0
        if head.startswith(TEST):
            cases, start = int.from_bytes(head[8:], "little"), 12
        prefix = bytes(ctx.peek_exact(start + 12, "MegEngine size prefix"))[start:]
        size = int.from_bytes(prefix[:4], "little")
        if prefix[8:12] != b"mgv2":
            raise pparse.UnsupportedFormatException("not a MegEngine v2 dump (no mgv2 identifier)")
        ctx.peek_exact(start + 4 + size, "MegEngine graph")
        node._value.update(format="fbs-v2", test_cases=cases, buffer_offset=start + 4, buffer_length=size, regions=[])
        ctx.skip(start + 4)
        node._value["model"] = embed(node, "model", size, SCHEMA, "MegEngine Model")
        if window.remaining(ctx.tell()):
            name = "test data" if cases is not None else "after the graph"
            _region(node, "opaque" if cases is not None else "trailing", name, start + 4 + size, None, "beyond the size prefix")
        ctx._next_state(Complete)
        return pparse.ASCEND

    def _v1(self, node: pparse.Node, magic: bytes, window: SourceWindow) -> object:
        """Header, tensor region, size-prefixed ``Graph`` (serializer_oss.cpp). No v1 schema is shipped."""
        ctx = node.ctx()
        size = V1_MAGICS[magic]
        header = bytes(ctx.peek_exact(size, "MegEngine v1 header"))
        graph_at = size + int.from_bytes(header[-8:], "little")
        data = window.read(window.start + graph_at, 4)
        if len(data) < 4:
            raise ctx.not_enough(4, len(data), "MegEngine v1 graph size")
        length = int.from_bytes(data, "little")
        node._value.update(format="fbs-v1", test_cases=None, buffer_offset=graph_at + 4, buffer_length=length,
                           model=None, regions=[])
        _region(node, "opaque", "tensor data", size, graph_at - size, "v1 header offset to the graph")
        _region(node, "opaque", "v1 graph", graph_at + 4, length, "size-prefixed FlatBuffer; schema not shipped")
        ctx.skip(size)
        ctx._next_state(Complete)
        return pparse.ASCEND
