"""QNN states: delegate the converter JSON; mark a context binary's payload opaque."""

from __future__ import annotations

import struct

import thirdparty.pparse.lib as pparse
from thirdparty.pparse.lazy.json import configure_pparser as json_parser
from thirdparty.pparse.lib.derive import SourceWindow

# Netron qnn.js: bytes 0-3, 4-7 and 12-15 of a context binary; bytes 8-11 are zero.
SIGNATURES = frozenset(
    struct.pack(">IIII", 2, second, 0, last)
    for second, last in ((1, 0x04000000), (2, 0), (2, 0x0C000000), (3, 1), (3, 0), (1, 0))
)
EXECUTORCH_MAGIC = struct.pack("<I", 0x5678ABCD)
EXECUTORCH_HEADER = 256


class QnnState(pparse.State):
    """Base class of QNN parser states."""


class Complete(QnnState, pparse.CompleteState):
    """Terminal state."""


class Start(QnnState):
    def parse_data(self, node: pparse.Node) -> object:
        ctx = node.ctx()
        head = bytes(ctx.peek_at_least(1, 64, "QNN file"))
        if head.lstrip()[:1] == b"{":
            node._value.update(kind="net", regions=[])
            document = json_parser()(ctx.parser().source()).new_result_root(parent=node)
            node._value["json"] = document
            ctx.queue(document, required=True)
            ctx._next_state(Complete)
            return pparse.ASCEND
        node._value.update(kind="context", regions=[])
        ctx._next_state(Context)
        return pparse.AGAIN


class Context(QnnState):
    def parse_data(self, node: pparse.Node) -> object:
        ctx = node.ctx()
        window = SourceWindow(ctx.parser().source())
        wrapper = None
        if bytes(ctx.peek_exact(4, "QNN context")) == EXECUTORCH_MAGIC:
            header = bytes(ctx.peek_exact(EXECUTORCH_HEADER + 16, "ExecuTorch QNN wrapper"))
            signature, size = struct.unpack_from("<QQ", header, 4)
            wrapper = dict(signature=signature, size=size)
            ctx.skip(EXECUTORCH_HEADER)
        found = bytes(ctx.peek_exact(16, "QNN context signature"))
        if found not in SIGNATURES:
            raise pparse.UnsupportedFormatException("not a QNN context binary signature")
        start = ctx.tell() - window.start
        ctx.skip(16)
        value = node._value
        value["signature"] = found
        if wrapper is not None:
            value["wrapper"] = wrapper
            value["regions"].append(
                dict(kind="opaque", name="ExecuTorch wrapper", offset=0, length=start, evidence="QnnCustomProtocol.h")
            )
        # length None: up to the end of the file, which the view measures (it may still be growing).
        value["regions"].append(
            dict(kind="opaque", name="context payload", offset=start + 16, length=None, evidence="no published layout")
        )
        ctx._next_state(Complete)
        return pparse.ASCEND
