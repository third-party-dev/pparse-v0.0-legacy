"""Delegate to the protobuf or protobuf-text parser."""

from __future__ import annotations

import thirdparty.pparse.lib as pparse
from thirdparty.pparse.lazy.protobuf import configure_pparser as protobuf_parser
from thirdparty.pparse.lazy.protobuf_text import configure_pparser as text_parser

_PROTO = dict(pkg_namespace="thirdparty.pparse", relative_path="data/proto/uff.pb", init_msgtype=".uff.MetaGraph",
              defer_bytes=0)


class UffState(pparse.State):
    """Base class of UFF parser states."""


class Complete(UffState, pparse.CompleteState):
    """Terminal state."""


class Start(UffState):
    def parse_data(self, node: pparse.Node) -> object:
        ctx = node.ctx()
        first = bytes(ctx.peek_exact(1, "UFF message"))
        binary = first == b"\x08"
        parser = protobuf_parser(**_PROTO) if binary else text_parser()
        document = parser(ctx.parser().source()).new_result_root(parent=node)
        node._value.update(format="binary" if binary else "text", model=document, regions=[])
        ctx.queue(document, required=True)
        ctx._next_state(Complete)
        return pparse.ASCEND
