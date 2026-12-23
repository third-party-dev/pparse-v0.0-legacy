"""Delegate to the JSON parser."""

from __future__ import annotations

import thirdparty.pparse.lib as pparse
from thirdparty.pparse.lazy.json import configure_pparser as json_parser


class TransformersState(pparse.State):
    """Base class of Transformers parser states."""


class Complete(TransformersState, pparse.CompleteState):
    """Terminal state."""


class Start(TransformersState):
    def parse_data(self, node: pparse.Node) -> object:
        ctx = node.ctx()
        head = bytes(ctx.peek_at_least(1, 64, "Transformers JSON")).lstrip()
        if head and head[:1] != b"{":
            raise pparse.UnsupportedFormatException("a Transformers description is a JSON object")
        document = json_parser()(ctx.parser().source()).new_result_root(parent=node)
        node._value.update(json=document, regions=[])
        ctx.queue(document, required=True)
        ctx._next_state(Complete)
        return pparse.ASCEND
