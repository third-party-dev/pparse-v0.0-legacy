"""Delegate to the pickle parser."""

from __future__ import annotations

import thirdparty.pparse.lib as pparse
from thirdparty.pparse.lazy.pickle import configure_pparser as pickle_parser


class SklearnState(pparse.State):
    """Base class of scikit-learn parser states."""


class Complete(SklearnState, pparse.CompleteState):
    """Terminal state."""


class Start(SklearnState):
    def parse_data(self, node: pparse.Node) -> object:
        ctx = node.ctx()
        first = bytes(ctx.peek_exact(1, "scikit-learn pickle"))
        if first not in (b"\x80", b"c", b"("):
            raise pparse.UnsupportedFormatException("not a pickle")
        # Small array payloads stay unread too, so that each has a file offset.
        document = pickle_parser(defer_bytes=16)(ctx.parser().source()).new_result_root(parent=node)
        node._value.update(pickle=document, regions=[])
        ctx.queue(document, required=True)
        ctx._next_state(Complete)
        return pparse.ASCEND
