"""Delegate to the MessagePack or JSON parser."""

from __future__ import annotations

import thirdparty.pparse.lib as pparse
from thirdparty.pparse.lazy.json import configure_pparser as json_parser
from thirdparty.pparse.lazy.msgpack import configure_pparser as msgpack_parser


class FlaxState(pparse.State):
    """Base class of Flax parser states."""


class Complete(FlaxState, pparse.CompleteState):
    """Terminal state."""


class Start(FlaxState):
    def parse_data(self, node: pparse.Node) -> object:
        ctx = node.ctx()
        first = bytes(ctx.peek_exact(1, "Flax file"))[0]
        if first in b"{ \t\r\n":
            # Index or Orbax metadata: the view tells them apart by their keys, which may not be here yet.
            kind, key, parser = "json", "json", json_parser()
        elif 0x80 <= first <= 0x8F or first in (0xDE, 0xDF):
            kind, key = "state", "msgpack"
            parser = msgpack_parser()
        else:
            raise pparse.UnsupportedFormatException("a Flax state dict is a MessagePack map")
        document = parser(ctx.parser().source()).new_result_root(parent=node)
        node._value.update({"kind": kind, key: document, "regions": []})
        ctx.queue(document, required=True)
        ctx._next_state(Complete)
        return pparse.ASCEND
