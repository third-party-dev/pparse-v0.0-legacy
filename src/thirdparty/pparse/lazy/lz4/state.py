"""lz4 parser states (TASK-18.15): check the start, link the decoded payload. Nothing is decompressed.

No end node: the ``lz4`` codec is multi-frame and reports trailing data
(``UnsupportedFormatException``) and truncation (``EndOfDataException``) itself, when the
payload is read.
"""

from __future__ import annotations

import thirdparty.pparse.lib as pparse
from thirdparty.pparse.codecs.lz4.frame import MAGIC_BYTES
from thirdparty.pparse.lazy.lz4 import meta
from thirdparty.pparse.lazy.lz4.container import check_start
from thirdparty.pparse.lib.derive import derive_payload

HEAD = 1 << 16  # enough for a few skippable frames and the first descriptor


class Lz4ParsingState(pparse.State):
    """Base class of lz4 parser states."""


class Lz4ParsingComplete(Lz4ParsingState, pparse.CompleteState):
    """Terminal state: the node is complete."""


class Lz4ParsingStart(Lz4ParsingState):
    def parse_data(self, node: pparse.Node) -> int:
        ctx = node.ctx()
        head = bytes(ctx.peek(HEAD))
        kind, at = meta.first_frame(head)
        if len(head) < 4 and MAGIC_BYTES.startswith(head):
            raise ctx.not_enough(4, len(head), "lz4 magic")
        if kind == "cut" or (kind == "frame" and meta.descriptor(head, at + 4) is None and len(head) < at + 4 + 15):
            raise ctx.not_enough(at + 4 + 15, len(head), "lz4 frame header")
        try:
            check_start(head)
        except pparse.UnsupportedFormatException as e:
            raise pparse.UnsupportedFormatException(str(e), offset=node.tell()) from None
        desc = meta.descriptor(head, at + 4)
        assert desc is not None
        node._value.update({"first_frame": at, "block_max": desc["block_max"], "payload_name": None})
        ctx._next_state(Lz4ParsingPayload)
        return pparse.AGAIN


class Lz4ParsingPayload(Lz4ParsingState):
    def parse_data(self, node: pparse.Node) -> int:
        ctx = node.ctx()
        name = meta.payload_name(ctx.parser().source().name())
        derive_payload(ctx.parser().source(), name, "lz4")
        node._value["payload_name"] = name
        ctx._next_state(Lz4ParsingComplete)
        return pparse.AGAIN
