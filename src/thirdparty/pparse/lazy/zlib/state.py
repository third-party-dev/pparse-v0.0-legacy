"""zlib parser states (TASK-18.13).

Root: ``Start`` checks the header and adds a lazily loaded ``stream_end`` node, ``Payload``
links the decoded payload (a child extraction). Nothing is decompressed during the parse.

``stream_end``, when loaded, inflates the stream (discarding output) to find where it ends and
records what follows. It exists because a bare zlib stream ends silently: the ``zlib`` codec is
single-stream, so bytes after the Adler-32 would otherwise be unaccounted for.
"""

from __future__ import annotations

import thirdparty.pparse.lib as pparse
from thirdparty.pparse.lazy.zlib import meta
from thirdparty.pparse.lazy.zlib.container import check_header
from thirdparty.pparse.lib.derive import SourceWindow, derive_payload
from thirdparty.pparse.lib.node import UNLOADED_VALUE


class ZlibParsingState(pparse.State):
    """Base class of zlib parser states."""


class ZlibParsingComplete(ZlibParsingState, pparse.CompleteState):
    """Terminal state: the node is complete."""


class ZlibParsingStart(ZlibParsingState):
    def parse_data(self, node: pparse.Node) -> int:
        ctx = node.ctx()
        head = bytes(ctx.peek_exact(meta.HEADER_LEN, "zlib header"))
        try:
            check_header(head)
        except pparse.UnsupportedFormatException as e:
            raise pparse.UnsupportedFormatException(str(e), offset=node.tell()) from None
        node._value.update(
            {
                "window_bits": (head[0] >> 4) + 8,
                "stream_end": ctx.parser().new_node(node, state=ZlibParsingStreamEnd),
                "payload_name": None,
            }
        )
        ctx._next_state(ZlibParsingPayload)
        return pparse.AGAIN


class ZlibParsingPayload(ZlibParsingState):
    def parse_data(self, node: pparse.Node) -> int:
        ctx = node.ctx()
        name = meta.payload_name(ctx.parser().source().name())
        derive_payload(ctx.parser().source(), name, "zlib")
        node._value["payload_name"] = name
        ctx._next_state(ZlibParsingComplete)
        return pparse.AGAIN


class ZlibParsingStreamEnd(ZlibParsingState):
    """Find the stream's end and record the bytes after it (loaded on demand)."""


    def parse_data(self, node: pparse.Node) -> int:
        ctx = node.ctx()
        if node._value is UNLOADED_VALUE:
            node._value = {}
        win = SourceWindow(ctx.parser().source())
        stream_length, out_length = meta.stream_extent(win.data, win.start, win.end())
        at = win.start + stream_length
        remaining = win.remaining(at)
        sample = win.read(at, min(remaining if remaining is not None else 4096, 1 << 20))
        trailing = remaining if remaining is not None else len(sample)
        node._value.update(
            {
                "stream_length": stream_length,
                "payload_length": out_length,
                "trailing_bytes": trailing,
                "trailing_kind": None if not trailing else ("zero" if not sample.strip(b"\0") else "garbage"),
            }
        )
        ctx.seek(at)
        ctx._next_state(ZlibParsingComplete)
        return pparse.AGAIN
