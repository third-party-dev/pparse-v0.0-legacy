from __future__ import annotations

from typing import Any, Optional

import thirdparty.pparse.lib as pparse


class NodeContext(pparse.NodeContext):
    """Context of a MessagePack node.

    Attributes:
        kind: ``array``, ``map``, ``ext``, ``str`` or ``bin`` (``""`` for the root).
        remaining: Elements of an array or map still to decode (2 per map entry).
        key: The key of the map entry whose value is next (dict form only).
        pairs: The map's value is a list of ``[key, value]`` lists, not a dict.
        size: Declared payload length of a str or bin node. XML resume can leave
            the node's reader longer than this (it stretches ranges that ended
            at the end of the truncated data), so the payload is read by ``size``.
    """

    XML_FIELDS = ("kind", "remaining", "key", "pairs", "size")


    def __init__(self, parent: Optional[pparse.Node], reader: pparse.Reader, parser: pparse.Parser) -> None:
        super().__init__(parent, reader, parser)
        self.kind: str = ""
        self.remaining: int = 0
        self.key: Any = None
        self.pairs: bool = False
        self.size: int = 0
