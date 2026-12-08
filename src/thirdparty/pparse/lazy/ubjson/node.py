from __future__ import annotations

from typing import Optional

import thirdparty.pparse.lib as pparse


class NodeContext(pparse.NodeContext):
    """Context of a UBJSON node.

    Attributes:
        kind: ``array``, ``object``, ``typed``, ``repeat``, ``str`` or ``H``
            (``""`` for the root).
        dtype: The ``$`` type marker, or ``""``.
        count: Elements of a ``typed`` or ``repeat`` array; elements of an array
            or object still to decode, -1 if it ends with a marker.
        size: Payload length. XML resume can leave a node's reader longer than
            this (it stretches ranges that ended at the end of the truncated data).
        pairs: The object's value is a list of ``[key, value]`` lists.
    """

    XML_FIELDS = ("kind", "dtype", "count", "size", "pairs")


    def __init__(self, parent: Optional[pparse.Node], reader: pparse.Reader, parser: pparse.Parser) -> None:
        super().__init__(parent, reader, parser)
        self.kind: str = ""
        self.dtype: str = ""
        self.count: int = -1
        self.size: int = 0
        self.pairs: bool = False
