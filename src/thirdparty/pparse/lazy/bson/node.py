from __future__ import annotations

from typing import Optional

import thirdparty.pparse.lib as pparse


class NodeContext(pparse.NodeContext):
    """Context of a BSON node.

    Attributes:
        kind: ``document``, ``array``, ``binary`` (subtype and data), ``bytes``
            or ``str`` (a payload), or the name of a tagged type such as
            ``objectid`` (``""`` for the root).
        size: Declared size of a document or array, else the payload length. XML
            resume can leave a node's reader longer than this (it stretches
            ranges that ended at the end of the truncated data).
        pairs: The value is a list of ``[key, value]`` lists.
    """

    XML_FIELDS = ("kind", "size", "pairs")


    def __init__(self, parent: Optional[pparse.Node], reader: pparse.Reader, parser: pparse.Parser) -> None:
        super().__init__(parent, reader, parser)
        self.kind: str = ""
        self.size: int = 0
        self.pairs: bool = False
