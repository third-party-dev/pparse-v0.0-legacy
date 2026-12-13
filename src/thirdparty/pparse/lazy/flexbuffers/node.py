from __future__ import annotations

from typing import List, Optional

import thirdparty.pparse.lib as pparse


class NodeContext(pparse.NodeContext):
    """Context of a FlexBuffers node. Offsets are relative to the start of the buffer.

    Attributes:
        kind: ``root``, ``vector``, ``map``, ``typed``, ``string``, ``blob``,
            ``key``, ``indirect`` or ``invalid``.
        ftype: Type code.
        byte_width: Width at the target.
        target: Offset of the target.
        count: Elements of a vector or typed vector; of a map, its stored size.
        size: Payload bytes of a string, blob or key (-1: not read yet).
        index: Next element to decode; of a map's key node, its entry number.
        keys_target, keys_width, keys_count: A map's keys vector (stored size).
        key_ref_info: ``[key value, key Node]`` for each map entry, in entry order.
    """

    XML_FIELDS = (
        "kind",
        "ftype",
        "byte_width",
        "target",
        "count",
        "size",
        "index",
        "keys_target",
        "keys_width",
        "keys_count",
        "key_ref_info",
    )


    def __init__(self, parent: Optional[pparse.Node], reader: pparse.Reader, parser: pparse.Parser) -> None:
        super().__init__(parent, reader, parser)
        self.kind: str = "root"
        self.ftype: int = 0
        self.byte_width: int = 0
        self.target: int = 0
        self.count: int = 0
        self.size: int = -1
        self.index: int = 0
        self.keys_target: int = 0
        self.keys_width: int = 0
        self.keys_count: int = 0
        self.key_ref_info: List = []
