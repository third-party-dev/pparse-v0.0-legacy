from __future__ import annotations

from typing import Any, Dict, List, Optional

import thirdparty.pparse.lib as pparse


class NodeContext(pparse.NodeContext):
    """Context of an HDF5 node.

    Addresses are the file's own: they count from the base address (the
    signature's offset), not from the start of the data.

    Attributes:
        kind: ``""`` (the root), ``object`` (a group, dataset or committed
            datatype, at its object header), ``chunks`` (the chunk index of a
            dataset; the value is the list of its chunk nodes), ``chunk``,
            ``data`` (the bytes of a contiguous dataset) or ``value`` (an
            attribute value left unloaded).
        address: Where the node's structure or bytes start.
        size: Bytes of a ``chunk``, ``data`` or ``value`` node. XML resume can
            leave the node's reader longer than this.
        offset: Position of a chunk in the dataset, in elements.
        mask: Filter mask of a chunk: bit n set means filter n was not applied.
        text: A ``value`` node holds a string.
        regions: ``[name, address, length]`` of every structure read for this node.
        unsupported: ``[what, address, length]`` of what was found and not parsed.
        problems: What was wrong with this node's structures.
        work: Structures still to read (a stack; state of the walk).
        walk: Other state of the walk.
    """

    XML_FIELDS = (
        "kind",
        "address",
        "size",
        "offset",
        "mask",
        "text",
        "regions",
        "unsupported",
        "problems",
        "work",
        "walk",
    )


    def __init__(self, parent: Optional[pparse.Node], reader: pparse.Reader, parser: pparse.Parser) -> None:
        super().__init__(parent, reader, parser)
        self.kind: str = ""
        self.address: int = 0
        self.size: int = 0
        self.offset: List[int] = []
        self.mask: int = 0
        self.text: bool = False
        self.regions: List[List[Any]] = []
        self.unsupported: List[List[Any]] = []
        self.problems: List[str] = []
        self.work: List[List[Any]] = []
        self.walk: Dict[str, Any] = {}
