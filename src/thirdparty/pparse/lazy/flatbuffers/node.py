#!/usr/bin/env python3

from __future__ import annotations

import logging
from typing import Any, Optional

log = logging.getLogger(__name__)

import thirdparty.pparse.lib as pparse
# from thirdparty.pparse.lib import NodeContext as BaseNodeContext


class NodeContext(pparse.NodeContext):
    XML_FIELDS = (
        "_type_desc",
        "_abs_off",
        "_fields_created",
        # Set by the table/vtable/union states:
        "_vtable_offset",
        "_vtable_size",
        "_table_size",
        "_field_count",
        "_field_offsets",
        "_fields",
        "_utype",
        "_utype_desc",
        "_enum",
        "_enum_desc",
    )
    # Fields holding schema descriptors (kept by reference; stored as schema refs).
    SCHEMA_FIELDS = ("_type_desc", "_utype_desc", "_enum", "_enum_desc")


    def __init__(self, parent: Optional[pparse.Node], reader: pparse.Reader, parser: pparse.Parser) -> None:
        super().__init__(parent, reader, parser)

        self._type_desc: Any = None
        self._abs_off: Optional[int] = None

        self._fields_created: bool = False


    def type_desc(self) -> Any:
        return self._type_desc


    def _xml_encode_field(self, name: str, value: Any) -> Any:
        if name in self.SCHEMA_FIELDS and value is not None:
            return self.parser().schema.ref(value)
        return value


    def _xml_decode_field(self, name: str, value: Any) -> Any:
        if name in self.SCHEMA_FIELDS and value is not None:
            return self.parser().schema.resolve(value)
        return value
