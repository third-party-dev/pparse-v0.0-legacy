#!/usr/bin/env python3

from __future__ import annotations

import logging
from typing import Any, Optional

log = logging.getLogger(__name__)

# from thirdparty.pparse.lazy.protobuf import ProtobufParsingState, ProtobufParsingKey
import thirdparty.pparse.lib as pparse
from thirdparty.pparse.lib import NodeContext as BaseNodeContext


class NodeContext(BaseNodeContext):
    # _key / _type_desc / _field hold schema objects; they are stored as schema refs.
    # _field_end is the offset where the last LEN field ends, kept only when the data stopped short of it.
    XML_FIELDS = ("_key", "_type_desc", "_field", "_field_end")
    SCHEMA_FIELDS = ("_key", "_type_desc", "_field")


    def __init__(self, parent: Optional[pparse.Node], reader: pparse.Range, parser: pparse.Parser) -> None:
        if type(reader).__name__ != "Range":
            raise Exception("protobuf NodeContext reader must be a pparse.Range")
        super().__init__(parent, reader, parser)
        self._key: Any = None
        self._type_desc: Any = None
        self._field: Any = None
        self._field_end: Optional[int] = None


    def _xml_encode_field(self, name: str, value: Any) -> Any:
        if value is None or name not in self.SCHEMA_FIELDS:
            return value
        return self.parser().schema.ref(value)


    def _xml_decode_field(self, name: str, value: Any) -> Any:
        if value is None or name not in self.SCHEMA_FIELDS:
            return value
        return self.parser().schema.resolve(value)


    def type_desc(self) -> Any:
        return self._type_desc


    def key(self) -> Any:
        return self._key


    def set_key(self, field: Any) -> None:
        self._key = field
