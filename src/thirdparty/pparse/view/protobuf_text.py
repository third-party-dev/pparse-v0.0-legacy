"""Field access for schema-free protobuf text messages."""

from __future__ import annotations

from typing import Iterator, Optional

import thirdparty.pparse.lib as pparse
from thirdparty.pparse.view.base import View


class ProtobufText(View):
    """Access parsed fields with occurrence order, scalar kinds and original spelling."""

    PARSER_MODULE = "thirdparty.pparse.lazy.protobuf_text"
    RESULT_KEY = "protobuf_text"
    DEFAULT_NAME = "unnamed.pbtxt"

    def fields(self, name: Optional[str] = None, message: Optional[pparse.Node] = None) -> Iterator[dict]:
        """Yield field records from the root or a nested message, optionally by name."""
        if message is None:
            message = self.root_node()
        for record in message.value:
            if name is None or record.get("name") == name:
                yield record

    def to_python(self) -> list[dict]:
        """Replace child nodes with plain lists, keeping order, kinds and offsets."""
        out: list[dict] = []
        work = [(self.root_node().value, out)]
        while work:
            records, target = work.pop()
            for record in records:
                item = dict(record)
                target.append(item)
                value = record["value"]
                if isinstance(value, pparse.Node):
                    contents: list[dict] = []
                    item["value"] = contents
                    work.append((value.value, contents))
        return out
