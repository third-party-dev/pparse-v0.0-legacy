"""View ordered key/value entries in a sorted-string table."""

from __future__ import annotations

from typing import Iterator

import thirdparty.pparse.lib as pparse
from thirdparty.pparse.lazy.tf_table import MODULE, layout
from thirdparty.pparse.lib.derive import source_window
from thirdparty.pparse.view.base import View


class TfTable(View):
    PARSER_MODULE = MODULE
    RESULT_KEY = "tf_table"
    DEFAULT_NAME = "data.sst"

    def blocks(self) -> Iterator[dict]:
        """Yield located block records, including unknown and corrupt blocks."""
        root = self.root_node()._value
        for name in ("metaindex", "index"):
            if name in root:
                yield root[name].value
        for node in root["blocks"]:
            yield node.value

    def entries(self) -> Iterator[tuple[bytes, pparse.Range]]:
        """Yield data keys and bounded value readers."""
        extraction = self._extraction
        decoded = {child.name(): child for child in extraction.children()}
        for block in self.blocks():
            if block["name"] != "data" or "body" not in block:
                continue
            body = block["body"].value
            source = decoded.get(body["decoded"], extraction)
            data, base, _ = source_window(source)
            for entry in body["entries"]:
                span = entry["value"]
                yield entry["key"], pparse.Range(data.open(base + span["offset"]), span["length"])

    def checkpoint(self):
        """Interpret coherent TensorFlow checkpoint metadata on demand."""
        from thirdparty.pparse.view.tf_checkpoint import Checkpoint

        return Checkpoint.from_table(self)

    def coverage(self) -> dict:
        """Account for physical table spans, tracking decoded spans separately."""
        root = self.root_node()._value
        if "footer" not in root:
            return {}
        footer = root["footer"]
        spans = [(footer["offset"], footer["length"])]
        opaque = []
        decoded = {}
        understood = footer["length"]
        for block in self.blocks():
            size, offset = block["size"], block["offset"]
            spans.append((offset, size + layout.TRAILER))
            understood += layout.TRAILER
            if "opaque" in block:
                opaque.append(block["opaque"])
                continue
            body = block["body"].value
            if body["decoded"] is not None:
                length = block["body"].ctx().reader().length()
                known, remainder = self._coverage_body(body, length)
                decoded[body["decoded"]] = dict(size=length, framing_and_keys=known, opaque=remainder)
                opaque.append(self._opaque(offset, size, "stored compressed bytes"))
            else:
                known, remainder = self._coverage_body(body, size)
                understood += known
                opaque.extend(remainder)
        cursor = 0
        for offset, length in sorted(spans):
            if offset > cursor:
                opaque.append(self._opaque(cursor, offset - cursor, "no block handle references these bytes"))
            cursor = max(cursor, offset + length)
        return {
            "size": root["size"], "framing_and_keys": understood,
            "opaque": sorted(opaque, key=lambda span: span["offset"]), "decoded": decoded,
        }

    @staticmethod
    def _opaque(offset: int, length: int, evidence: str) -> dict:
        return dict(kind="opaque", name="table bytes", offset=offset, length=length, evidence=evidence)

    def _coverage_body(self, body: dict, size: int) -> tuple[int, list]:
        opaque = []
        cursor = origin = body["offset"]
        for entry in body["entries"]:
            span = entry["value"]
            if span["length"] and not span.get("block_handle"):
                opaque.append(self._opaque(span["offset"], span["length"], "application value"))
            cursor = entry["offset"] + entry["length"]
        limit = origin + body.get("restart_offset", size)
        if cursor < limit:
            opaque.append(self._opaque(cursor, limit - cursor, "unparsed block suffix"))
        return size - sum(span["length"] for span in opaque), opaque
