"""Inspect Java roots, handle edges, class provenance and primitive byte ranges."""

from __future__ import annotations

from typing import Iterator

import thirdparty.pparse.lib as pparse
from thirdparty.pparse.lazy.java_serialization import MODULE, layout
from thirdparty.pparse.lib.derive import source_window
from thirdparty.pparse.view.base import View


class JavaSerialization(View):
    PARSER_MODULE = MODULE
    RESULT_KEY = "java_serialization"
    DEFAULT_NAME = "data.ser"

    def __init__(
        self, extraction: pparse.BytesExtraction | None = None, tolerant: bool = True, collection_profile: bool = False,
    ) -> None:
        super().__init__(extraction, tolerant=tolerant)
        self.collection_profile = collection_profile

    def parser_options(self, fname: str) -> dict:
        return {"collection_profile": self.collection_profile}

    @property
    def records(self) -> list[dict]:
        return self.root_node()._value["records"]

    def roots(self) -> Iterator[dict]:
        for ident in self.root_node()._value["roots"]:
            yield self.records[ident]

    def descriptors(self) -> Iterator[dict]:
        return (record for record in self.records if record["type"] == "descriptor")

    def references(self) -> Iterator[tuple[int, int]]:
        for ident, record in enumerate(self.records):
            if record["type"] == "reference":
                yield ident, record["target"]

    def payload(self, ident: int) -> pparse.Range:
        record = self.records[ident]
        span = record.get("primitive") or record["payload"]
        data, origin, _ = source_window(self._extraction)
        return pparse.Range(data.open(origin + span["offset"]), span["length"])

    def string(self, ident: int) -> str:
        record = self.records[ident]
        if record["type"] == "reference":
            record = self.records[record["target"]]
            ident = self.records[ident]["target"]
        if record["type"] not in ("string", "long_string"):
            raise ValueError("record is not a Java string")
        if "text" in record:
            return record["text"]
        reader = self.payload(ident)
        return layout.modified_utf8(bytes(reader.peek(reader.length())))

    def coverage(self) -> dict:
        root = self.root_node()
        _, origin, size = source_window(self._extraction)
        interpreted = root.ctx().tell() - origin
        regions = [record["opaque"] for record in self.records if "opaque" in record]
        interpreted -= sum(region["length"] for region in regions)
        suffix = root._value.get("opaque_suffix")
        if suffix is not None:
            regions.append(suffix)
        elif size is not None and root.ctx().tell() - origin < size:
            regions.append(dict(kind="opaque", name="pending Java stream", offset=root.ctx().tell() - origin,
                                length=size - (root.ctx().tell() - origin), evidence="incomplete token or data"))
        return dict(size=size, interpreted=interpreted, regions=regions)
