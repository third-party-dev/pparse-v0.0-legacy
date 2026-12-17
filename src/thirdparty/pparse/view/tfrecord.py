"""View TFRecord framing and open individual payloads on demand."""

from __future__ import annotations

import thirdparty.pparse.lib as pparse
from thirdparty.pparse.lazy.tfrecord import MODULE, TfRecordGraphs
from thirdparty.pparse.view.base import View


class TfRecord(View):
    PARSER_MODULE = MODULE
    RESULT_KEY = "tfrecord"
    DEFAULT_NAME = "data.tfrecord"

    @property
    def records(self) -> list[dict]:
        return [node._value for node in self.root_node()._value["records"]]

    def payload(self, ordinal: int) -> pparse.Range:
        """Return an independent reader bounded to one record's payload."""
        span = self.records[ordinal]["payload"]
        reader = self.root_node().ctx().reader().dup()
        reader.seek(reader.start() + span["offset"])
        return pparse.Range(reader, span["length"])

    def protobuf(self, ordinal: int, *, pb_path: str, message_type: str) -> pparse.Node:
        """Open a payload under an explicitly selected protobuf schema."""
        module = "thirdparty.pparse.lazy.protobuf"
        factory = pparse.default_registry().parser(module)
        parser = factory(pb_path=pb_path, init_msgtype=message_type, strict_bounds=True).from_reader(
            self.payload(ordinal), parent=self._extraction, name=f"{ordinal}.pb",
        )
        return parser.new_result_root()

    def graphs(self) -> list[pparse.BytesExtraction]:
        """Open graph slices identified in verified Event records."""
        container = TfRecordGraphs()
        existing = {child.name(): child for child in self._extraction.children()}
        return [
            existing.get(entry.name) or container.open_entry(self._extraction, entry)
            for entry in container.entries(self._extraction)
        ]

    def coverage(self) -> dict:
        """Report interpreted framing bytes and located opaque payload bytes."""
        root = self.root_node()._value
        complete = [record for record in self.records if "crc32c" in record["trailer"]]
        return {
            "framing_bytes": len(self.records) * 12 + len(complete) * 4,
            "payload_bytes": sum(record["payload"]["length"] for record in complete),
            "pending": root["pending"],
            "opaque_suffix": root.get("opaque_suffix"),
        }
