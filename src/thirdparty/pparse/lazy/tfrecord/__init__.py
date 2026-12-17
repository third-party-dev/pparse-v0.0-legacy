"""TFRecord framing with lazy payload ranges and TensorBoard Event provenance."""

from __future__ import annotations

import os
from typing import Any, Iterator

import thirdparty.pparse.lib as pparse
from thirdparty.pparse.lazy.tfrecord import event
from thirdparty.pparse.lazy.tfrecord.state import (
    CHECKSUM_BYTES,
    HEADER,
    MAX_RECORD_BYTES,
    PROBE_BYTES,
    TRAILER,
    TfRecordHeader,
    TfRecordState,
    length_from_header,
)
from thirdparty.pparse.lib.container import Container, EntryDesc, sample_reader
from thirdparty.pparse.lib.crc32c import crc32c, mask_crc32c
from thirdparty.pparse.lib.derive import source_window
from thirdparty.pparse.lib.identify import PROBE_HEAD, PROBE_TAIL, LoadPolicy, Match, ParserInfo, ProbeInput, Rank

MODULE = "thirdparty.pparse.lazy.tfrecord"
EXTENSIONS = (".tfrecord", ".tfrecords", ".tfrec", ".tfevents")


def _named(name: str) -> bool:
    name = os.path.basename(name).lower()
    return name.endswith(EXTENSIONS) or name.startswith("events.out.tfevents.")


def probe(sample: ProbeInput) -> Match | None:
    head = sample.head[:PROBE_BYTES]
    weak = Match(Rank.EXTENSION, "TFRecord filename", "TFRecord") if _named(sample.name) else None
    if len(head) < HEADER:
        return weak
    length = length_from_header(head[:HEADER])
    if length is None or length > MAX_RECORD_BYTES:
        return None
    total = HEADER + length + TRAILER
    if sample.size is not None and sample.size < total:
        return weak
    if len(head) >= total:
        payload = head[HEADER:total - TRAILER]
        if mask_crc32c(crc32c(payload)) != int.from_bytes(head[total - TRAILER:total], "little"):
            return None
        version = event.version_from_bytes(payload) if length else None
        if version is not None:
            return Match(Rank.STRUCTURE, "verified TFRecord frame and Event marker", f"TensorBoard Event v{version}")
        return Match(Rank.STRUCTURE, "verified TFRecord length and payload CRC32C", "TFRecord")
    if sample.size is not None:
        return Match(Rank.STRUCTURE, "verified TFRecord length CRC32C and bounded frame", "TFRecord")
    return weak


@pparse.parser_factory(MODULE)
def configure_pparser(
    max_record_bytes: int = MAX_RECORD_BYTES, checksum_bytes: int = CHECKSUM_BYTES,
) -> type[pparse.Parser]:
    if min(max_record_bytes, checksum_bytes) < 0:
        raise ValueError("TFRecord byte limits must be nonnegative")

    class Parser(pparse.Parser):
        def __init__(self, source: pparse.Extraction, id: str = "tfrecord") -> None:
            super().__init__(source, id, TfRecordState)
            self.max_record_bytes = max_record_bytes
            self.checksum_bytes = checksum_bytes

        @staticmethod
        def match_extension(fname: str) -> bool:
            return _named(fname)

        @staticmethod
        def match_magic(cursor: pparse.Cursor) -> bool:
            match = probe(ProbeInput("", "", None, cursor.peek(PROBE_BYTES)))
            return match is not None and match.rank == Rank.STRUCTURE

        def make_root_node(
            self, parent: pparse.Node | None = None, init_state: type[TfRecordState] = TfRecordHeader,
        ) -> pparse.Node:
            reader = self.source().open()
            if not isinstance(reader, pparse.Range):
                reader = pparse.Range.open_ended(reader)
            return self.new_node(
                parent, reader=reader, state=init_state,
                value=dict(records=[], checksum_bytes=0, event_version=None, pending=None),
            )

        @staticmethod
        def from_reader(reader: pparse.Reader, parent: Any = None, name: str = "data.tfrecord") -> pparse.Parser:
            return Parser(pparse.BytesExtraction.for_reader(name, reader, parent=parent))

    return Parser


class TfRecordGraphs(Container):
    """List graph ranges already discovered by the Event reader."""

    def entries(self, extraction: pparse.Extraction) -> Iterator[EntryDesc]:
        root = extraction.results().get("tfrecord")
        if root is None or not root.is_loaded() or not root._value["event_version"]:
            return
        for record in root._value["records"]:
            graph = record._value.get("event", {}).get("graph")
            if graph is not None:
                name = f'{record._value["ordinal"]}.{graph["name"]}.pb'
                yield EntryDesc(name, f"{extraction.name()}/{name}", graph["length"], key=graph["offset"])

    def sample(
        self, extraction: pparse.Extraction, entry: EntryDesc, head: int = PROBE_HEAD, tail: int = PROBE_TAIL,
    ) -> ProbeInput:
        return sample_reader(entry.name, entry.path, self._range(extraction, entry), entry.size, head, tail, MODULE)

    def read(self, extraction: pparse.Extraction, entry: EntryDesc, max_bytes: int) -> bytes:
        if entry.size > max_bytes:
            raise ValueError(f"{entry.name} is larger than {max_bytes} bytes")
        return bytes(self._range(extraction, entry).peek(entry.size))

    def open_entry(self, extraction: pparse.Extraction, entry: EntryDesc) -> pparse.BytesExtraction:
        return pparse.BytesExtraction.child_of(extraction, entry.name, self._range(extraction, entry))

    @staticmethod
    def _range(extraction: pparse.Extraction, entry: EntryDesc) -> pparse.Range:
        data, start, _ = source_window(extraction)
        return pparse.Range(data.open(start + entry.key), entry.size)


INFO = ParserInfo(
    MODULE, probe=probe, label="TFRecord", partial_ok=True,
    default_load=LoadPolicy("lazy", max_nodes=100_000), container=TfRecordGraphs(),
)


def register(registry: pparse.TypeRegistry) -> None:
    registry.register_parser(MODULE, configure_pparser, INFO)
    registry.register_type(TfRecordState)
