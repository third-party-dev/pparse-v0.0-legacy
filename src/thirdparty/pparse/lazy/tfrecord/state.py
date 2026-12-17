"""Resumable TFRecord framing and bounded checksum validation."""

from __future__ import annotations

import struct

import thirdparty.pparse.lib as pparse
from thirdparty.pparse.lazy.tfrecord import event
from thirdparty.pparse.lib.crc32c import crc32c, mask_crc32c

HEADER = 12
TRAILER = 4
PROBE_BYTES = 4096
MAX_RECORD_BYTES = 1 << 30
CHECKSUM_BYTES = 16 << 20
CHUNK = 64 << 10


def length_from_header(header: bytes) -> int | None:
    length, checksum = struct.unpack("<QI", header)
    return length if mask_crc32c(crc32c(header[:8])) == checksum else None


def region(kind: str, name: str, offset: int, length: int, evidence: str) -> dict:
    return dict(kind=kind, name=name, offset=offset, length=length, evidence=evidence)


def available_end(reader: pparse.Range) -> int:
    end = reader.start() + reader.known_length()
    if reader.is_pending():
        # SplicedData tracks written bytes in length before it finalizes.
        return max(end, reader.data().length or 0)
    return end


class TfRecordState(pparse.State):
    """Base class for TFRecord parser states."""


class TfRecordComplete(TfRecordState, pparse.CompleteState):
    """Terminal state."""


class TfRecordHeader(TfRecordState):
    def parse_data(self, node: pparse.Node) -> int:
        ctx = node.ctx()
        reader = ctx.reader()
        origin = reader.start()
        offset = reader.tell() - origin
        root = node._value
        available = max(0, available_end(reader) - reader.tell())
        root["pending"] = None
        try:
            header = ctx.peek(HEADER)
        except pparse.EndOfDataException:
            root["pending"] = region("opaque", "partial header", offset, available, "incomplete input")
            raise
        if not header and reader.final_length() is not None and not available:
            ctx._next_state(TfRecordComplete)
            return pparse.ASCEND
        if len(header) < HEADER:
            root["pending"] = region("opaque", "partial header", offset, len(header), "incomplete input")
            raise ctx.not_enough(HEADER, len(header), "TFRecord header")
        length = length_from_header(header)
        if length is None or length > ctx.parser().max_record_bytes:
            evidence = "length CRC32C mismatch" if length is None else "record size exceeds limit"
            root["opaque_suffix"] = region("opaque", "untrusted suffix", offset, available, evidence)
            ctx._next_state(TfRecordComplete)
            return pparse.ASCEND
        payload = region("opaque", "payload", offset + HEADER, length, "verified length CRC32C")
        record = dict(
            ordinal=len(root["records"]),
            offset=offset,
            length=length + HEADER + TRAILER,
            header={"offset": offset, "length": HEADER, "crc32c": int.from_bytes(header[8:], "little")},
            payload=payload,
            trailer={"offset": offset + HEADER + length, "length": TRAILER},
            checksum="unverified",
        )
        ctx.skip(HEADER)
        root["records"].append(
            ctx.parser().new_node(node, value=record, state=TfRecordTrailer, queue=True, required=True)
        )
        return pparse.AGAIN


class TfRecordTrailer(TfRecordState):
    def parse_data(self, node: pparse.Node) -> int:
        ctx = node.ctx()
        parent = ctx.parent()
        parent_ctx = parent.ctx()
        root = parent._value
        record = node._value
        origin = parent_ctx.reader().start()
        payload = record["payload"]
        start = origin + payload["offset"]
        length = payload["length"]
        end = start + length
        source = ctx.reader().dup()
        source.seek(end)
        try:
            trailer = source.peek(TRAILER) if source.tell() == end else b""
        except pparse.EndOfDataException:
            self._pending(root, ctx.reader(), origin, start, end)
            raise
        if len(trailer) != TRAILER:
            self._pending(root, ctx.reader(), origin, start, end)
            available = max(0, available_end(ctx.reader()) - start)
            raise ctx.not_enough(length + TRAILER, available, "TFRecord payload and trailer")

        stored_crc = int.from_bytes(trailer, "little")
        budget = ctx.parser().checksum_bytes - root["checksum_bytes"]
        check = length <= budget or (record["ordinal"] == 0 and length <= PROBE_BYTES - HEADER - TRAILER)
        if check:
            checksum = 0
            source.seek(start)
            for offset in range(0, length, CHUNK):
                size = min(CHUNK, length - offset)
                data = source.read(size)
                if len(data) != size:
                    raise ctx.not_enough(size, len(data), "TFRecord checksum bytes")
                checksum = crc32c(data, checksum)
            record["checksum"] = "verified" if mask_crc32c(checksum) == stored_crc else "mismatch"
            root["checksum_bytes"] += length
            if record["checksum"] == "verified" and (root["event_version"] or record["ordinal"] == 0):
                self._event(root, record, pparse.Range(ctx.reader(), length), origin)

        record["trailer"]["crc32c"] = stored_crc
        root["pending"] = None
        parent_ctx.seek(end + TRAILER)
        ctx.seek(end + TRAILER)
        ctx._next_state(TfRecordComplete)
        return pparse.ASCEND

    @staticmethod
    def _pending(root: dict, reader: pparse.Range, origin: int, start: int, end: int) -> None:
        limit = available_end(reader)
        name = "partial payload" if limit < end else "partial trailer"
        offset = start if limit < end else end
        root["pending"] = region("opaque", name, offset - origin, max(0, limit - offset), "incomplete input")

    @staticmethod
    def _event(root: dict, record: dict, reader: pparse.Range, origin: int) -> None:
        try:
            metadata = event.metadata(reader, origin)
        except (ValueError, struct.error, pparse.EndOfDataException):
            return
        if record["ordinal"] == 0:
            root["event_version"] = metadata.get("version")
        if root["event_version"]:
            record["event"] = metadata
