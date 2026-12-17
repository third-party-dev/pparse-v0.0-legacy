"""OCDBT envelope validation and a bounded logical body state."""

from __future__ import annotations

import thirdparty.pparse.lib as pparse
from thirdparty.pparse.lazy.tensorstore_ocdbt import layout
from thirdparty.pparse.lib.codecs import UnknownCodecError
from thirdparty.pparse.lib.crc32c import crc32c
from thirdparty.pparse.lib.derive import SourceWindow

CHUNK = 64 << 10


class OcdbtState(pparse.State):
    """Base class for OCDBT object states."""


class OcdbtComplete(OcdbtState, pparse.CompleteState):
    """Terminal state."""


class OcdbtHeader(OcdbtState):
    def parse_data(self, node: pparse.Node) -> int:
        ctx = node.ctx()
        try:
            header = layout.header(bytes(ctx.peek(layout.HEADER_MAX)))
        except ValueError as error:
            raise pparse.UnsupportedFormatException(str(error)) from error
        parser = ctx.parser()
        if header["size"] > parser.max_object_bytes:
            raise pparse.UnsupportedFormatException("OCDBT object exceeds stored byte budget")
        if parser.expected_kind and header["kind"] != parser.expected_kind:
            raise pparse.UnsupportedFormatException("OCDBT referenced object has unexpected kind")
        size, width = header["size"], header["header_length"]
        node._value.update(header)
        node._value.update(
            header=dict(offset=0, length=width),
            body=dict(offset=width, length=size - width - layout.CRC_SIZE),
            trailer=dict(offset=size - layout.CRC_SIZE, length=layout.CRC_SIZE),
            checksum="unverified",
        )
        ctx._next_state(OcdbtVerify)
        return pparse.AGAIN


class OcdbtVerify(OcdbtState):
    def parse_data(self, node: pparse.Node) -> int:
        ctx = node.ctx()
        parser = ctx.parser()
        source = parser.source()
        window = SourceWindow(source)
        obj = node._value
        size = obj["size"]
        end = window.end()
        if obj["kind"] == "manifest" and end is not None and end > window.start + size:
            return self._opaque(node, "manifest has bytes outside its declared envelope")
        trailer_at = size - layout.CRC_SIZE
        trailer = window.read(window.start + trailer_at, layout.CRC_SIZE)
        if len(trailer) < layout.CRC_SIZE:
            raise ctx.not_enough(size, max(0, (end or window.start) - window.start), "OCDBT object")
        stored = int.from_bytes(trailer, "little")
        checksum = 0
        for offset in range(0, trailer_at, CHUNK):
            length = min(CHUNK, trailer_at - offset)
            data = window.read(window.start + offset, length)
            if len(data) != length:
                raise ctx.not_enough(length, len(data), "OCDBT stored checksum bytes")
            checksum = crc32c(data, checksum)
        obj["trailer"]["crc32c"] = stored
        obj["checksum"] = "verified" if checksum == stored else "mismatch"
        if checksum != stored:
            return self._opaque(node, "stored CRC32C mismatch")
        if obj["version"] != 0:
            return self._opaque(node, "unsupported OCDBT envelope version")
        span = obj["body"]
        start, length = window.start + span["offset"], span["length"]
        if obj["codec"] == 0:
            if length > parser.max_decoded_bytes:
                return self._opaque(node, "OCDBT body exceeds decoded byte limit")
            reader = pparse.Range(window.data.open(start), length)
        elif obj["codec"] == 1:
            try:
                data = pparse.DerivedData(window.data, "zstd", start, length, None)
                data.open().peek(parser.max_decoded_bytes + 1)
                if data.length is None or data.length > parser.max_decoded_bytes:
                    return self._opaque(node, "OCDBT body exceeds decoded byte limit")
                if data.source_used != length:
                    return self._opaque(node, "trailing bytes in the stored OCDBT frame")
                reader = pparse.Range(data.open(), data.length)
            except (UnknownCodecError, ValueError, pparse.UnsupportedFormatException, pparse.EndOfDataException) as error:
                return self._opaque(node, f"Zstandard body unavailable: {error}")
            name = f"ocdbt-body-{span['offset']:x}"
            pparse.BytesExtraction.child_of(
                source, name, reader, provenance=pparse.Derived(source, "zstd", start, length),
            )
            span["decoded_name"] = name
            span["decoded_length"] = data.length
        else:
            return self._opaque(node, "unsupported OCDBT body codec")
        obj["layout"] = parser.new_node(
            node, value={"kind": obj["kind"]}, state=OcdbtBody, reader=reader, queue=True, required=True,
        )
        ctx._next_state(OcdbtComplete)
        return pparse.ASCEND

    @staticmethod
    def _opaque(node: pparse.Node, evidence: str) -> int:
        obj = node._value
        obj["opaque"] = dict(obj["body"], kind="opaque", name="object body", evidence=evidence)
        node.ctx()._next_state(OcdbtComplete)
        return pparse.ASCEND


class OcdbtBody(OcdbtState):
    def parse_data(self, node: pparse.Node) -> int:
        ctx = node.ctx()
        try:
            node._value.update(layout.parse(ctx.reader(), node._value["kind"]))
        except ValueError as error:
            node._value["invalid"] = str(error)
        ctx._next_state(OcdbtComplete)
        return pparse.ASCEND
