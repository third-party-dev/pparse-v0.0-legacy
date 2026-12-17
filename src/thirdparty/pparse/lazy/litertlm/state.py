"""Fixed prefix and section directory (FORMAT-litertlm.md)."""

from __future__ import annotations

import struct

import thirdparty.pparse.lib as pparse
from thirdparty.pparse.lazy.flatbuffers import configure_pparser as flatbuffers
from thirdparty.pparse.lib.derive import SourceWindow, derive_field

MAGIC = b"LITERTLM"
HEADER = struct.Struct("<8s4IQ")
BLOCK_SIZE = 1 << 14
MAX_TOKENIZER_SIZE = 1 << 30
PROTO_TYPES = {
    "LlmMetadataProto": "LlmMetadata",
    "EmbeddingMetadataProto": "EmbeddingMetadata",
    "ExecutorMetadataProto": "ExecutorMetadata",
    "Text2SpeechMetadataProto": "Text2SpeechMetadata",
    "Speech2TextMetadataProto": "Speech2TextMetadata",
    "Text2ImageMetadataProto": "Text2ImageMetadata",
    "Any2AnyMetadataProto": "Any2AnyMetadata",
}


def protobuf_options(message: str) -> dict:
    return {
        "pkg_namespace": "thirdparty.pparse.data",
        "relative_path": "proto/litertlm/metadata.pb",
        "init_msgtype": f".litert.lm.proto.{message}",
        "strict_bounds": True,
    }


SECTION_SUFFIXES = {
    "TFLiteModel": ".tflite",
    "SP_Tokenizer": ".sentencepiece.model",
    "TFLiteWeights": ".weights",
    "HF_Tokenizer_Zlib": ".json.zlib",
}


class LiteRtLmState(pparse.State):
    """Base state for LiteRT-LM."""


class LiteRtLmComplete(LiteRtLmState, pparse.CompleteState):
    """Terminal state."""


class LiteRtLmHeader(LiteRtLmState):
    def parse_data(self, node: pparse.Node) -> int:
        ctx = node.ctx()
        magic, major, minor, patch, reserved, header_end = ctx.peek_unpack(HEADER.format, "LiteRT-LM prefix")
        if magic != MAGIC or not HEADER.size + 8 <= header_end <= BLOCK_SIZE:
            raise pparse.UnsupportedFormatException("Invalid LiteRT-LM prefix")
        header = ctx.peek_exact(header_end, "LiteRT-LM header")
        (root_offset,) = struct.unpack_from("<I", header, HEADER.size)
        if root_offset < 4 or root_offset % 4 or HEADER.size + root_offset + 4 > header_end:
            raise pparse.UnsupportedFormatException("Invalid LiteRT-LM metadata root offset")

        node._value.update(version=[major, minor, patch], reserved=reserved, header_end=header_end)
        if major != 1:
            # Later major versions can change the metadata schema.
            size = SourceWindow(ctx.parser().source()).remaining(node.tell() + HEADER.size)
            node._value["regions"] = [
                {
                    "kind": "opaque",
                    "name": "unknown version body",
                    "offset": HEADER.size,
                    "length": size,
                    "evidence": f"unsupported major version {major}",
                }
            ]
            ctx._next_state(LiteRtLmComplete)
            return pparse.ASCEND

        source = ctx.parser().source()
        window = SourceWindow(source)
        metadata = _slice(source, window, "header.flatbuffers", HEADER.size, header_end - HEADER.size)
        schema = flatbuffers(
            pkg_namespace="thirdparty.pparse.data", relative_path="fbs/litertlm/schema.json", required_children=True
        )
        child = schema(metadata, "litertlm_header").new_result_root(parent=node)
        node._value["header"] = child
        ctx.queue(child, required=True)
        ctx._next_state(LiteRtLmSections)
        return pparse.AGAIN


def _slice(source: pparse.Extraction, window: SourceWindow, name: str, offset: int, length: int) -> pparse.Extraction:
    absolute = window.start + offset
    return pparse.BytesExtraction.child_of(
        source, f"{source.name()}/{name}", pparse.Range(window.data.open(absolute), length)
    )


def _items(vector: pparse.Node | None) -> list[dict]:
    if vector is None:
        return []
    result = []
    for child in vector.value:
        item = child.value
        kind = item.get("value_type")
        value = None
        if kind is not None:
            schema = kind.ctx().type_desc()["name"].rsplit(".", 1)[-1]
            default = False if schema == "Bool" else (None if schema == "StringValue" else 0)
            value = kind.value.get("value", default)
        result.append({"key": item.get("key"), "value": value})
    return result


def _gap(window: SourceWindow, start: int, end: int) -> dict:
    length = end - start
    value = {
        "kind": "opaque",
        "name": "unassigned gap",
        "offset": start,
        "length": length,
        "evidence": "outside declared section ranges",
    }
    if length <= BLOCK_SIZE and end % BLOCK_SIZE == 0:
        data = window.read(window.start + start, length)
        if len(data) == length and not any(data):
            value.update(
                kind="padding",
                name="block alignment",
                fill=0,
                alignment=BLOCK_SIZE,
                evidence="zero fill to next 16 KiB boundary",
            )
    return value


class LiteRtLmSections(LiteRtLmState):
    def parse_data(self, node: pparse.Node) -> int:
        ctx = node.ctx()
        source = ctx.parser().source()
        window = SourceWindow(source)
        header = node._value["header"]
        table = header.value["root_table"].value
        section_metadata = table.get("section_metadata")
        if section_metadata is None or "objects" not in section_metadata.value.value:
            raise pparse.UnsupportedFormatException("LiteRT-LM section directory is missing")
        objects = section_metadata.value.value["objects"].value
        schema = header.ctx().parser().schema
        enum = next(item for item in schema.enums if item["name"].endswith(".AnySectionDataType"))
        section_types = {item["value"]: item["name"] for item in enum["values"]}

        sections = []
        for index, entry in enumerate(objects):
            fields = entry.value
            start, end = fields.get("begin_offset", 0), fields.get("end_offset", 0)
            type_id = fields.get("data_type", 0)
            name = section_types.get(type_id, f"section_type_{type_id}")
            sections.append(
                {
                    "index": index,
                    "type": name,
                    "type_id": type_id,
                    "offset": start,
                    "length": end - start,
                    "items": _items(fields.get("items")),
                    "child": None,
                }
            )

        size = window.remaining(window.start)
        cursor = node._value["header_end"]
        regions = []
        for section in sorted(sections, key=lambda sec: (sec["offset"], sec["length"])):
            offset, length = section["offset"], section["length"]
            if offset < cursor or length < 0:
                raise pparse.UnsupportedFormatException("LiteRT-LM ranges overlap or run backwards")
            if length and not window.read(window.start + offset + length - 1, 1):
                raise ctx.not_enough(length, 0, "LiteRT-LM section payload")
            if not length and size is not None and offset > size:
                raise pparse.UnsupportedFormatException("Empty LiteRT-LM section lies beyond EOF")
            if offset > cursor:
                regions.append(_gap(window, cursor, offset))
            cursor = offset + length
        if size is not None and cursor < size:
            regions.append(_gap(window, cursor, size))

        metadata = table.get("system_metadata")
        node._value["metadata"] = _items(metadata.value.value.get("entries")) if metadata is not None else []
        for section in sections:
            self._publish(source, window, section, regions)
        node._value.update(sections=sections, regions=sorted(regions, key=lambda region: region["offset"]))
        ctx._next_state(LiteRtLmComplete)
        return pparse.ASCEND

    @staticmethod
    def _publish(source, window, section, regions):
        name, index, offset, length = (section[key] for key in ("type", "index", "offset", "length"))
        proto = PROTO_TYPES.get(name)
        suffix = ".pb" if proto is not None else SECTION_SUFFIXES.get(name, ".bin")
        child_name = f"{index:03d}-{name}{suffix}"
        section["child"] = len(source.children())
        child = _slice(source, window, child_name, offset, length)
        if name == "HF_Tokenizer_Zlib":
            prefix_size = 8
            if length > prefix_size:
                start = window.start + offset
                decoded_length = int.from_bytes(window.read(start, prefix_size), "little")
                section["decoded_length"] = decoded_length
                if 0 < decoded_length <= MAX_TOKENIZER_SIZE:
                    compressed = pparse.Range(window.data.open(start + prefix_size), length - prefix_size)
                    derive_field(
                        child, "zlib", compressed, decoded_length, name=f"{source.name()}/{index:03d}-tokenizer.json"
                    )
                    return
            regions.append(
                {
                    "kind": "opaque",
                    "name": name,
                    "offset": offset,
                    "length": length,
                    "evidence": "invalid tokenizer length prefix",
                }
            )
        elif name not in SECTION_SUFFIXES and proto is None:
            regions.append(
                {
                    "kind": "opaque",
                    "name": name,
                    "offset": offset,
                    "length": length,
                    "evidence": "section payload has no selected schema",
                }
            )
