"""BigDL native model protobuf using the upstream descriptor."""

from __future__ import annotations

import re
from functools import lru_cache
from importlib.resources import files
from typing import Any, Optional

from google.protobuf import descriptor_pb2

import thirdparty.pparse.lib as pparse
from thirdparty.pparse.lazy.protobuf import configure_pparser as configure_protobuf
from thirdparty.pparse.lazy.protobuf.meta import Field, PbImport
from thirdparty.pparse.lazy.protobuf.node import NodeContext
from thirdparty.pparse.lazy.protobuf.state import (
    ProtobufParsingComplete,
    ProtobufParsingState,
    ProtobufParsingTag,
    ProtobufParsingWireTypeLen,
)
from thirdparty.pparse.lib.identify import PROBE_HEAD, LoadPolicy, Match, ParserInfo, ProbeInput, Rank

MODULE = "thirdparty.pparse.lazy.bigdl"
PACKAGE = ".com.intel.analytics.bigdl.serialization"
STORAGE_FIELDS = {
    2: (5, "float_data"),
    3: (1, "double_data"),
    4: (0, "bool_data"),
    5: (2, "string_data"),
    6: (0, "int_data"),
    7: (0, "long_data"),
    8: (2, "bytes_data"),
}


class BigDLSchema(PbImport):
    def process_pb2(self) -> None:
        # Include the dependency descriptors, notably google.protobuf.Any.
        descriptors = descriptor_pb2.FileDescriptorSet.FromString(self.pbpath.read_bytes())
        for source in descriptors.file:
            self.process_descriptor_proto(source.message_type, "." + source.package)


@lru_cache(maxsize=1)
def _schema() -> BigDLSchema:
    return BigDLSchema(files("thirdparty.pparse.data") / "proto" / "bigdl.pb")


def _scalar(field_type: int, value: int) -> int:
    if field_type == Field.TYPE_BOOL:
        return bool(value)
    if field_type in (Field.TYPE_INT32, Field.TYPE_INT64):
        bits = 32 if field_type == Field.TYPE_INT32 else 64
        value &= (1 << bits) - 1
        if value >> (bits - 1):
            value -= 1 << bits
    return value


class BigDLContext(NodeContext):
    XML_FIELDS = (*NodeContext.XML_FIELDS, "payload_length")
    payload_length = None

    def _next_state(self, state: type) -> None:
        if state is ProtobufParsingTag:
            state = BigDLTag
        elif state is ProtobufParsingWireTypeLen:
            state = BigDLPacked
        super()._next_state(state)


class BigDLPacked(ProtobufParsingWireTypeLen):
    def parse_data(self, node: pparse.Node) -> int:
        result = super().parse_data(node)
        field_type = node.ctx()._field.type
        if field_type in (Field.TYPE_INT32, Field.TYPE_INT64, Field.TYPE_BOOL):
            node._value = [_scalar(field_type, value) for value in node._value]
        return result


class BigDLStoragePayload(ProtobufParsingState):
    def parse_data(self, node: pparse.Node) -> int:
        ctx = node.ctx()
        length = ctx.payload_length if ctx.payload_length is not None else ctx.left()
        node._value = ctx.read_exact(length, "BigDL inline storage payload")
        ctx.finish(node, advance_parent=False)
        ctx._next_state(ProtobufParsingComplete)
        return pparse.ASCEND


class BigDLTag(ProtobufParsingTag):
    def _parse_field(self, node: pparse.Node) -> int:
        ctx = node.ctx()
        if not ctx.left():
            if ctx._field is None and not node._value.get("moduleType"):
                raise pparse.UnsupportedFormatException("BigDL model lacks a root moduleType")
            return super()._parse_field(node)
        if ctx._field_end is not None:
            return super()._parse_field(node)
        parser = ctx.parser()
        wire, field, prefix, length = parser.peek_varint_key(ctx)
        if length is not None and prefix + length > ctx.left():
            if ctx._field is not None:
                raise pparse.UnsupportedFormatException("BigDL field extends beyond its protobuf message")
            raise ctx.not_enough(prefix + length, ctx.left(), "BigDL protobuf field")

        lane = STORAGE_FIELDS.get(field) if ctx.type_desc().type_name() == PACKAGE + ".TensorStorage" else None
        if lane is None:
            parsed = super()._parse_field(node)
            descriptor = ctx.type_desc().by_id(field)
            if wire == 0 and descriptor is not None and descriptor.name in node._value:
                if descriptor.is_repeated():
                    values = node._value[descriptor.name]
                    values[-1] = _scalar(descriptor.type, values[-1])
                else:
                    node._value[descriptor.name] = _scalar(descriptor.type, node._value[descriptor.name])
            return parsed
        scalar_wire, name = lane
        if wire not in (2, scalar_wire):
            raise pparse.UnsupportedFormatException(f"Unexpected wire type for BigDL {name}")
        if length is None:
            if wire == 0:
                ctx.skip(prefix)
                length = ctx.peek_varint()[1]
                ctx.seek(ctx.tell() - prefix)
            else:
                length = 4 if wire == 5 else 8
        ctx.peek_exact(prefix, "BigDL storage tag")
        if prefix + length > ctx.left():
            raise pparse.UnsupportedFormatException(f"BigDL {name} crosses its storage envelope")
        ctx.skip(prefix)
        payload = parser.new_node(node, length=length, state=BigDLStoragePayload, payload_length=length)
        node._value.setdefault(name, []).append(payload)
        ctx.skip(length)
        return pparse.AGAIN


@pparse.parser_factory(MODULE)
def configure_pparser(**kwargs: Any) -> type:
    base = configure_protobuf(strict_bounds=True, defer_bytes=0)

    class Parser(base):
        CONTEXT_CLASS = BigDLContext

        def __init__(self, source: pparse.Extraction, id: str = "bigdl") -> None:
            super().__init__(source, id)
            self.schema = _schema()

        @staticmethod
        def match_extension(fname: str) -> bool:
            return bool(fname and fname.lower().endswith(".bigdl"))

        @staticmethod
        def match_magic(cursor: pparse.Cursor) -> bool:
            return _identify(cursor.peek(PROBE_HEAD)) is not None

        def make_root_node(self, parent: Optional[pparse.Node] = None, init_state: type = BigDLTag) -> pparse.Node:
            return self.new_node(
                parent,
                reader=self.source().open(),
                value={},
                state=init_state,
                _type_desc=self.schema.by_type_name(PACKAGE + ".BigDLModule"),
            )

    return Parser


_TYPE = re.compile(rb"com\.intel\.analytics\.bigdl\.[A-Za-z0-9_.$]+")
_VERSION = re.compile(rb"[0-9]+\.[0-9]+\.[0-9]+(?:[-+.][A-Za-z0-9.+_-]+)?")


def _varint(data: bytes, pos: int, end: int) -> tuple[int, int]:
    value = 0
    for shift in range(0, 70, 7):
        if pos == end:
            break
        byte = data[pos]
        pos += 1
        value |= (byte & 127) << shift
        if byte < 128:
            return value, pos
    raise ValueError("incomplete varint")


def _identify(data: bytes) -> Optional[str]:
    def module(start: int, end: int, depth: int) -> Optional[str]:
        qualified = False
        version = None
        child_version = None
        pos = start
        try:
            while pos < end:
                tag, pos = _varint(data, pos, end)
                field, wire = tag >> 3, tag & 7
                if not field:
                    break
                if wire == 2:
                    length, pos = _varint(data, pos, end)
                    stop = pos + length
                    if field == 2 and depth < 2 and pos < end:
                        child_version = child_version or module(pos, min(stop, end), depth + 1)
                    if stop > end:
                        break
                    if field == 7 and length <= 256:
                        qualified = bool(_TYPE.fullmatch(data[pos:stop]))
                    if field == 9 and length <= 64 and _VERSION.fullmatch(data[pos:stop]):
                        version = data[pos:stop].decode("ascii")
                    pos = stop
                elif wire == 0:
                    _, pos = _varint(data, pos, end)
                elif wire in (1, 5):
                    pos += 8 if wire == 1 else 4
                else:
                    break
        except ValueError:
            pass
        return version if qualified and version else child_version

    return module(0, len(data), 0)


def probe(sample: ProbeInput) -> Optional[Match]:
    version = _identify(sample.head[:PROBE_HEAD])
    if version:
        return Match(Rank.STRUCTURE, f"BigDL protobuf module, writer {version}", "BigDL model")
    if sample.suffix == ".bigdl":
        return Match(Rank.EXTENSION, "extension .bigdl", "BigDL model")
    return None


INFO = ParserInfo(MODULE, probe=probe, label="BigDL model", default_load=LoadPolicy("full"), partial_ok=True)


def register(registry: pparse.TypeRegistry) -> None:
    registry.register_parser(MODULE, configure_pparser, INFO)
    registry.register_type(BigDLContext)
