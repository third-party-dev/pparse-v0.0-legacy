#!/usr/bin/env python3

from __future__ import annotations

import logging
from typing import Any, Optional, Type

log = logging.getLogger(__name__)

import thirdparty.pparse.lib as pparse
from thirdparty.pparse.lib.identify import LoadPolicy, Match, ParserInfo, ProbeInput, Rank
from thirdparty.pparse.lazy.protobuf.meta import Protobuf, PbImport
from thirdparty.pparse.lazy.protobuf.node import NodeContext
from thirdparty.pparse.lazy.protobuf.state import ProtobufParsingTag, ProtobufParsingState


@pparse.parser_factory("thirdparty.pparse.lazy.protobuf")
def configure_pparser(**kwargs: Any) -> Type[pparse.Parser]:

    ext_list = []
    if 'ext_list' in kwargs:
        ext_list = kwargs['ext_list']

    # ``bytes`` fields longer than this are not read during the parse; the field's node stays
    # unloaded and re-loads from its own range (PLAN-checkpoints-3-paths §3).
    defer_bytes_option = int(kwargs.get('defer_bytes', 64 * 1024))

    init_msgtype = ""
    if 'init_msgtype' in kwargs:
        init_msgtype = kwargs['init_msgtype']

    # pkg_namespace = None
    # relative_path = None
    # Schema (a compiled FileDescriptorSet), from one of:
    # - pkg_namespace + relative_path: a package resource
    # - pb_path: a file system path
    proto = PbImport()
    if 'pkg_namespace' in kwargs and 'relative_path' in kwargs:
        from importlib import resources

        data_path = resources.files(kwargs['pkg_namespace'])
        proto = PbImport(data_path / kwargs['relative_path'])
    elif 'pb_path' in kwargs:
        proto = PbImport(kwargs['pb_path'])

    class Parser(pparse.Parser):
        CONTEXT_CLASS = NodeContext
        defer_bytes = defer_bytes_option


        @staticmethod
        def match_extension(fname: str) -> bool:
            if not fname:
                return False
            # for ext in ['.onnx']:
            for ext in ext_list:
                if fname.endswith(ext):
                    return True
            return False


        @staticmethod
        def match_magic(cursor: pparse.Cursor) -> bool:
            return False


        @staticmethod
        def from_reader(reader: pparse.Reader, parent: Optional[Any] = None, name: str = "data.pb") -> pparse.Parser:
            """Create a parser over ``reader``; with ``parent`` the extraction is linked as a child."""
            extraction = pparse.BytesExtraction.for_reader(name, reader, parent=parent)
            return Parser(extraction)


        def make_root_node(
            self, parent: Optional[pparse.Node] = None, init_state: Type[ProtobufParsingState] = ProtobufParsingTag
        ) -> pparse.Node:
            init_state = self._init_state_as_cls(init_state)

            root = pparse.Node(self._source.open(), self, default_value={}, parent=parent, ctx_class=NodeContext)
            root.ctx()._next_state(init_state)
            root.ctx()._type_desc = self.schema.by_type_name(init_msgtype)

            return root


        def __init__(self, source: pparse.Extraction, id: str = "protobuf") -> None:
            super().__init__(source, id, ProtobufParsingState)

            self.schema = proto

            # Initial node is a map of type '.onnx.ModelProto'
            # protobuf_type = proto.by_type_name('.onnx.ModelProto')
            # protobuf_type = self.schema.by_type_name(init_msgtype)

            # TODO: Consider adding hook for booking as the nodes are completed.
            # # def _node_complete_callable(parser, node_ctx, user_arg):
            # self._node_complete_callable = None
            # self._node_complete_arg = None


        def _parse_varint(self, ctx: pparse.NodeContext, peek: bool = False) -> tuple[int, int]:
            # Nothing moves unless the whole varint is available (resume-safe).
            value, size = ctx.peek_varint()
            if not peek:
                ctx.skip(size)
            return value, size


        def parse_varint(self, ctx: pparse.NodeContext) -> int:
            return self._parse_varint(ctx, False)[0]


        def peek_varint(self, ctx: pparse.NodeContext) -> tuple[int, int]:
            return self._parse_varint(ctx, True)


        def peek_varint_key(self, ctx: pparse.NodeContext) -> tuple[int, int, int, Optional[int]]:
            # Note: Key varints (by spec) ar always 32 bits (fields are 29 bits)
            current_pos = ctx.tell()
            try:
                value, key_length = self._parse_varint(ctx)
                wire_type = value & 0x7
                field_num = value >> 3
                value_length = None
                value_length_length = 0
                if wire_type == Protobuf.LEN:
                    value_length, value_length_length = self._parse_varint(ctx)
                meta_length = key_length + value_length_length
            finally:
                ctx.seek(current_pos)

            return wire_type, field_num, meta_length, value_length


        def parse_varint_key(self, ctx: pparse.NodeContext) -> tuple[int, int]:
            value = self.parse_varint(ctx)
            return (value & 0x7), (value >> 3)


        def parse_i32(self, ctx: pparse.NodeContext, peek: bool = False) -> int:
            return ctx.peek_int("u32") if peek else ctx.read_u32()


        def parse_i64(self, ctx: pparse.NodeContext, peek: bool = False) -> int:
            return ctx.peek_int("u64") if peek else ctx.read_u64()

    return Parser


ONNX_OPTIONS = {
    "ext_list": [".onnx"],
    "init_msgtype": ".onnx.ModelProto",
    "pkg_namespace": "thirdparty.pparse.data",
    "relative_path": "proto/onnx.pb",
}


def probe(sample: ProbeInput) -> Optional[Match]:
    """ONNX (protobuf has no magic): ``.onnx`` name, plus a plausible ``ModelProto`` start (field 1 varint)."""
    if sample.suffix != ".onnx":
        return None
    if sample.head[:1] == b"\x08" and b"\x12" in sample.head[:16]:
        return Match(Rank.MAGIC, "onnx name + ModelProto ir_version field", "ONNX model", ONNX_OPTIONS)
    return Match(Rank.EXTENSION, "extension .onnx", "ONNX model", ONNX_OPTIONS)


INFO = ParserInfo(
    "thirdparty.pparse.lazy.protobuf",
    probe=probe,
    label="protobuf (ONNX)",
    default_load=LoadPolicy("depth", max_depth=64),
    partial_ok=True,
)


def register(registry: pparse.TypeRegistry) -> None:
    """Register the protobuf parser and its classes with ``registry``."""
    registry.register_parser("thirdparty.pparse.lazy.protobuf", configure_pparser, INFO)
    registry.register_type(NodeContext)
    registry.register_type(ProtobufParsingState)
