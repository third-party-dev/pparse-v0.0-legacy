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
        strict_bounds = bool(kwargs.get("strict_bounds", False))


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
            if init_msgtype:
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


PADDLE_PROGRAM_OPTIONS = {
    "ext_list": [".pdmodel"],
    "init_msgtype": ".paddle.framework.proto.ProgramDesc",
    "pkg_namespace": "thirdparty.pparse.data",
    "relative_path": "proto/paddle_framework.pb",
}

# A bare ``TensorDesc`` (the protobuf inside every Paddle DenseTensor record).
PADDLE_TENSOR_DESC_OPTIONS = {
    "init_msgtype": ".paddle.framework.proto.VarType.TensorDesc",
    "pkg_namespace": "thirdparty.pparse.data",
    "relative_path": "proto/paddle_framework.pb",
}

PADDLE_PROGRAM_NAMES = (".pdmodel", "__model__")

# SentencePiece ``.model``: one ``sentencepiece.ModelProto`` (docs/formats/FORMAT-sentencepiece.md).
SENTENCEPIECE_OPTIONS = {
    "ext_list": [".model"],
    "init_msgtype": ".sentencepiece.ModelProto",
    "pkg_namespace": "thirdparty.pparse.data",
    "relative_path": "proto/sentencepiece_model.pb",
}


XMODEL_OPTIONS = {
    "ext_list": [".xmodel"],
    "init_msgtype": ".serial_v2.Graph",
    "pkg_namespace": "thirdparty.pparse.data",
    "relative_path": "proto/xmodel.pb",
    "defer_bytes": 0,
}


def _xmodel_start(head: bytes, size: Optional[int]) -> bool:
    """Check the ordered XIR writer prefix (FORMAT-xmodel.md)."""
    def text_field(pos, tag):
        if head[pos : pos + 1] != bytes([tag]):
            return None
        length = _varint_at(head, pos + 1)
        if length is None:
            return None
        count, start = length
        end = start + count
        if not 0 < count <= 1024 or end > len(head):
            return None
        try:
            value = head[start:end].decode("utf-8")
        except UnicodeDecodeError:
            return None
        return (value, end) if value.isprintable() else None

    graph = text_field(0, 0x0A)
    if graph is None or head[graph[1] : graph[1] + 1] != b"\x2a":
        return False
    field = _varint_at(head, graph[1] + 1)
    if field is None:
        return False
    length, start = field
    end = start + length
    if size is not None and end > size:
        return False
    op_name = text_field(start, 0x0A)
    op_type = text_field(op_name[1], 0x12) if op_name else None
    if not op_type or op_type[1] >= end or op_type[0] not in {
        "data", "data-fix", "const", "const-fix", "upload", "download",
    }:
        return False
    offset = op_type[1]
    # Order of OPNode fields from the XIR writer. A v2 attribute is a map
    # entry with a string key and a submessage, not a v1 AttrValue.
    tag = head[offset : offset + 1]
    body = _varint_at(head, offset + 1)
    if body is None or body[1] + body[0] > end:
        return False
    length, start = body
    name = text_field(start, 0x0A)
    if name is None or name[1] > start + length:
        return False
    if tag == b"\x1a":
        return name[1] < start + length and head[name[1] : name[1] + 1] == b"\x12"
    return tag == b"\x2a"  # output tensor following a data op without attributes


def _varint_at(data: bytes, pos: int) -> Optional[tuple]:
    """``(value, next position)`` of the varint at ``pos``, or ``None`` if it is cut or longer than 10 bytes."""
    value = 0
    for i in range(10):
        if pos + i >= len(data):
            return None
        byte = data[pos + i]
        value |= (byte & 0x7F) << (7 * i)
        if not byte & 0x80:
            return value, pos + i + 1
    return None


def _paddle_program_start(head: bytes, size: Optional[int]) -> bool:
    """``ProgramDesc`` start: ``blocks`` (tag 0a, length fits the file) whose body begins ``idx`` (08) then ``parent_idx`` (10)."""
    if head[:1] != b"\x0a":
        return False
    length = _varint_at(head, 1)
    if length is None:
        return False
    body_len, body = length
    if body_len < 4 or (size is not None and body + body_len > size):
        return False
    if head[body : body + 1] != b"\x08":
        return False
    idx = _varint_at(head, body + 1)
    return idx is not None and head[idx[1] : idx[1] + 1] == b"\x10" and _varint_at(head, idx[1] + 1) is not None


def _paddle_version(head: bytes, size: Optional[int]) -> Optional[str]:
    """Decode ``ProgramDesc.version`` (``major.minor.patch``) when the whole file is in ``head``."""
    if size is None or size > len(head):
        return None
    pos = 0
    while pos < len(head):
        key = _varint_at(head, pos)
        if key is None:
            return None
        pos = key[1]
        wire = key[0] & 7
        if wire == 2:
            ln = _varint_at(head, pos)
            if ln is None:
                return None
            if key[0] >> 3 == 4 and head[ln[1] : ln[1] + 1] == b"\x08":
                value = _varint_at(head, ln[1] + 1)
                if value is None or value[0] >= 1 << 63:
                    return None
                v = value[0]
                return f"{v // 1_000_000}.{v // 1000 % 1000}.{v % 1000}"
            pos = ln[1] + ln[0]
        elif wire == 0:
            val = _varint_at(head, pos)
            if val is None:
                return None
            pos = val[1]
        else:
            return None
    return None


def _sentencepiece_pieces(head: bytes) -> int:
    """Number of whole leading ``ModelProto.pieces`` records in ``head`` (FORMAT-sentencepiece.md, Identification).

    Each record is ``0a <len>`` around ``piece`` (0a, non-empty UTF-8 string), an optional ``score`` (15 + 4 bytes) and
    an optional ``type`` (18, 1..6), in the writer's order and ending exactly at the record end. Returns ``-1`` when the
    walk stops at something that is neither a piece nor the ``trainer_spec`` tag (12) that follows the pieces, and ``0``
    when no piece starts the head; a record cut by the end of ``head`` is not counted.
    """
    pos = count = 0
    while pos < len(head):
        if head[pos] != 0x0A:
            return count if head[pos] == 0x12 else -1
        outer = _varint_at(head, pos + 1)
        if outer is None:
            return count
        body, end = outer[1], outer[1] + outer[0]
        if end > len(head):
            return count
        if outer[0] < 3 or head[body] != 0x0A:
            return -1
        text = _varint_at(head, body + 1)
        if text is None or text[0] == 0 or text[1] + text[0] > end:
            return -1
        try:
            head[text[1] : text[1] + text[0]].decode("utf-8")
        except UnicodeDecodeError:
            return -1
        at = text[1] + text[0]
        if head[at : at + 1] == b"\x15":
            at += 5
        if head[at : at + 1] == b"\x18":
            kind = _varint_at(head, at + 1)
            if kind is None or not 1 <= kind[0] <= 6:
                return -1
            at = kind[1]
        if at != end:
            return -1
        pos = end
        count += 1
    return count


def probe(sample: ProbeInput) -> Optional[Match]:
    """ONNX and Paddle ``ProgramDesc`` (protobuf has no magic): a name plus a plausible first field."""
    if sample.container == "thirdparty.pparse.lazy.litertlm" and sample.suffix == ".pb":
        from thirdparty.pparse.lazy.litertlm.state import PROTO_TYPES, protobuf_options

        _, _, section = sample.name.removesuffix(".pb").partition("-")
        message = PROTO_TYPES.get(section)
        if message is not None:
            return Match(Rank.STRUCTURE, f"LiteRT-LM {section} section", message, protobuf_options(message))
    if sample.container == "thirdparty.pparse.lazy.tfrecord":
        label = "MetaGraphDef" if sample.name.endswith(".MetaGraphDef.pb") else "GraphDef"
        return Match(Rank.STRUCTURE, "bounded TensorBoard Event field", label, {"strict_bounds": True})
    if (sample.container == "thirdparty.pparse.lazy.mlnet"
            and sample.name.endswith(".GraphDef.pb") and sample.head.startswith(b"\x0a")):
        return Match(Rank.STRUCTURE, "bounded ML.NET TFModel payload", "GraphDef", {"strict_bounds": True})
    if sample.suffix == ".pdmodel" or sample.name == "__model__":
        if _paddle_program_start(sample.head, sample.size):
            version = _paddle_version(sample.head, sample.size)
            reason = f"ProgramDesc blocks[0] (idx, parent_idx), Paddle {version}" if version else "ProgramDesc blocks[0] (idx, parent_idx)"
            return Match(Rank.STRUCTURE, reason, "PaddlePaddle program (ProgramDesc)", PADDLE_PROGRAM_OPTIONS)
        if sample.suffix == ".pdmodel":
            return Match(Rank.EXTENSION, "extension .pdmodel", "PaddlePaddle program (ProgramDesc)", PADDLE_PROGRAM_OPTIONS)
        return None
    if _xmodel_start(bytes(sample.head[:4096]), sample.size):
        return Match(Rank.STRUCTURE, "XIR serial_v2 graph and operation prefix", "XModel", XMODEL_OPTIONS)
    if sample.suffix == ".xmodel":
        return Match(Rank.EXTENSION, "extension .xmodel", "XModel", XMODEL_OPTIONS)
    if sample.suffix != ".onnx":
        if sample.head[:1] == b"\x0a" and sample.suffix not in (".pdmodel", ".pb", ".pbtxt"):
            pieces = _sentencepiece_pieces(sample.head)
            if pieces >= 3 or (pieces >= 1 and sample.size is not None and sample.size <= len(sample.head)):
                return Match(
                    Rank.STRUCTURE,
                    f"SentencePiece ModelProto: {pieces} leading pieces records (piece, score, type) in the head",
                    "SentencePiece model (ModelProto)",
                    SENTENCEPIECE_OPTIONS,
                )
        return None
    if sample.head[:1] == b"\x08" and b"\x12" in sample.head[:16]:
        return Match(Rank.MAGIC, "onnx name + ModelProto ir_version field", "ONNX model", ONNX_OPTIONS)
    return Match(Rank.EXTENSION, "extension .onnx", "ONNX model", ONNX_OPTIONS)


INFO = ParserInfo(
    "thirdparty.pparse.lazy.protobuf",
    probe=probe,
    label="protobuf (ONNX, Paddle program, SentencePiece model)",
    default_load=LoadPolicy("depth", max_depth=64),
    partial_ok=True,
)


def register(registry: pparse.TypeRegistry) -> None:
    """Register the protobuf parser and its classes with ``registry``."""
    registry.register_parser("thirdparty.pparse.lazy.protobuf", configure_pparser, INFO)
    registry.register_type(NodeContext)
    registry.register_type(ProtobufParsingState)
