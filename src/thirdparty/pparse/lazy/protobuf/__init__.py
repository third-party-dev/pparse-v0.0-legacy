#!/usr/bin/env python3

from __future__ import annotations

import logging
from typing import Any, Optional, Type

log = logging.getLogger(__name__)

import thirdparty.pparse.lib as pparse
from thirdparty.pparse.lib.identify import Claim, LoadPolicy, Match, ParserInfo, ProbeInput, Rank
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

CAFFE2_OPTIONS = {
    'ext_list': ['.pb'],
    'init_msgtype': '.caffe2.NetDef',
    'pkg_namespace': 'thirdparty.pparse.data',
    'relative_path': 'proto/caffe2_netdef.pb',
}

MINDIR_OPTIONS = {
    "ext_list": [".mindir"],
    "init_msgtype": ".mind_ir.ModelProto",
    "pkg_namespace": "thirdparty.pparse.data",
    "relative_path": "proto/mind_ir.pb",
    "defer_bytes": 0,
}

CAFFE_OPTIONS = {
    'ext_list': ['.caffemodel'],
    'init_msgtype': '.caffe.NetParameter',
    'pkg_namespace': 'thirdparty.pparse.data',
    'relative_path': 'proto/caffe.pb',
}


# SnapML ``.dnn`` (Lens Studio): hand-written schema, docs/formats/FORMAT-snapml.md.
SNAPML_OPTIONS = {
    "ext_list": [".dnn"],
    "init_msgtype": ".dnn.Model",
    "pkg_namespace": "thirdparty.pparse.data",
    "relative_path": "proto/snapml.pb",
}
# ``dnn.Model`` top-level (field, wire type) pairs seen on the public models (field 4 also packed, as proto2 allows).
_SNAPML_FIELDS = {(1, 2), (2, 0), (4, 0), (4, 2), (7, 2), (10, 2), (12, 2), (13, 2), (14, 1)}


def _snapml_start(head: bytes, size: Optional[int]) -> bool:
    """Top-level fields of ``dnn.Model`` only, up to the end of the head, with a ``Node`` that opens as
    ``layer`` (field 1) whose ``Layer`` opens with ``name`` (field 1): ``52 <len> 0a <len> 0a``."""
    pos, node = 0, False
    limit = len(head) if size is None else min(len(head), size)
    while pos < limit:
        tag = _varint_at(head, pos)
        if tag is None:
            return False
        key, pos = tag
        field, wire = key >> 3, key & 7
        if (field, wire) not in _SNAPML_FIELDS:
            return False
        if wire == 0:
            found = _varint_at(head, pos)
            if found is None:
                return False
            pos = found[1]
        elif wire == 1:
            pos += 8
        else:
            found = _varint_at(head, pos)
            if found is None:
                return False
            length, start = found
            if size is not None and start + length > size:
                return False
            if field == 10 and not node:
                inner = _varint_at(head, start + 1) if head[start : start + 1] == b"\x0a" else None
                if inner is None or head[inner[1] : inner[1] + 1] != b"\x0a":
                    return False
                node = True
            pos = start + length
            if field == 10:
                break  # the first Node is enough; it may run past the head
    return node


def _mindir_start(head: bytes) -> bool:
    """``ir_version`` (field 1, a string; ONNX has an integer there) then ``producer_name`` "MindSpore"."""
    if head[:1] != b"\x0a" or len(head) < 2 or head[1] > 32:
        return False
    at = 2 + head[1]
    return head[at : at + 1] == b"\x12" and head[at + 2 : at + 11] == b"MindSpore"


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
    if _mindir_start(sample.head):
        return Match(Rank.STRUCTURE, "ir_version string + producer MindSpore", "MindSpore MindIR", MINDIR_OPTIONS)
    if sample.suffix == ".mindir":
        return Match(Rank.EXTENSION, "extension .mindir", "MindSpore MindIR", MINDIR_OPTIONS)
    if _xmodel_start(bytes(sample.head[:4096]), sample.size):
        return Match(Rank.STRUCTURE, "XIR serial_v2 graph and operation prefix", "XModel", XMODEL_OPTIONS)
    if sample.suffix == ".xmodel":
        return Match(Rank.EXTENSION, "extension .xmodel", "XModel", XMODEL_OPTIONS)
    if _snapml_start(bytes(sample.head[:4096]), sample.size):
        return Match(Rank.STRUCTURE, "dnn.Model fields and a Node opening with its Layer", "SnapML model", SNAPML_OPTIONS)
    if sample.suffix == '.caffemodel':
        return Match(Rank.EXTENSION, 'extension .caffemodel', 'Caffe NetParameter', CAFFE_OPTIONS)
    if sample.name.lower() in ('predict_net.pb', 'init_net.pb'):
        head = sample.head
        pos = 0
        if head[:1] == b'\x0a':
            name = _varint_at(head, 1)
            if name is not None:
                size, start = name
                pos = start + size
        if head[pos:pos + 1] == b'\x12':
            length = _varint_at(head, pos + 1)
            if length is not None:
                size, start = length
                end = start + size
                if size > 0 and (sample.size is None or end <= sample.size):
                    pos, output, op_type = start, False, False
                    while pos < min(end, len(head)):
                        tag = _varint_at(head, pos)
                        if tag is None:
                            break
                        key, pos = tag
                        if key & 7 != 2:
                            break
                        field = _varint_at(head, pos)
                        if field is None:
                            break
                        count, pos = field
                        stop = pos + count
                        if stop > end or stop > len(head):
                            break
                        content = head[pos:stop]
                        if key >> 3 in (2, 4) and content and all(32 <= x < 127 for x in content):
                            output |= key >> 3 == 2
                            op_type |= key >> 3 == 4
                        if output and op_type:
                            return Match(Rank.STRUCTURE, 'named Caffe2 NetDef with an operator', 'Caffe2 NetDef', CAFFE2_OPTIONS)
                        pos = stop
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


def claim_onnx(listing):
    """Group ONNX files with siblings within bounded parsing and I/O budgets."""
    from io import BytesIO
    from pathlib import PurePosixPath
    from thirdparty.pparse.view.onnx import Onnx, Tensor

    module = "thirdparty.pparse.lazy.protobuf"
    for entry in listing.entries:
        if entry.is_group or not entry.name.lower().endswith('.onnx') or module not in entry.matches:
            continue
        if entry.size is None:
            continue
        try:
            sample = listing.sample(entry.path)
            if sample is not None and sample.read_at is not None:
                class SampleData(pparse.Data):
                    length = entry.size
                    used = 0
                    def peek(self, cursor, length):
                        self.used += length
                        if self.used > 8 * 1024 * 1024:
                            raise ValueError('ONNX claim read limit exceeded')
                        return sample.read_at(cursor.tell(), length)
                source = SampleData()
            else:
                if entry.size > 8 * 1024 * 1024:
                    continue
                raw = listing.read(entry.path, 8 * 1024 * 1024)
                if len(raw) != entry.size:
                    continue
                source = pparse.BytesIoData(bytes_io=BytesIO(raw))
            count = 0
            control = pparse.RecursionControl()
            def limit(node):
                nonlocal count
                count += 1
                if count > 100000 or control.cur_depth > 64:
                    raise ValueError('ONNX claim parse limit exceeded')
                return False
            control.cb = limit
            view = Onnx(tolerant=False).from_data(source, fname=entry.name, recursion=control)
            if 'ir_version' not in view.model or 'graph' not in view.model:
                continue
            graphs = [view.graph] + [item.value for item in view.model.get('functions', [])]
            tensors = []
            while graphs:
                graph = graphs.pop()
                tensors.extend(graph.get('initializer', []))
                for sparse in graph.get('sparse_initializer', []):
                    tensors.extend(sparse.value[key] for key in ('values', 'indices') if key in sparse.value)
                for node in graph.get('node', []):
                    for attribute in node.value.get('attribute', []):
                        attr = attribute.value
                        tensors.extend([attr['t']] if 't' in attr else [])
                        tensors.extend(attr.get('tensors', []))
                        if 'g' in attr:
                            graphs.append(attr['g'].value)
                        graphs.extend(item.value for item in attr.get('graphs', []))
            members = {}
            for node in tensors:
                if node.value.get('data_location', 0) != 1:
                    continue
                location = Tensor(view, node, '').external_data().get('location', '')
                path = PurePosixPath(location)
                if (not location or '/' in location or '\\' in location or path.is_absolute()
                        or location in ('.', '..')):
                    raise ValueError('companion is not a sibling')
                found = listing.get(location)
                if found is None or found.is_group or found.name != location:
                    raise ValueError('missing companion')
                members[location] = found.path
            if members:
                yield Claim(module, entry.path, members, frozenset(members), options=ONNX_OPTIONS)
        except (ValueError, KeyError, OSError, pparse.EndOfDataException, pparse.UnsupportedFormatException):
            continue


def claim_companions(listing):
    yield from claim_onnx(listing)
    module = 'thirdparty.pparse.lazy.protobuf'
    predict = listing.get('predict_net.pb')
    init = listing.get('init_net.pb')
    if predict is None or init is None or predict.is_group or init.is_group:
        return
    for entry in (predict, init):
        match = entry.matches.get(module)
        if match is None or match.options.get('init_msgtype') != '.caffe2.NetDef' or match.rank < Rank.STRUCTURE:
            return
    yield Claim(module, predict.path, {'init_net': init.path}, frozenset({'init_net'}), options=CAFFE2_OPTIONS)


INFO = ParserInfo(
    "thirdparty.pparse.lazy.protobuf",
    probe=probe,
    label="protobuf (ONNX, Paddle program, SentencePiece model)",
    default_load=LoadPolicy("depth", max_depth=64),
    partial_ok=True,
    claim=claim_companions,
)


def register(registry: pparse.TypeRegistry) -> None:
    """Register the protobuf parser and its classes with ``registry``."""
    registry.register_parser("thirdparty.pparse.lazy.protobuf", configure_pparser, INFO)
    registry.register_type(NodeContext)
    registry.register_type(ProtobufParsingState)
