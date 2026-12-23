from __future__ import annotations

import logging
import struct
from typing import Any, Optional, Type

log = logging.getLogger(__name__)
# logging.basicConfig(level=logging.DEBUG, format='%(levelname)s:%(message)s')

import thirdparty.pparse.lib as pparse
from thirdparty.pparse.lib.identify import LoadPolicy, Match, ParserInfo, ProbeInput, Rank

# from thirdparty.pparse.lazy.flatbuffers.node import Node, NodeVector, NodeTable
from thirdparty.pparse.lazy.flatbuffers.state import (
    FlatbuffersParsingRootTableOffset,
    FlatbuffersParsingVTable,
    FlatbuffersParsingString,
    FlatbuffersParsingState,
)
from thirdparty.pparse.lazy.flatbuffers.meta import FlatbuffersSchema
from thirdparty.pparse.lazy.flatbuffers.node import NodeContext


# proto = OnnxPb()
@pparse.parser_factory("thirdparty.pparse.lazy.flatbuffers")
def configure_pparser(**kwargs: Any) -> Type[pparse.Parser]:

    ext_list = ['.unknown']
    if 'ext_list' in kwargs:
        ext_list = kwargs['ext_list']

    # Schema (flatc --json reflection output), from one of:
    # - json_schema: the schema itself (a dict)
    # - pkg_namespace + relative_path: a package resource
    # - json_schema_path: a file system path
    json_schema = {}
    if 'json_schema' in kwargs:
        json_schema = kwargs['json_schema']
    elif 'pkg_namespace' in kwargs and 'relative_path' in kwargs:
        import json
        from importlib import resources

        with (resources.files(kwargs['pkg_namespace']) / kwargs['relative_path']).open("r") as fobj:
            json_schema = json.load(fobj)
    elif 'json_schema_path' in kwargs:
        import json

        with open(kwargs['json_schema_path'], "r") as fobj:
            json_schema = json.load(fobj)

    # Vectors of bytes larger than this stay unloaded and re-load from their own range
    # (PLAN-checkpoints-3-paths §3). 0 defers every non-empty byte vector.
    defer_bytes_option = int(kwargs.get('defer_bytes', 64 * 1024))

    required_children_option = bool(kwargs.get("required_children", False))

    class Parser(pparse.Parser):
        CONTEXT_CLASS = NodeContext
        defer_bytes = defer_bytes_option
        required_children = required_children_option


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
            # TODO: Look for TFL3 after root_table offset.
            return False


        def make_root_node(
            self,
            parent: Optional[pparse.Node] = None,
            init_state: Type[FlatbuffersParsingState] = FlatbuffersParsingRootTableOffset,
        ) -> pparse.Node:
            init_state = self._init_state_as_cls(init_state)

            root = pparse.Node(self._source.open(), self, default_value={}, parent=parent)
            root.ctx()._next_state(init_state)
            return root


        def __init__(self, source: pparse.Extraction, id: str = "flatbuffers") -> None:
            super().__init__(source, id, FlatbuffersParsingState)

            '''
            The top_reader is from the top of the file (req'd for flatbuffers).
            The Node's reader is from the start of the node.
            '''

            self.top_reader = source.open()
            self.schema = FlatbuffersSchema(schema_obj=json_schema)


        # Note: Expecting ctx.reader() to be at start of new node table.
        def new_node_table(self, node: pparse.Node, table_name: str) -> pparse.Node:
            return self.new_node(node, state=FlatbuffersParsingVTable, _type_desc=self.schema.objects[table_name])


        # Note: Expecting ctx.reader() to be at start of new node table.
        def new_node_string(self, node: pparse.Node) -> pparse.Node:
            return self.new_node(node, state=FlatbuffersParsingString)


        def new_node_table_idx(self, node: pparse.Node, table_idx: int) -> pparse.Node:
            return self.new_node(
                node, state=FlatbuffersParsingVTable, _type_desc=self.schema.objects_by_index[table_idx]
            )


        # Scalar schema base types (lower case) -> struct code. ``byte``/``ubyte`` (and so enum fields)
        # decode to ``int``.
        SCALAR_CODES = {
            'bool': '?',
            'byte': 'b',
            'ubyte': 'B',
            'short': 'h',
            'ushort': 'H',
            'int': 'i',
            'uint': 'I',
            'long': 'q',
            'ulong': 'Q',
            'float': 'f',
            'double': 'd',
        }


        def is_simple(self, type_desc: dict[str, Any]) -> bool:
            if 'fields' in type_desc:
                return False
            if 'type' in type_desc and 'base_type' in type_desc['type']:
                base = type_desc['type']['base_type'].lower()
                if base in self.SCALAR_CODES or base == 'string':
                    return True
                if base in ['vector', 'utype', 'union', 'obj']:
                    return False

            pparse.unexpected(f"unsupported flatbuffers field type {type_desc.get('type')!r}")


        def peek_simple(self, ctx: pparse.NodeContext) -> Any:
            type_desc = ctx.type_desc()
            base = type_desc['type']['base_type'].lower()
            if base == 'string':
                tmp = pparse.NodeContext(None, ctx.reader(), self)
                tmp.skip(self.peek_u32(tmp))
                return self.read_string(tmp)
            if base in self.SCALAR_CODES:
                return ctx.peek_unpack('<' + self.SCALAR_CODES[base], f"flatbuffers {base}")[0]
            pparse.unexpected(
                f"unsupported flatbuffers scalar type {type_desc['type']['base_type']!r}", data=ctx.peek(16)
            )


        # TODO: parse_table, parse_vtable, parse_field,
        #       parse_scalar, parse_vector, parse_union
        # Thin wrappers over the NodeContext read helpers (kept for existing callers).
        def read_u32(self, ctx: pparse.NodeContext, peek: bool = False) -> int:
            return ctx.peek_int("u32") if peek else ctx.read_u32()


        def read_i32(self, ctx: pparse.NodeContext, peek: bool = False) -> int:
            # 32bit signed int (mostly for vtable offsets)
            return ctx.peek_int("i32") if peek else ctx.read_i32()


        def peek_u32(self, ctx: pparse.NodeContext) -> int:
            return ctx.peek_int("u32")


        def peek_i32(self, ctx: pparse.NodeContext) -> int:
            return ctx.peek_int("i32")


        def read_u16(self, ctx: pparse.NodeContext, peek: bool = False) -> int:
            return ctx.peek_int("u16") if peek else ctx.read_u16()


        def peek_u16(self, ctx: pparse.NodeContext) -> int:
            return ctx.peek_int("u16")


        def read_string(self, ctx: pparse.NodeContext) -> str | bytes:
            # Length prefix and body are read together, so a short read moves nothing.
            length = ctx.peek_int("u32")
            data = ctx.read_exact(4 + length, "flatbuffers string")[4:]
            log.debug(f"read_string(): len {length} data {data[:16]}")
            try:
                return data.decode('utf-8')
            except UnicodeDecodeError:
                return data  # Some producers put binary data (e.g. a pickle) in a string field.


        def read_scalar(self, ctx: pparse.NodeContext, base_type: str) -> Any:
            if base_type not in self.schema.TYPE_FORMATS:
                raise ValueError(f"Unsupported scalar type: {base_type}")
            fmt = self.schema.TYPE_FORMATS[base_type]
            return ctx.peek_unpack(fmt, f"flatbuffers {base_type}")[0]


        def _parse_thing(self, ctx: pparse.NodeContext, peek: bool = False) -> tuple[int, int]:
            value = 0
            start = ctx.tell()

            # Do stuff

            end = ctx.tell()
            if peek:
                ctx.seek(start)
            return value, end - start


        def parse_thing(self, ctx: pparse.NodeContext) -> Any:
            return self._parse_varint(ctx, False)[0]


        def peek_thing(self, ctx: pparse.NodeContext) -> Any:
            return self._parse_varint(ctx, True)

    return Parser


TFLITE_OPTIONS = {
    "ext_list": [".tflite"],
    "pkg_namespace": "thirdparty.pparse.data",
    "relative_path": "fbs/tflite/schema.json",
}
MNN_OPTIONS = {"ext_list": [".mnn"], "pkg_namespace": "thirdparty.pparse.data", "relative_path": "fbs/mnn/MNN.json"}


TOSA_OPTIONS = {
    "ext_list": [".tosa"],
    "pkg_namespace": "thirdparty.pparse.data",
    "relative_path": "fbs/tosa/schema.json",
}
# Second schemas reached through TFLite ``Model.metadata`` buffers (FORMAT-tflite.md, "Provenance metadata").
TFLITE_METADATA_OPTIONS = {"ext_list": [".bin"], "pkg_namespace": "thirdparty.pparse.data", "relative_path": "fbs/tflite_metadata/metadata_schema.json"}
CONVERSION_METADATA_OPTIONS = dict(TFLITE_METADATA_OPTIONS, relative_path="fbs/tflite_metadata/conversion_metadata.json")

# TOSA 0.80 files need the 0.80 schema: its Op, DType and Attribute numbering differs from 1.x (FORMAT-tosa.md).
TOSA_V0_OPTIONS = dict(TOSA_OPTIONS, relative_path="fbs/tosa/schema_v0.json")


def tosa_options(version: Optional[tuple[int, int, int]]) -> dict:
    """The schema options for a TOSA file of ``version`` (``None``: unknown, the current schema)."""
    return dict(TOSA_V0_OPTIONS if version is not None and version[0] == 0 else TOSA_OPTIONS)

EXECUTORCH_OPTIONS = {
    "ext_list": [".pte"],
    "pkg_namespace": "thirdparty.pparse.data",
    "relative_path": "fbs/executorch/schema.json",
}

ARMNN_OPTIONS = {
    "ext_list": [".armnn"],
    "pkg_namespace": "thirdparty.pparse.data",
    "relative_path": "fbs/armnn/schema.json",
}


KANN_OPTIONS = {
    "ext_list": [".kgraph", ".kann"],
    "pkg_namespace": "thirdparty.pparse.data",
    "relative_path": "fbs/kann/schema.json",
}


PYTORCH_MOBILE_OPTIONS = {
    "ext_list": [".ptl", ".ff"],
    "pkg_namespace": "thirdparty.pparse.data",
    "relative_path": "fbs/pytorch_mobile/schema.json",
}

CIRCLE_OPTIONS = {
    "ext_list": [".circle"],
    "pkg_namespace": "thirdparty.pparse.data",
    "relative_path": "fbs/circle/schema.json",
}

# SentencePiece Lite (``spm_to_fb``): ``builder.Finish(offset)`` without a file identifier (FORMAT-sentencepiece.md).
SENTENCEPIECE_LITE_OPTIONS = {
    "ext_list": [".fb"],
    "pkg_namespace": "thirdparty.pparse.data",
    "relative_path": "fbs/sentencepiece_lite/schema.json",
}
SENTENCEPIECE_LITE_SUFFIX = ".spm.fb"
SENTENCEPIECE_LITE_FIELDS = 16  # ModelProto fields in lite/sentencepiece_lite.fbs


def sentencepiece_lite_shape(sample: ProbeInput) -> Optional[bool]:
    """Whether ``pieces``, ``types`` and ``scores`` or ``int_scores`` are vectors of one length (``ToFlatbuffer``
    always writes them; the Lite runtime requires equal lengths). ``None`` when the bytes needed cannot be read."""
    framing = root_framing(sample.head, sample.size)
    if not framing:
        return framing

    def read(at: int, n: int) -> Optional[bytes]:
        data = sample.head[at : at + n] if at + n <= len(sample.head) else sample.read_at(at, n) if sample.read_at else b""
        return data if len(data) == n else None

    root = int.from_bytes(sample.head[:4], "little")
    vtable = root - int.from_bytes(sample.head[root : root + 4], "little", signed=True)
    vsize = struct.unpack_from("<H", sample.head, vtable)[0]
    if vsize > 4 + 2 * SENTENCEPIECE_LITE_FIELDS:
        return False
    slots = struct.unpack_from(f"<{vsize // 2 - 2}H", sample.head, vtable + 4)

    def length(field: int) -> Optional[int]:
        """Element count of the vector in ``field``; 0 when absent, ``None`` when unreadable."""
        if field >= len(slots) or not slots[field]:
            return 0
        at = root + slots[field]
        offset = read(at, 4)
        if offset is None:
            return None
        count = read(at + int.from_bytes(offset, "little"), 4)
        return None if count is None else int.from_bytes(count, "little")

    pieces, scores, int_scores, types = (length(field) for field in range(4))
    if None in (pieces, scores, int_scores, types):
        return None
    return bool(pieces) and types == pieces and pieces in (scores, int_scores)


def root_framing(head: bytes, size: Optional[int]) -> Optional[bool]:
    """Whether the root table and its vtable fit: ``None`` when ``head`` ends before they can be checked."""
    limit = len(head) if size is None else size
    if len(head) < 8:
        return None
    root = int.from_bytes(head[:4], "little")
    if root < 4 or root % 4 or (size is not None and root + 4 > size):
        return False
    if root + 4 > len(head):
        return None
    vtable = root - int.from_bytes(head[root : root + 4], "little", signed=True)
    if vtable < 4 or vtable == root or (size is not None and vtable + 4 > size):
        return False
    if vtable + 4 > len(head):
        return None
    vsize, tsize = struct.unpack_from("<HH", head, vtable)
    if vsize < 4 or vsize % 2 or tsize < 4:
        return False
    if size is not None and (vtable + vsize > size or root + tsize > size):
        return False
    if vtable + vsize > min(limit, len(head)):
        return None
    slots = struct.unpack_from(f"<{vsize // 2 - 2}H", head, vtable + 4)
    return all(slot == 0 or 4 <= slot < tsize for slot in slots)


TFLITE_SUFFIXES = (".tflite", ".lite", ".tfl")


def tflite_version(head: bytes) -> Optional[int]:
    """``Model.version`` read from the head of a TFLite file (``None`` when the head does not show it).

    Root offset at 0, vtable at ``root - soffset``, ``version`` is vtable slot 0 (a ``uint``, default 0),
    FORMAT-tflite.md "Identification".
    """
    if len(head) < 12:
        return None
    root = int.from_bytes(head[:4], "little")
    if root < 8 or root + 4 > len(head):
        return None
    vtable = root - int.from_bytes(head[root : root + 4], "little", signed=True)
    if vtable < 8 or vtable + 6 > len(head):
        return None
    vsize = int.from_bytes(head[vtable : vtable + 2], "little")
    if vsize < 4 or vsize % 2:
        return None
    if vsize < 6:
        return 0  # no slots: every field has its default
    slot = int.from_bytes(head[vtable + 4 : vtable + 6], "little")
    if slot == 0:
        return 0
    if root + slot + 4 > len(head):
        return None
    return int.from_bytes(head[root + slot : root + slot + 4], "little")


def tosa_version(head: bytes) -> Optional[tuple[int, int, int]]:
    """``TosaGraph.version`` (``_major``, ``_minor``, ``_patch``) from the head of a TOSA file.

    Root ``TosaGraph`` at the u32 offset, ``version`` is vtable slot 0 (a required ``Version`` table whose
    int32 slots 0..2 default to -1), FORMAT-tosa.md "Identification". ``None`` when the head does not show it.
    """

    def u16(at: int) -> Optional[int]:
        return int.from_bytes(head[at : at + 2], "little") if at >= 0 and at + 2 <= len(head) else None

    def i32(at: int) -> Optional[int]:
        return int.from_bytes(head[at : at + 4], "little", signed=True) if at >= 0 and at + 4 <= len(head) else None

    def table(at: int) -> Optional[tuple[int, int, int]]:
        """(table, vtable, vtable size) of a table at ``at``."""
        soffset = i32(at)
        if soffset is None:
            return None
        vtable = at - soffset
        vsize = u16(vtable)
        if vsize is None or vsize < 4 or vsize % 2 or vtable < 0 or vtable + vsize > len(head):
            return None
        return at, vtable, vsize

    def slot(tab: tuple[int, int, int], index: int) -> int:
        _, vtable, vsize = tab
        return (u16(vtable + 4 + 2 * index) or 0) if 4 + 2 * index < vsize else 0

    root = i32(0)
    if root is None or root < 8:
        return None
    graph = table(root)
    if graph is None:
        return None
    field = slot(graph, 0)
    if not field:
        return None
    rel = i32(root + field)
    if rel is None or rel < 4:
        return None
    version = table(root + field + rel)
    if version is None:
        return None
    values = []
    for index in range(3):
        offset = slot(version, index)
        value = i32(version[0] + offset) if offset else -1
        if value is None:
            return None
        values.append(value)
    return values[0], values[1], values[2]


def probe(sample: ProbeInput) -> Optional[Match]:
    """Flatbuffers needs a schema: TFLite (``TFL3`` file identifier) and MNN (``.mnn`` name) are known."""
    if sample.head[4:8] == b"TFL3":
        version = tflite_version(sample.head)
        reason = "file identifier TFL3" + (f", Model.version {version}" if version is not None else "")
        return Match(Rank.STRUCTURE, reason, "TFLite model", TFLITE_OPTIONS)
    if sample.head[4:8] == b"CIR0":
        if root_framing(sample.head, sample.size):
            version = tflite_version(sample.head)
            reason = "file identifier CIR0" + (f", Model.version {version}" if version is not None else "")
            return Match(Rank.STRUCTURE, reason, "Circle model", CIRCLE_OPTIONS)
        return Match(Rank.MAGIC, "file identifier CIR0", "Circle model", CIRCLE_OPTIONS)
    if sample.head[4:8] == b"PTMF":
        rank = Rank.STRUCTURE if root_framing(sample.head, sample.size) else Rank.MAGIC
        return Match(rank, "file identifier PTMF", "PyTorch Mobile module (FlatBuffers)", PYTORCH_MOBILE_OPTIONS)
    if sample.head[4:8] == b"KaNN":
        root = int.from_bytes(sample.head[:4], "little")
        if root >= 8 and (sample.size is None or root < sample.size):
            return Match(Rank.STRUCTURE, "file identifier KaNN", "KaNN graph", KANN_OPTIONS)
    if sample.head[4:8] == b"ET12":
        return Match(Rank.MAGIC, "file identifier ET12", "ExecuTorch program", EXECUTORCH_OPTIONS)
    if sample.head[4:8] == b"ARMN":
        return Match(Rank.MAGIC, "file identifier ARMN", "Arm NN graph", ARMNN_OPTIONS)
    if sample.head[4:8] == b"TOSA":
        version = tosa_version(sample.head)
        if version is None:
            return Match(Rank.MAGIC, "file identifier TOSA", "TOSA graph", TOSA_OPTIONS)
        reason = "file identifier TOSA, version %d.%d.%d" % version
        if version[0] == 0 and version[1] < 80:
            # only the 0.80 schema is shipped for 0.x; older 0.x numbering is not checked (Netron refuses them)
            return Match(Rank.MAGIC, reason + ", read with the 0.80 schema (unverified)", "TOSA graph", tosa_options(version))
        return Match(Rank.STRUCTURE, reason + (", schema 0.80" if version[0] == 0 else ""), "TOSA graph", tosa_options(version))
    if sample.suffix in TFLITE_SUFFIXES:
        # A model without the identifier is still TFLite when Model.version is 3 (Netron's fallback).
        if tflite_version(sample.head) == 3:
            return Match(Rank.MAGIC, f"extension {sample.suffix} + Model.version 3", "TFLite model", TFLITE_OPTIONS)
        # ``.lite`` is also used by other formats: the name alone only counts for ``.tflite``.
        if sample.suffix == ".tflite":
            return Match(Rank.EXTENSION, "extension .tflite", "TFLite model", TFLITE_OPTIONS)
    if sample.name.lower().endswith(SENTENCEPIECE_LITE_SUFFIX):
        shape = sentencepiece_lite_shape(sample)
        if shape:
            reason = "name .spm.fb + pieces/types/scores vectors of one length"
            return Match(Rank.STRUCTURE, reason, "SentencePiece Lite model", SENTENCEPIECE_LITE_OPTIONS)
        if shape is None and root_framing(sample.head, sample.size) is not False:
            return Match(Rank.MAGIC, "name .spm.fb + plausible root table", "SentencePiece Lite model", SENTENCEPIECE_LITE_OPTIONS)
    if sample.suffix == ".mnn" and len(sample.head) >= 8:
        root = int.from_bytes(sample.head[:4], "little")
        if sample.size is None or 8 <= root < sample.size:
            return Match(Rank.MAGIC, "mnn name + plausible root table offset", "MNN model", MNN_OPTIONS)
    return None


INFO = ParserInfo(
    "thirdparty.pparse.lazy.flatbuffers",
    probe=probe,
    label="flatbuffers (TFLite/MNN/TOSA)",
    default_load=LoadPolicy("depth", max_depth=64),
    partial_ok=True,
)


def register(registry: pparse.TypeRegistry) -> None:
    """Register the flatbuffers parser and its classes with ``registry``."""
    registry.register_parser("thirdparty.pparse.lazy.flatbuffers", configure_pparser, INFO)
    registry.register_type(NodeContext)
    registry.register_type(FlatbuffersParsingState)
