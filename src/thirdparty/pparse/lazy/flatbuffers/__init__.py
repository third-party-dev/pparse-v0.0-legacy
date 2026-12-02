from __future__ import annotations

import logging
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


        def is_simple(self, type_desc: dict[str, Any]) -> bool:
            if 'fields' in type_desc:
                return False
            if 'type' in type_desc and 'base_type' in type_desc['type']:
                if type_desc['type']['base_type'].lower() in ['uint', 'string', 'bool', 'byte', 'int', 'float']:
                    return True
                if type_desc['type']['base_type'].lower() in ['vector', 'utype', 'union', 'obj']:
                    return False

            pparse.unexpected(f"unsupported flatbuffers field type {type_desc.get('type')!r}")


        def peek_simple(self, ctx: pparse.NodeContext) -> Any:
            type_desc = ctx.type_desc()
            if type_desc['type']['base_type'].lower() == 'uint':
                return self.peek_u32(ctx)
            if type_desc['type']['base_type'].lower() == 'string':
                tmp = pparse.NodeContext(None, ctx.reader(), self)
                tmp.skip(self.peek_u32(tmp))
                return self.read_string(tmp)
            if type_desc['type']['base_type'].lower() == 'bool':
                return ctx.peek_unpack('?', 'flatbuffers bool')
            if type_desc['type']['base_type'].lower() == 'int':
                return self.peek_i32(ctx)
            if type_desc['type']['base_type'].lower() == 'float':
                return ctx.peek_unpack('<f', 'flatbuffers float')[0]
            if type_desc['type']['base_type'].lower() == 'byte':
                return ctx.peek_exact(1, 'flatbuffers byte')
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


        def read_string(self, ctx: pparse.NodeContext) -> str:
            # Length prefix and body are read together, so a short read moves nothing.
            length = ctx.peek_int("u32")
            data = ctx.read_exact(4 + length, "flatbuffers string")[4:]
            log.debug(f"read_string(): len {length} data {data[:16]}")
            return data.decode('utf-8')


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


def probe(sample: ProbeInput) -> Optional[Match]:
    """Flatbuffers needs a schema: TFLite (``TFL3`` file identifier) and MNN (``.mnn`` name) are known."""
    if sample.head[4:8] == b"TFL3":
        return Match(Rank.STRUCTURE, "file identifier TFL3", "TFLite model", TFLITE_OPTIONS)
    if sample.suffix == ".tflite":
        return Match(Rank.EXTENSION, "extension .tflite", "TFLite model", TFLITE_OPTIONS)
    if sample.suffix == ".mnn" and len(sample.head) >= 8:
        root = int.from_bytes(sample.head[:4], "little")
        if sample.size is None or 8 <= root < sample.size:
            return Match(Rank.MAGIC, "mnn name + plausible root table offset", "MNN model", MNN_OPTIONS)
    return None


INFO = ParserInfo(
    "thirdparty.pparse.lazy.flatbuffers",
    probe=probe,
    label="flatbuffers (TFLite/MNN)",
    default_load=LoadPolicy("depth", max_depth=64),
    partial_ok=True,
)


def register(registry: pparse.TypeRegistry) -> None:
    """Register the flatbuffers parser and its classes with ``registry``."""
    registry.register_parser("thirdparty.pparse.lazy.flatbuffers", configure_pparser, INFO)
    registry.register_type(NodeContext)
    registry.register_type(FlatbuffersParsingState)
