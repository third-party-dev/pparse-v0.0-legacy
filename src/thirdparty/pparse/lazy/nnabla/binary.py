"""Schema-driven NNabla protobuf, with lazy repeated float lanes."""

from functools import lru_cache

import thirdparty.pparse.lib as pparse
from thirdparty.pparse.lazy.protobuf import configure_pparser as protobuf
from thirdparty.pparse.lazy.protobuf.node import NodeContext
from thirdparty.pparse.lazy.protobuf.state import (
    ProtobufParsingBytes,
    ProtobufParsingTag,
    require_payload,
)
from thirdparty.pparse.lib.identify import ParserInfo

BINARY = "thirdparty.pparse.lazy.nnabla.binary"
ROOT_TYPE = ".nnabla.NNablaProtoBuf"
FLOAT_MESSAGES = (".nnabla.Parameter", ".nnabla.SolverStateParameter")


class NnablaBinaryContext(NodeContext):
    def _next_state(self, state):
        super()._next_state(NnablaBinaryTag if state is ProtobufParsingTag else state)


class NnablaBinaryTag(ProtobufParsingTag):
    def _parse_field(self, node):
        ctx = node.ctx()
        if not ctx.left() or ctx._field_end is not None:
            return super()._parse_field(node)
        wire, number, prefix, length = ctx.parser().peek_varint_key(ctx)
        if length is not None and prefix + length > ctx.left():
            if ctx._field is None:
                raise ctx.not_enough(prefix + length, ctx.left(), "NNabla protobuf field")
            raise pparse.UnsupportedFormatException("NNabla field crosses its message boundary")
        if number != 100 or ctx.type_desc().type_name() not in FLOAT_MESSAGES:
            return super()._parse_field(node)
        if wire == 5:
            length = 4
        elif wire != 2 or length % 4:
            raise pparse.UnsupportedFormatException("invalid NNabla float field encoding")
        if prefix + length > ctx.left():
            raise pparse.UnsupportedFormatException("NNabla float field crosses its message boundary")
        ctx.skip(prefix)
        require_payload(ctx, length)
        node._value.setdefault("data", []).append(
            ctx.parser().new_node(node, length=length, state=ProtobufParsingBytes)
        )
        ctx.skip(length)
        return pparse.AGAIN


@pparse.parser_factory(BINARY)
@lru_cache(maxsize=1)
def configure_binary():
    base = protobuf(
        init_msgtype=ROOT_TYPE,
        pkg_namespace="thirdparty.pparse.data",
        relative_path="proto/nnabla.pb",
        strict_bounds=True,
    )

    class Parser(base):
        CONTEXT_CLASS = NnablaBinaryContext

        def __init__(self, source, id="nnabla_binary"):
            super().__init__(source, id)

        def make_root_node(self, parent=None):
            return self.new_node(
                parent,
                reader=self.source().open(),
                value={},
                state=NnablaBinaryTag,
                _type_desc=self.schema.by_type_name(ROOT_TYPE),
            )

    return Parser


def probe(sample):
    """Never claims a file by itself: ``lazy.nnabla`` identifies the data and opens this parser over it."""
    return None


INFO = ParserInfo(BINARY, probe=probe, label="NNabla protobuf")


def register(registry):
    registry.register_parser(BINARY, configure_binary, INFO)
    registry.register_type(NnablaBinaryContext)
