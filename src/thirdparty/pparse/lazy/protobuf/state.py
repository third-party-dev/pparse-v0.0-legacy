#!/usr/bin/env python3

from __future__ import annotations

import logging
import struct

log = logging.getLogger(__name__)

import thirdparty.pparse.lib as pparse
from thirdparty.pparse.lazy.protobuf.meta import Field, Protobuf


# from thirdparty.pparse.lazy.protobuf.node import Node, NodeArray, NodeContext, NodeMap
def unzigzag(v: int) -> int:
    return (v >> 1) ^ -(v & 1)


def zigzag_i32(n: int) -> int:
    return (n << 1) ^ (n >> 31)


def zigzag_i64(n: int) -> int:
    return (n << 1) ^ (n >> 63)


# Key of a message value that lists the fields its descriptor does not have.
UNKNOWN_FIELDS = "_unknown_fields"
FIXED32 = {Field.TYPE_FLOAT: "<f", Field.TYPE_FIXED32: "<I", Field.TYPE_SFIXED32: "<i"}
FIXED64 = {Field.TYPE_DOUBLE: "<d", Field.TYPE_FIXED64: "<Q", Field.TYPE_SFIXED64: "<q"}
FIXED = {**FIXED32, **FIXED64}


def decode_varint(field_type: int, raw: int) -> int:
    """Interpret an unsigned varint as the schema type says: int32/int64/enum are two's complement
    (a negative int32 is a 10-byte varint), sint32/sint64 are zigzag. uint32/uint64/bool stay as read.
    """
    if field_type in (Field.TYPE_INT64,):
        return raw - (1 << 64) if raw >= 1 << 63 else raw
    if field_type in (Field.TYPE_INT32, Field.TYPE_ENUM):
        low = raw & 0xFFFFFFFF
        return low - (1 << 32) if low >= 1 << 31 else low
    if field_type == Field.TYPE_SINT32:
        return unzigzag(raw & 0xFFFFFFFF)
    if field_type == Field.TYPE_SINT64:
        return unzigzag(raw)
    return raw


def read_exact(ctx: pparse.NodeContext, length: int) -> bytes:
    start = ctx.tell()
    data = ctx.read(length)
    if len(data) < length:
        ctx.seek(start)
        raise ctx.not_enough(length, len(data), "protobuf value")
    return data


def require_payload(ctx: pparse.NodeContext, length: int) -> None:
    """Check that a payload that will not be read is all there, by reading its last byte only."""
    if length == 0:
        return
    probe = ctx.reader().dup()
    probe.skip(length - 1)
    if probe.tell() != ctx.tell() + length - 1 or not probe.peek(1):
        raise ctx.not_enough(length, probe.tell() - ctx.tell(), "protobuf payload")


class ProtobufParsingState(pparse.State):
    """Base class of protobuf parser states.

    A step either finishes, or raises ``EndOfDataException`` having consumed nothing and
    changed nothing in the node's value, so a later load can simply run it again.
    """


class ProtobufParsingComplete(ProtobufParsingState, pparse.CompleteState):
    """Terminal state: the node is complete."""


class ProtobufParsingSimplePacked(ProtobufParsingState):


    def parse_data(self, node: pparse.Node) -> int:
        ctx = node.ctx()
        parser = ctx.parser()

        # Not reached by the current states; kept for packed repeated fields (see ProtobufParsingWireTypeLen).
        while ctx.tell() < ctx._length:
            node._value.append(parser.parse_varint(ctx))

        # We're done.
        ctx._next_state(ProtobufParsingComplete)
        return pparse.ASCEND


class ProtobufParsingWireTypeLen(ProtobufParsingState):


    def parse_data(self, node: pparse.Node) -> int:
        ctx = node.ctx()
        parser = ctx.parser()

        if ctx._field.type == Field.TYPE_MESSAGE:
            ctx._next_state(ProtobufParsingTag)
            return pparse.AGAIN

        field_type = ctx._field.type
        if parser.strict_bounds or field_type != Field.TYPE_BOOL:
            # Packed repeated scalars: every varint type and every fixed-width type.
            if field_type in FIXED:
                data = ctx.read_exact(ctx.left(), "packed protobuf field")
                fmt = FIXED[field_type]
                if len(data) % struct.calcsize(fmt):
                    raise pparse.UnsupportedFormatException("misaligned packed protobuf field")
                node._value = [item for item, in struct.iter_unpack(fmt, data)]
            elif field_type in Protobuf.inline_types:
                values = []
                start = ctx.tell()
                try:
                    while ctx.left():
                        values.append(decode_varint(field_type, parser.parse_varint(ctx)))
                except pparse.EndOfDataException:
                    ctx.seek(start)
                    raise
                node._value = values
            else:
                raise pparse.UnsupportedFormatException("invalid packed protobuf field")
            ctx._next_state(ProtobufParsingComplete)
            return pparse.ASCEND

        if ctx._field.type == Field.TYPE_BOOL:
            length = ctx.left()
            node._value = struct.unpack(f'{length}?', read_exact(ctx, length))

        ctx._next_state(ProtobufParsingComplete)
        return pparse.ASCEND


class ProtobufParsingBytes(ProtobufParsingState):


    def parse_data(self, node: pparse.Node) -> int:
        ctx = node.ctx()
        node._value = read_exact(ctx, ctx.left())
        # We're done.
        ctx._next_state(ProtobufParsingComplete)
        return pparse.ASCEND


class ProtobufParsingWireTypeI32(ProtobufParsingState):


    # TODO: Split based on wire_type
    def parse_data(self, node: pparse.Node) -> int:
        pparse.unexpected("protobuf I32 wire type in this position is not supported yet", node)


class ProtobufParsingTag(ProtobufParsingState):


    # TODO: Split based on wire_type
    def parse_data(self, node: pparse.Node) -> int:
        ctx = node.ctx()
        start = ctx.tell()
        try:
            return self._parse_field(node)
        except pparse.EndOfDataException:
            # The tag may be consumed already; the retry has to see it again.
            ctx.seek(start)
            raise


    def _parse_field(self, node: pparse.Node) -> int:
        ctx = node.ctx()
        parser = ctx.parser()

        # TODO: While going through fields, we must not go past parent's length.
        # TODO: Ideally we'd construct ranges for each LEN and check ctx.left()
        # TODO: For the root table, we'd use the extraction data source length.

        if ctx._field_end is not None:
            # The skip over a nested field stopped at the end of the data there was then.
            ctx.seek(ctx._field_end)
            if ctx.tell() < ctx._field_end:
                raise ctx.not_enough(ctx._field_end - ctx.tell(), 0, "protobuf field")
            ctx._field_end = None

        if ctx.left() == 0:
            # We're done.
            ctx._next_state(ProtobufParsingComplete)
            return pparse.ASCEND

        # Get the tag data.
        wire_type, field_num = parser.parse_varint_key(ctx)
        if parser.strict_bounds and not 0 < field_num < 1 << 29:
            raise pparse.UnsupportedFormatException("invalid protobuf field number")
        descriptor = ctx.type_desc()
        field = descriptor.by_id(field_num) if descriptor is not None else None
        if field is None:
            return self._skip_unknown(node, wire_type, field_num)

        # if field.name == 'attribute':
        #     breakpoint()
        log.debug(f"ProtobufParsingKey: parsing {ctx.type_desc().type_name()} {field}")

        if wire_type in (Protobuf.I32, Protobuf.I64):
            fmt = (FIXED32 if wire_type == Protobuf.I32 else FIXED64).get(field.type)
            if fmt is None:
                if parser.strict_bounds:
                    raise pparse.UnsupportedFormatException("protobuf fixed wire type disagrees with schema")
                # The wire type does not fit the declared type: keep the bytes out of the typed value.
                return self._skip_unknown(node, wire_type, field_num)
            value, = ctx.unpack(fmt, "protobuf fixed field")
            if field.is_repeated():
                node._value.setdefault(field.name, []).append(value)
            else:
                node._value[field.name] = value
            return pparse.AGAIN

        if wire_type == Protobuf.VARINT:
            if field.type in Protobuf.inline_types:
                value = decode_varint(field.type, parser.parse_varint(ctx))
                if field.is_repeated():
                    log.debug(f"Appending value {value} to {field.name}")
                    node._value.setdefault(field.name, []).append(value)
                else:
                    log.debug(f"Setting value {value} to {field.name}")
                    node._value[field.name] = value
                return pparse.AGAIN

            pparse.unexpected(f"protobuf varint field type {Field.types.get(field.type)} is not supported yet", node)

        if wire_type == Protobuf.LEN:
            length = parser.parse_varint(ctx)
            if parser.strict_bounds and length > ctx.left():
                raise pparse.UnsupportedFormatException("protobuf value extends beyond its enclosing range")
            if parser.strict_bounds and field.type not in (Field.TYPE_MESSAGE, Field.TYPE_BYTES, Field.TYPE_STRING):
                if not field.is_repeated():
                    raise pparse.UnsupportedFormatException("non-repeated protobuf field uses packed encoding")

            # A payload that is read or deferred here is not visited by a later step.
            if field.type == Field.TYPE_STRING or (field.type == Field.TYPE_BYTES and length > parser.defer_bytes):
                require_payload(ctx, length)

            # At this point, cursor should be at start of LEN payload. Build a new range
            # that only encompasses the LEN data so we can use ctx.left().
            reader = pparse.Range(ctx.reader().cursor(), length)
            # node's reader must skip what sub-nodes will handle.
            end = ctx.tell() + length
            ctx.skip(length)
            if ctx.tell() < end:
                ctx._field_end = end

            # ! UNLOADED_VALUEs in output may be coming from here.
            len_node = parser.new_node(node, reader=reader, _field=field)
            lctx = len_node.ctx()

            if field.type == Field.TYPE_STRING:
                # Special case for strings
                value = read_exact(lctx, lctx.left()).decode('utf-8', errors='surrogateescape')
                if field.is_repeated():
                    log.debug(f"Appending string to {field.name}, bytes left {lctx.left()}")
                    node._value.setdefault(field.name, []).append(value)
                else:
                    log.debug(f"Setting string to {field.name}, bytes left {lctx.left()}")
                    node._value[field.name] = value
                # Note: len_node is thrown away at this point.
                return pparse.AGAIN

            if field.type == Field.TYPE_MESSAGE:
                lctx._type_desc = parser.schema.by_type_name(field.type_name)
                # ! TODO: This doesn't feel right.
                len_node._value = {}
                lctx._next_state(ProtobufParsingTag)
            elif field.type == Field.TYPE_BYTES:
                # TODO: This could be deferred!
                lctx._next_state(ProtobufParsingBytes)
            else:
                lctx._next_state(ProtobufParsingWireTypeLen)

            if field.is_repeated():
                log.debug(f"Appending unloaded len node to {field.name}, bytes left {lctx.left()}")
                node._value.setdefault(field.name, []).append(len_node)
            else:
                log.debug(f"Setting unloaded len node to {field.name}, bytes left {lctx.left()}")
                node._value[field.name] = len_node

            if field.type == Field.TYPE_BYTES and length > parser.defer_bytes:
                # Large blob: leave it unloaded. len_node starts in ProtobufParsingBytes over exactly
                # its own range, so `.value` later reads only those bytes.
                return pparse.AGAIN

            # TODO: Optional, detect recursive=True?
            ctx._descendants.append(len_node)

            return pparse.AGAIN

        pparse.unexpected(f"unsupported protobuf wire type {wire_type}", node)


    def _skip_unknown(self, node: pparse.Node, wire_type: int, field_num: int) -> int:
        """Record a field the descriptor does not have and step over its payload without reading it."""
        ctx = node.ctx()
        parser = ctx.parser()

        if wire_type == Protobuf.VARINT:
            length = parser.peek_varint(ctx)[1]
        elif wire_type == Protobuf.LEN:
            length = parser.parse_varint(ctx)
        elif wire_type in (Protobuf.I32, Protobuf.I64):
            length = 4 if wire_type == Protobuf.I32 else 8
        else:
            pparse.unexpected(f"unsupported protobuf wire type {wire_type} in unknown field {field_num}", node)

        require_payload(ctx, length)
        entry = {"number": field_num, "wire_type": wire_type, "offset": ctx.tell(), "length": length}
        ctx.skip(length)
        node._value.setdefault(UNKNOWN_FIELDS, []).append(entry)
        return pparse.AGAIN


# Example protobuf/onnx parse of GPT2.onnx
"""
        ModelProto
        08 07   ir_version = 7
        12 07   producer_name LEN: 7
            70 79 74 6f 72 63 68   = 'pytorch'
        1a 05   producer_version LEN: 5
            32 2e 30 2e 31   = '2.0.1'
    18: 3a 96 cc d8 b7 02 = GraphProto graph LEN: 653665814
    24:   0a 43 node[0] LEN: 67
    26:     0a 09 input LEN: 9
                69 6e 70 75 74 5f 69 64 73 input_ids
            12 1b output LEN: 27
                2f 74 72 61 6e 73 66 6f 72 6d 65 72 2f 53 68 61 70 65 5f 6f 75 74 70 75 74 5f 30
                /transformer/Shape_output
            1a 12 name LEN: 18
                2f 74 72 61 6e 73 66 6f 72 6d 65 72 2f 53 68 61 70 65 /transformer/Shape
            22 05 op_type LEN: 5
                53 68 61 70 65 = Shape
            0a 5b node[1] LEN: 91
            12 1e output LEN: 30
                2f 74 72 61 6e 73 66 6f 72 6d 65 72 2f 43 6f  /transformer/Constant_output_0
                6e 73 74 61 6e 74 5f 6f 75 74 70 75 74 5f 30
            1a 15 name LEN: 21
                2f 74 72 61 6e 73 66 6f 72 6d 65 72 2f 43 6f 6e 73 74 61 6e 74 ./transformer/Constant
            22 08 optype LEN: 8
                43 6f 6e 73 74 61 6e 74  Constant
            2a 18 AttributeProto attribute LEN: 24
                0a 05 name LEN: 5
                76 61 6c 75 65 'value'
                2a 0c TensorProto t LEN: 12
                10 - int32 data_type
                    07 - 7
                4a 08 raw_data LEN: 8
                    00 00 00 00 00 00 00 00
                a0 01 LEN: 1
                04 type = TENSOR
            0a 85 01 node[2] LEN: 133
            0a 1b input[0] LEN: 27
                2f 74 72 61 6e 73 66 6f 72 6d 65 72 2f 53 68 61 70 65 5f 6f 75 74 70 75 74 5f 30 '/transformer/Shape_output_0'
            0a 1e input[1] LEN: 30
                2f 74 72 61 6e 73 66 6f 72 6d 65 72 2f 43 6f 6e 73 74 61 6e 74 5f 6f 75 74 70 75 74 5f 30 '/transformer/Constant_output_0'
            12 1c output[0] LEN: 28
                2f 74 72 61 6e 73 66 6f 72 6d 65 72 2f 47 61 74 68 65 72 5f 6f 75 74 70 75 74 5f 30 '/transformer/Gather_output_0'
            1a 13 name LEN: 19
                2f 74 72 61 6e 73 66 6f 72 6d 65 72 2f 47 61 74 68 65 72  '/transformer/Gather'
            22 06 op_type LEN: 6
                47 61 74 68 65 72 'Gather'
            2a 0b attribute LEN: 11
                0a 04 name LEN: 4
                61 78 69 73 'axis'
                18 00 i = 0
                a0 01 type = FLOAT
                02 - ???

            0a 47 node[3] LEN: 71
            0a 09 input[0]
                69 6e 70 75 74 5f 69 64 73 input_ids
            12 ...
    00000150: ...
"""
