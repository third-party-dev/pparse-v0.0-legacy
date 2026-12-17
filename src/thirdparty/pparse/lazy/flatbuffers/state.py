#!/usr/bin/env python3

from __future__ import annotations
import logging
import struct
from collections import OrderedDict

log = logging.getLogger(__name__)
# logging.basicConfig(level=logging.DEBUG, format='%(levelname)s:%(message)s')

import thirdparty.pparse.lib as pparse
from thirdparty.pparse.utils import ListType, TypedBytes, TypedTuple
# from thirdparty.pparse.lazy.flatbuffers.node import Node, NodeTable, NodeVector, NodeVTable, NodeField


class FlatbuffersParsingState(pparse.State):
    """Base class of flatbuffers parser states."""


# Element type (lower case schema name) -> (struct code, ListType hint) of the vectors read as one tuple.
SCALAR_VECTOR_FORMATS = {
    'bool': ('?', ListType.MIXED),
    'byte': ('b', ListType.BYTE),
    'short': ('h', ListType.INT),
    'ushort': ('H', ListType.INT),
    'int': ('i', ListType.INT),
    'uint': ('I', ListType.INT),
    'long': ('q', ListType.INT),
    'ulong': ('Q', ListType.INT),
    'float': ('f', ListType.FLOAT),
    'double': ('d', ListType.FLOAT),
}


def _follow_offset(ctx: pparse.NodeContext) -> None:
    offset = ctx.peek_int("u32")
    if offset < 4:
        raise pparse.UnsupportedFormatException("FlatBuffers reference does not point forward")
    ctx.skip(offset)


class FlatBuffersParsingComplete(FlatbuffersParsingState, pparse.CompleteState):
    """Terminal state: the node is complete."""


class FlatbuffersParsingVectorOfTables(FlatbuffersParsingState):


    def parse_data(self, node: pparse.Node) -> int:
        ctx = node.ctx()
        parser = ctx.parser()

        type_desc = ctx.type_desc()
        elem_desc = parser.schema.objects_by_index[type_desc['type']['index']]

        # Generate nodes for each table and append to descendants in Post

        # Hostile input: the offsets (4 bytes each) must all be there. Checked before the count is consumed,
        # so a short read leaves the state re-runnable.
        elem_count = parser.peek_u32(ctx)
        ctx.peek_exact(4 + elem_count * 4, "flatbuffers vector of tables")
        parser.read_u32(ctx)

        node._value = []
        for elem_idx in range(elem_count):
            # Advance to vector elem (offset to table)
            ctx.seek(node.tell() + ((elem_idx + 1) * 4))
            _follow_offset(ctx)
            # We're now at the target table.

            node._value.append(parser.new_node_table(node, elem_desc['name']))

        # Not until the loop is done do we try to submit descendants.

        # Note: With flatbuffers, we can easily not worry about descendants now.
        # TODO: Detect if Node.load(recursive=True)?
        for field in node._value:
            ctx.queue(field, required=parser.required_children)

        # We're done.
        ctx._next_state(FlatBuffersParsingComplete)
        return pparse.ASCEND


class FlatbuffersParsingBlob(FlatbuffersParsingState):
    """Leaf that reads one large ``ubyte``/``byte`` vector from its own range.

    Used for vectors above the parser's ``defer_bytes``: the field node restarts
    here (see ``FlatbuffersParsingVectorOfScalars``), so fetching the bytes never
    re-parses the table that holds them.
    """

    XML_FIELDS = ("nbytes", "signed")


    def __init__(self) -> None:
        self.nbytes: int = 0
        self.signed: bool = False


    def parse_data(self, node: pparse.Node) -> int:
        ctx = node.ctx()
        data = ctx.read_exact(self.nbytes, "flatbuffers byte vector")
        if self.signed:
            node._value = TypedTuple(struct.unpack(f'{self.nbytes}b', data), ListType.BYTE)
        else:
            node._value = TypedBytes(data, ListType.UBYTE)
        ctx._next_state(FlatBuffersParsingComplete)
        return pparse.ASCEND


class FlatbuffersParsingVectorOfScalars(FlatbuffersParsingState):


    def parse_data(self, node: pparse.Node) -> int:
        ctx = node.ctx()
        parser = ctx.parser()

        type_desc = ctx.type_desc()
        elem_count = parser.peek_u32(ctx)
        elem_size = type_desc['type']['element_size']
        element = type_desc['type']['element'].lower()

        if element in ('ubyte', 'byte') and elem_size * elem_count > parser.defer_bytes:
            # Large blob: leave it unloaded. The node restarts in FlatbuffersParsingBlob (at the
            # data start, exactly nbytes long), so loading it later reads only its own range.
            parser.read_u32(ctx)
            ctx._next_state(FlatbuffersParsingBlob)
            blob = ctx.state()
            blob.nbytes = elem_size * elem_count
            blob.signed = element == 'byte'
            node._value = pparse.UNLOADED_VALUE
            ctx._capture_init(node)
            return pparse.ASCEND

        # Hostile input: the elements must fit; the count and the elements are read together or not at all.
        data = ctx.read_exact(4 + elem_size * elem_count, f"flatbuffers vector of {element}")[4:]

        if element == 'ubyte':
            # ! TODO: This should be a special case for dumping.
            node._value = TypedBytes(data, ListType.UBYTE)
        elif element in SCALAR_VECTOR_FORMATS:
            fmt, list_type = SCALAR_VECTOR_FORMATS[element]
            node._value = TypedTuple(struct.unpack(f'<{elem_count}{fmt}', data), list_type)
        else:
            pparse.unexpected(f"flatbuffers vector of {type_desc['type']['element']!r} is not supported yet", node)
        ctx._next_state(FlatBuffersParsingComplete)
        return pparse.ASCEND


class FlatbuffersParsingString(FlatbuffersParsingState):


    def parse_data(self, node: pparse.Node) -> int:
        ctx = node.ctx()
        parser = ctx.parser()

        node._value = parser.read_string(ctx)
        ctx._next_state(FlatBuffersParsingComplete)
        return pparse.ASCEND


class FlatbuffersParsingVectorOfStrings(FlatbuffersParsingState):


    def parse_data(self, node: pparse.Node) -> int:
        ctx = node.ctx()
        parser = ctx.parser()

        # type_desc = ctx.type_desc()

        # Generate nodes for each string and append to descendants in Post
        elem_count = parser.peek_u32(ctx)
        ctx.peek_exact(4 + elem_count * 4, "flatbuffers vector of strings")
        parser.read_u32(ctx)

        node._value = []
        for elem_idx in range(elem_count):
            # Advance to vector elem (offset to table)
            ctx.seek(node.tell() + ((elem_idx + 1) * 4))
            _follow_offset(ctx)
            # We're now at the target string.
            node._value.append(parser.new_node_string(node))

        # Not until the loop is done do we try to submit descendants.

        # Note: With flatbuffers, we can easily not worry about descendants now.
        # TODO: Detect if Node.load(recursive=True)?
        for node_str in node._value:
            ctx.queue(node_str, required=parser.required_children)

        # We're done.
        ctx._next_state(FlatBuffersParsingComplete)
        return pparse.ASCEND


class FlatbuffersParsingUnion(FlatbuffersParsingState):


    def parse_data(self, node: pparse.Node) -> int:
        ctx = node.ctx()
        parser = ctx.parser()
        type_desc = ctx.type_desc()

        ctx._enum = parser.schema.enums[type_desc['type']['index']]
        utype = ctx.peek_unpack('<B', "flatbuffers union type")[0]
        member = parser.schema.union_member(ctx._enum, utype)
        ctx._utype = utype
        ctx.skip(1)

        if member is None:
            # NONE or a type the schema does not know: opaque, keep the raw type.
            node._value = utype
            ctx._next_state(FlatBuffersParsingComplete)
            return pparse.ASCEND

        # Convert node to a table node. (Not exercised by the test models yet.)
        ctx._enum_desc = member
        _follow_offset(ctx)
        ctx._utype_desc = type_desc
        ctx._type_desc = parser.schema.objects_by_index[member['union_type']['index']]
        ctx._next_state(FlatbuffersParsingVTable)
        return pparse.AGAIN


class FlatbuffersParsingTableField(FlatbuffersParsingState):


    def parse_data(self, node: pparse.Node) -> int:
        ctx = node.ctx()
        parser = ctx.parser()

        # TODO: Is this field a table, enum, vector of tables, vector of simples?
        # TODO: Route the field to the appropriate state.

        type_desc = ctx.type_desc()

        if type_desc['type']['base_type'].lower() == 'obj':
            node._value = parser.new_node_table_idx(node, type_desc['type']['index'])
            # TODO: Optionally ignore until dereferenced.
            ctx.queue(node._value, required=parser.required_children)
            return pparse.ASCEND

        if type_desc['type']['base_type'].lower() == 'vector':
            # TODO: All of these are good candidates for deferral.
            if type_desc['type']['element'].lower() == 'obj':
                ctx._next_state(FlatbuffersParsingVectorOfTables)
                return pparse.AGAIN
            if type_desc['type']['element'].lower() == 'ubyte' or type_desc['type']['element'].lower() in SCALAR_VECTOR_FORMATS:
                ctx._next_state(FlatbuffersParsingVectorOfScalars)
                return pparse.AGAIN
            if type_desc['type']['element'].lower() == 'string':
                ctx._next_state(FlatbuffersParsingVectorOfStrings)
                return pparse.AGAIN

        if type_desc['type']['base_type'].lower() == 'union':
            raise ValueError("A union should never reach FlatbuffersParsingTableField")
        if type_desc['type']['base_type'].lower() == 'utype':
            ctx._next_state(FlatbuffersParsingUnion)
            return pparse.AGAIN

        pparse.unexpected(f"unsupported flatbuffers field type {type_desc.get('type')!r}", node)


class FlatbuffersParsingTable(FlatbuffersParsingState):


    def parse_data(self, node: pparse.Node) -> int:
        ctx = node.ctx()
        parser = ctx.parser()

        # By design, for better or worse, we retry the whole state on retry after error.
        # Note: This could be incomplete.

        field_descs = {}
        for field in parser.schema.objects[ctx.type_desc()['name']].get('fields', []):
            if 'id' in field:
                field_descs[field['id']] = field
            else:
                # ! Weirdness here.
                # Field 0 has no id. Not sure if this is normal or expected.
                if 0 in field_descs:
                    pparse.unexpected(
                        f"schema object {ctx.type_desc()['name']!r} has several fields without an id", node
                    )
                field_descs[0] = field

        # We store all fields here, and only schema defined ones in node._value
        ctx._fields = OrderedDict()
        fields_by_name = OrderedDict()
        # Note: By design, for better or worse, we redo the whole loop if anything goes wrong and retry.
        for field_idx in ctx._field_offsets:
            # Go to start of table (for load order independence).
            ctx.seek(node.tell())

            if ctx._field_offsets[field_idx] == 0:
                continue

            field_offset = ctx._field_offsets[field_idx]
            if not 4 <= field_offset < ctx._table_size:
                raise pparse.UnsupportedFormatException("FlatBuffers field lies outside its table")
            ctx.skip(field_offset)

            if len(field_descs) <= field_idx:
                # Field not in schema. We'll generate node and forget for now.
                # TODO: Consider generating a name and decoding as a number of value types for discovery?
                ctx._fields[field_idx] = parser.new_node(node, state=FlatbuffersParsingTableField)
                continue

            log.debug(f"{ctx.type_desc()['name']}.{field_descs[field_idx]['name']} field at {ctx.tell():x}")

            if parser.is_simple(field_descs[field_idx]):
                ctx._fields[field_idx] = parser.new_node(
                    node, state=FlatbuffersParsingTableField, _type_desc=field_descs[field_idx]
                )
                fields_by_name[field_descs[field_idx]['name']] = parser.peek_simple(ctx._fields[field_idx].ctx())
                continue

            if field_descs[field_idx]['type']['base_type'].lower() == 'utype':
                # utype field_idx is followed by union field_idx, we'll handle both here.
                # Note: This is complex, but we don't want to "jump to reference".

                # Get utype value from current offset, reset, jump to union offset.
                utype = ctx.peek_unpack('<B', "flatbuffers union type")[0]
                utype_desc = field_descs[field_idx]
                name = utype_desc['name']
                member = parser.schema.union_member(parser.schema.enums[utype_desc['type']['index']], utype)
                union_offset = ctx._field_offsets.get(field_idx + 1, 0)
                if member is None or not union_offset:
                    # NONE, a type the schema does not know, or no value: opaque, keep the raw type.
                    if utype and member is None:
                        log.warning(f"unknown flatbuffers union type {utype} in {name} at {ctx.tell():x}")
                    fields_by_name[name] = utype
                    continue

                ctx.seek(node.tell())
                ctx.skip(union_offset)
                _follow_offset(ctx)
                ctx._fields[field_idx] = parser.new_node(
                    node,
                    state=FlatbuffersParsingVTable,
                    _type_desc=parser.schema.objects_by_index[member['union_type']['index']],
                )
                fields_by_name[name] = ctx._fields[field_idx]
                continue

            if field_descs[field_idx]['type']['base_type'].lower() == 'union':
                # Skipping union in favor of handling from utype
                continue

            _follow_offset(ctx)
            ctx._fields[field_idx] = parser.new_node(
                node, state=FlatbuffersParsingTableField, _type_desc=field_descs[field_idx]
            )
            fields_by_name[field_descs[field_idx]['name']] = ctx._fields[field_idx]

        node._value = fields_by_name

        # Not until the loop is done do we try to submit descendants.

        # Note: With flatbuffers, we can easily not worry about descendants now.
        # TODO: Detect if Node.load(recursive=True)?
        for field in node._value.values():
            if isinstance(field, pparse.Node):
                ctx.queue(field, required=parser.required_children)

        # We're done.
        ctx._next_state(FlatBuffersParsingComplete)
        return pparse.ASCEND


class FlatbuffersParsingVTable(FlatbuffersParsingState):


    def parse_data(self, node: pparse.Node) -> int:
        ctx = node.ctx()
        parser = ctx.parser()

        # Assuming ctx.tell() is at beginning of table.
        # By design, for better or worse, we retry the whole state on retry after error.

        ctx.seek(node.tell())
        ctx._vtable_offset = parser.peek_i32(ctx)
        if ctx._vtable_offset == 0:
            raise pparse.UnsupportedFormatException("FlatBuffers table points to itself as its vtable")
        # Go to vtable
        ctx.seek(node.tell() - ctx._vtable_offset)

        ctx._vtable_size = parser.peek_u16(ctx)
        if ctx._vtable_size < 4 or ctx._vtable_size % 2:
            raise pparse.UnsupportedFormatException("Invalid FlatBuffers vtable size")
        ctx.peek_exact(ctx._vtable_size, "flatbuffers vtable")
        parser.read_u16(ctx)
        ctx._table_size = parser.read_u16(ctx)
        if ctx._table_size < 4:
            raise pparse.UnsupportedFormatException("Invalid FlatBuffers table size")
        ctx._field_count = (ctx._vtable_size // 2) - 2
        ctx._field_offsets = OrderedDict()
        for i in range(ctx._field_count):
            ctx._field_offsets[i] = parser.read_u16(ctx)

        ctx._next_state(FlatbuffersParsingTable)
        return pparse.AGAIN


class FlatbuffersParsingRootTableOffset(FlatbuffersParsingState):


    def parse_data(self, node: pparse.Node) -> int:
        ctx = node.ctx()
        parser = ctx.parser()

        # Assuming that the parser has been advanced to the start of flatbuffers stream.
        table_offset = parser.read_u32(ctx, peek=True)
        node._value['root_abs_off'] = table_offset + ctx.tell()

        # Advance cursor to table.
        ctx.skip(table_offset)

        # Seed root table node
        root = parser.new_node_table(node, parser.schema.root_table_name)
        node._value['root_table'] = root
        ctx.queue(root, required=parser.required_children)

        # We're done.
        ctx._next_state(FlatBuffersParsingComplete)
        return pparse.ASCEND

        # raise pparse.EndOfNodeException("end of node in FlatbuffersParsingRootTableOffset")
        # parser.current = ctx.node().value
        # parser.current.ctx()._next_state(FlatbuffersParsingVTable)
