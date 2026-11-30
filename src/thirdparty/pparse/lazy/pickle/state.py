#!/usr/bin/env python3

from __future__ import annotations

import logging

log = logging.getLogger(__name__)

import struct

import thirdparty.pparse.lib as pparse
from thirdparty.pparse.lazy.pickle.meta import PklOp
from thirdparty.pparse.lazy.pickle.node import (
    CallNode,
    MarkNode,
    NewNode,
    Node,
    NodeVmContext,
    OpNode,
    PersistentNode,
    ReduceNode,
)


def _record(ctx: pparse.NodeContext, op: pparse.Node) -> None:
    """Append ``op`` to the VM history unless the parser was configured with keep_history=False."""
    if ctx.parser().keep_history:
        ctx.history.append(op)


# from thirdparty.pparse.lazy.pickle.node import NodePickle, NodePickleArray


class PickleParsingState(pparse.State):
    """Base class of pickle parser states."""


class PickleParsingReadlineParam(PickleParsingState):


    def parse_data(self, node: pparse.Node) -> int:
        ctx = node.ctx()
        # parser = ctx.parser()

        op = ctx.current_op
        # The parameter is a newline-terminated line (newline included).
        line = ctx.read_until(b"\n", max_len=0x4000)

        if op.opcode == PklOp.GLOBAL and op.param is not None:
            op.param2 = line
            ctx._next_state(PickleInterpreter)
            return pparse.AGAIN

        op.param = line
        if op.opcode == PklOp.GLOBAL:
            # Keep going.
            return pparse.AGAIN
        ctx._next_state(PickleInterpreter)
        return pparse.AGAIN


class PickleParsingSimpleParam(PickleParsingState):


    def parse_data(self, node: pparse.Node) -> int:
        ctx = node.ctx()
        # parser = ctx.parser()

        op = ctx.current_op
        data = ctx.peek_exact(op.pbytes, "simple pickle opcode")

        op.param = struct.unpack(op.fmt, data)[0]
        ctx.skip(op.pbytes)
        ctx._next_state(PickleInterpreter)

        return pparse.AGAIN


class PickleParsingLengthParam(PickleParsingState):


    def parse_data(self, node: pparse.Node) -> int:
        ctx = node.ctx()
        # parser = ctx.parser()

        op = ctx.current_op
        data = ctx.peek_exact(op.byte_len, "pickle opcode parameter")

        # Cast to correct primitive type.
        if op.opcode in [PklOp.LONG1, PklOp.LONG4]:
            op.param = int.from_bytes(data[0 : op.byte_len], "little", signed=True)
        elif op.opcode in [
            PklOp.BINSTRING,
            PklOp.BINUNICODE,
            PklOp.SHORT_BINUNICODE,
            PklOp.BINUNICODE8,
        ]:
            op.param = data[0 : op.byte_len].decode("utf-8")
        else:
            op.param = data[0 : op.byte_len]

        ctx.skip(op.byte_len)
        ctx._next_state(PickleInterpreter)

        return pparse.AGAIN


class PickleParsingLengthPrefix(PickleParsingState):


    def parse_data(self, node: pparse.Node) -> int:
        ctx = node.ctx()
        # parser = ctx.parser()

        op = ctx.current_op
        data = ctx.peek_exact(op.lbytes, "simple pickle opcode")

        op.byte_len = struct.unpack(op.fmt, data[0 : op.lbytes])[0]
        ctx.skip(op.lbytes)
        ctx._next_state(PickleParsingLengthParam)

        return pparse.AGAIN


class PickleInterpreter(PickleParsingState):
    scalar_append_ops: list[int] = [
        PklOp.BINUNICODE,  # unsigned
        PklOp.BININT2,  # unsigned
        PklOp.BININT1,  # unsigned
        PklOp.BININT,  # signed
        PklOp.BINFLOAT,  # signed
        PklOp.LONG1,  # signed
        PklOp.LONG4,  # signed
    ]


    def parse_data(self, node: pparse.Node) -> int:
        ctx = node.ctx()
        # parser = ctx.parser()
        op = ctx.current_op
        # All parameters have been consumed: the opcode's byte range is now known.
        if not op.has_length():
            op.set_length(ctx.tell() - op.tell())

        # Setup for next opcode before we handle current op.
        ctx._next_state(PickleParsingOpCode)

        if op.opcode == PklOp.PROTO:
            if ctx.proto is not None:
                raise pparse.UnsupportedFormatException("PROTO defined twice in single stream?!")
            ctx.proto = op.param
            _record(ctx, op)
            return pparse.AGAIN

        if op.opcode == PklOp.EMPTY_DICT:
            ctx.stack.append({})
            _record(ctx, op)
            return pparse.AGAIN

        if op.opcode == PklOp.EMPTY_LIST:
            ctx.stack.append([])
            _record(ctx, op)
            return pparse.AGAIN

        if op.opcode == PklOp.EMPTY_SET:
            ctx.stack.append(set())
            _record(ctx, op)
            return pparse.AGAIN

        if op.opcode == PklOp.EMPTY_TUPLE:
            ctx.stack.append(tuple())
            _record(ctx, op)
            return pparse.AGAIN

        if op.opcode in [PklOp.BINPUT, PklOp.LONG_BINPUT]:
            ctx.memo[op.param] = ctx.stack[-1]
            _record(ctx, op)
            return pparse.AGAIN

        if op.opcode == PklOp.MARK:
            # Note: Not sure if we need to be more explicit.
            ctx.stack.append(MarkNode.derive(op, None))
            _record(ctx, op)
            return pparse.AGAIN

        if op.opcode in PickleInterpreter.scalar_append_ops:
            ctx.stack.append(op.param)
            _record(ctx, op)
            return pparse.AGAIN

        if op.opcode == PklOp.GLOBAL:
            ctx.stack.append((op.param, op.param2))
            _record(ctx, op)
            return pparse.AGAIN

        if op.opcode == PklOp.TUPLE:
            # Build Tuple
            value = tuple()
            entry = ctx.stack.pop()
            while not isinstance(entry, MarkNode):
                value = (entry, *value)
                entry = ctx.stack.pop()

            # Remove MarkNode and push tuple.
            ctx.stack.append(value)
            _record(ctx, op)

            # TODO: Record instructions that involve tuple.
            return pparse.AGAIN

        if op.opcode == PklOp.BINPERSID:
            arg = ctx.stack.pop()
            ctx.stack.append(PersistentNode.derive(op, {'id': op.param, 'arg': arg}))
            _record(ctx, op)
            return pparse.AGAIN

        if op.opcode == PklOp.TUPLE3:
            if len(ctx.stack) < 3:
                pparse.unexpected("TUPLE3 with fewer than 3 stack items", node)
            value = (ctx.stack.pop(), ctx.stack.pop(), ctx.stack.pop())
            ctx.stack.append(value)
            _record(ctx, op)
            return pparse.AGAIN

        if op.opcode == PklOp.TUPLE2:
            if len(ctx.stack) < 2:
                raise Exception("Missing TUPLE2 arguments.")
            value = (ctx.stack.pop(), ctx.stack.pop())
            ctx.stack.append(value)
            _record(ctx, op)
            return pparse.AGAIN

        if op.opcode == PklOp.TUPLE1:
            if len(ctx.stack) < 1:
                raise Exception("Missing TUPLE1 arguments.")
            value = tuple([ctx.stack.pop()])
            ctx.stack.append(value)
            _record(ctx, op)
            return pparse.AGAIN

        if op.opcode == PklOp.NEWFALSE:
            ctx.stack.append(False)
            _record(ctx, op)
            return pparse.AGAIN

        if op.opcode == PklOp.NEWTRUE:
            ctx.stack.append(True)
            _record(ctx, op)
            return pparse.AGAIN

        if op.opcode == PklOp.NONE:
            ctx.stack.append(None)
            _record(ctx, op)
            return pparse.AGAIN

        if op.opcode == PklOp.REDUCE:
            arg = ctx.stack.pop()
            module_call = ctx.stack.pop()
            newop = ReduceNode.derive_call(op, module_call, arg)
            ctx.stack.append(newop)
            _record(ctx, newop)
            return pparse.AGAIN

        if op.opcode in [PklOp.BINGET, PklOp.LONG_BINGET]:
            ctx.stack.append(ctx.memo[op.param])
            _record(ctx, op)
            return pparse.AGAIN

        if op.opcode == PklOp.SETITEM:
            value = ctx.stack.pop()
            key = ctx.stack.pop()
            dict_obj = ctx.stack[-1]
            dict_obj[key] = value
            _record(ctx, op)
            return pparse.AGAIN

        if op.opcode == PklOp.APPEND:
            value = ctx.stack.pop()
            arr_obj = ctx.stack[-1]
            arr_obj.append(value)
            _record(ctx, op)
            return pparse.AGAIN

        if op.opcode == PklOp.NEWOBJ:
            class_args = ctx.stack.pop()
            class_name = ctx.stack.pop()
            newop = NewNode.derive_call(op, class_name, class_args)
            ctx.stack.append(newop)
            _record(ctx, newop)
            return pparse.AGAIN

        if op.opcode == PklOp.BUILD:
            """
                BUILD reloads an object's state. If stack[-2] has __setstate__() we'd
                use that to set object state from stack[-1]. Otherwise we use
                __dict__.update() to load the state of stack[-2] with stack[-1].

                In both cases, we do nothing in our safe interpreter, simply save state
                in a member variable to possibly load later.
            """

            # Consume state
            state = ctx.stack.pop()

            # Note: Top of stack should be an object (or dict).
            # Assuming always ReduceNode/NewNode for now.
            if not isinstance(ctx.stack[-1], CallNode):
                pparse.unexpected(
                    f"BUILD on a {type(ctx.stack[-1]).__name__} (only REDUCE/NEWOBJ objects are supported)", node
                )

            # Reference object and store reference to state
            obj = ctx.stack[-1]
            obj.state = state

            _record(ctx, op)
            return pparse.AGAIN

        if op.opcode == PklOp.SETITEMS:
            # Expect dict before mark.
            mark_index = None
            for i in range(len(ctx.stack) - 1, -1, -1):
                if isinstance(ctx.stack[i], MarkNode):
                    mark_index = i
                    break
            if mark_index is None:
                raise Exception("Mark not found for SETITEMS")

            dict_obj = ctx.stack[mark_index - 1]

            # ! Note: dict_obj can be a REDUCE_CALL here.
            """
                Presumably, REDUCE_CALL can be associated with any SET* type.
                Therefore, we need to consider a way to adjust the kind of
                type REDUCE_CALL represents relative to the SET* subtype.
                ... for now I'm only doing `dict`.
            """
            if not isinstance(dict_obj, (dict, CallNode)):
                pparse.unexpected(f"SETITEMS on a {type(dict_obj).__name__} is not supported yet", node)

            # Roll up stack into dictionary up to MARK
            while len(ctx.stack) > mark_index + 1:
                value = ctx.stack.pop()
                key = ctx.stack.pop()
                dict_obj[key] = value

            # if isinstance(dict_obj, ReduceNode):
            #     breakpoint()

            # Consume the MARK
            ctx.stack.pop()

            _record(ctx, op)

            # TODO: Record instructions that involve tuple.
            return pparse.AGAIN

        if op.opcode == PklOp.APPENDS:
            # Expect dict before mark.
            mark_index = None
            for i in range(len(ctx.stack) - 1, -1, -1):
                if isinstance(ctx.stack[i], MarkNode):
                    mark_index = i
                    break
            if mark_index is None:
                raise Exception("Mark not found for APPENDS")

            arr_obj = ctx.stack[mark_index - 1]

            # ! Note: arr_obj can be a REDUCE_CALL/NEW_CALL here.
            """
                Presumably, REDUCE_CALL can be associated with any SET* type.
                Therefore, we need to consider a way to adjust the kind of
                type REDUCE_CALL represents relative to the SET* subtype.
                ... for now I'm only doing `dict`.
            """
            if not isinstance(arr_obj, list):
                pparse.unexpected(f"APPENDS on a {type(arr_obj).__name__} is not supported yet", node)

            # Move after MARK to end of array slice into array
            arr_obj.extend(ctx.stack[mark_index + 1 :])

            # Truncate from MARK to end of stack inclusive
            ctx.stack = ctx.stack[:mark_index]

            _record(ctx, op)

            # TODO: Record instructions that involve tuple.
            return pparse.AGAIN

        if op.opcode == PklOp.SHORT_BINUNICODE:
            ctx.stack.append(op.param)
            _record(ctx, op)
            return pparse.AGAIN

        if op.opcode == PklOp.MEMOIZE:
            ctx.memo[ctx.next_memo] = ctx.stack[-1]
            ctx.next_memo += 1
            _record(ctx, op)
            return pparse.AGAIN

        if op.opcode == PklOp.STACK_GLOBAL:
            mod = ctx.stack.pop()
            name = ctx.stack.pop()
            # TODO: Track this import better?
            ctx.stack.append((mod, name))
            _record(ctx, op)
            return pparse.AGAIN

        if op.opcode == PklOp.FRAME:
            # Skipping Frame. Supposedly only a chunk wrapper.
            _record(ctx, op)
            return pparse.AGAIN

        pparse.unexpected(f"pickle opcode {op.alias} is not supported yet", node)


class PickleParsingOpCode(PickleParsingState):


    def parse_data(self, node: pparse.Node) -> int:
        ctx = node.ctx()

        data = ctx.read_exact(1, "pickle opcode")

        op = OpNode.create(ctx, data[0], ctx.tell() - 1)
        # if ctx.tell() > 16674:
        #    breakpoint()
        ctx.current_op = op

        # Get the next opcode.
        if PklOp.no_params(data[0]):
            if op.opcode == PklOp.STOP:
                op.set_length(1)
                # End of the Pickle stream, pop it.
                node._value = ctx.stack
                ctx.finish(node)
                _record(ctx, op)
                return pparse.ASCEND

            # Do interpreter with new code.
            ctx._next_state(PickleInterpreter)
            return pparse.AGAIN
        elif PklOp.is_simple(data[0]):
            ctx._next_state(PickleParsingSimpleParam)
            return pparse.AGAIN
        elif PklOp.has_length(data[0]):
            ctx._next_state(PickleParsingLengthPrefix)
            return pparse.AGAIN
        elif PklOp.is_readline(data[0]):
            ctx._next_state(PickleParsingReadlineParam)
            return pparse.AGAIN
        else:
            raise pparse.UnsupportedFormatException(f"Invalid pickle opcode: {hex(data[0])}")


class PickleParsingComplete(PickleParsingState, pparse.CompleteState):
    """Terminal state: the node is complete."""


class PickleParsingPickleStream(PickleParsingState):


    def parse_data(self, node: pparse.Node) -> int:
        ctx = node.ctx()
        parser = ctx.parser()

        # End of the pickle data (offsets are absolute: the data may not start at 0).
        if ctx.tell() >= node.tell() + node.length():
            # We're done.
            ctx._next_state(PickleParsingComplete)
            return pparse.ASCEND

        ctx.peek_exact(1, "pickle opcode")  # at least one opcode must follow

        # ! TODO: Consider handling PROTO as part of the stream.
        # Let Node.load() drive (queue=True).
        pkl_stream = parser.new_node(
            node, value=None, node_class=Node, ctx_class=NodeVmContext, state=PickleParsingOpCode, queue=True
        )
        node._value.append(pkl_stream)

        # parent = parser.current
        # newpkl = NodePickle(parent, ctx.reader())
        # newpkl.ctx()._next_state(PickleParsingOpCode)
        # parent.value.append(newpkl)
        # parser.current = newpkl
        log.debug("Starting new pkl stream.")

        return pparse.AGAIN
