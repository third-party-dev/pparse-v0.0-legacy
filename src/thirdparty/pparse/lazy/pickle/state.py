#!/usr/bin/env python3

from __future__ import annotations

import codecs
import logging

log = logging.getLogger(__name__)

import struct
from typing import Any

import thirdparty.pparse.lib as pparse
from thirdparty.pparse.lazy.pickle import joblib
from thirdparty.pparse.lazy.pickle.meta import PklOp
from thirdparty.pparse.lazy.pickle.node import (
    CallNode,
    JoblibArrayNode,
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


def _pop_to_mark(ctx: pparse.NodeContext, op: Any, node: pparse.Node) -> list[Any]:
    """Pop the items above the topmost MARK (and the MARK) and return them in stack order."""
    for i in range(len(ctx.stack) - 1, -1, -1):
        if isinstance(ctx.stack[i], MarkNode):
            items = ctx.stack[i + 1 :]
            del ctx.stack[i:]
            return items
    pparse.unexpected(f"{op.alias} without a MARK", node)
    return []


def _text_param(op: Any) -> Any:
    """The value of a protocol 0 opcode whose parameter is a line of text."""
    line = op.param.rstrip(b"\r\n")
    if op.opcode == PklOp.INT:
        return {b"01": True, b"00": False}[line] if line in (b"00", b"01") else int(line)
    if op.opcode == PklOp.LONG:
        return int(line.rstrip(b"L"))
    if op.opcode == PklOp.FLOAT:
        return float(line)
    if op.opcode == PklOp.UNICODE:
        return line.decode("raw-unicode-escape")
    if len(line) < 2 or line[:1] not in b"'\"" or line[-1:] != line[:1]:
        raise ValueError("STRING parameter is not quoted")
    return codecs.escape_decode(line[1:-1])[0]


# What a malformed opcode sequence does to the VM (empty stack, unknown memo id, unhashable key, bad number).
_VM_ERRORS = (LookupError, TypeError, ValueError, AttributeError, struct.error)


class PickleParsingState(pparse.State):
    """Base class of pickle parser states."""


class PickleParsingReadlineParam(PickleParsingState):


    def parse_data(self, node: pparse.Node) -> int:
        ctx = node.ctx()
        # parser = ctx.parser()

        op = ctx.current_op
        # The parameter is a newline-terminated line (newline included).
        line = ctx.read_until(b"\n", max_len=0x4000 if op.opcode in (PklOp.GLOBAL, PklOp.INST) else 1 << 24)

        if op.opcode in (PklOp.GLOBAL, PklOp.INST) and op.param is not None:
            op.param2 = line
            ctx._next_state(PickleInterpreter)
            return pparse.AGAIN

        op.param = line
        if op.opcode in (PklOp.GLOBAL, PklOp.INST):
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


# Opcodes whose payload is a bytes object that may be left in the file (option ``defer_bytes``).
DEFERRABLE_BYTES_OPS = (PklOp.SHORT_BINBYTES, PklOp.BINBYTES, PklOp.BINBYTES8, PklOp.BYTEARRAY8)


class PickleParsingDeferredBytes(PickleParsingState):
    """A large bytes payload that the parse stepped over: read from its own range when the node is loaded."""

    def parse_data(self, node: pparse.Node) -> int:
        ctx = node.ctx()
        node._value = ctx.read_exact(ctx.left(), "pickle deferred bytes")
        ctx._next_state(PickleParsingComplete)
        return pparse.ASCEND


class PickleParsingLengthParam(PickleParsingState):


    def parse_data(self, node: pparse.Node) -> int:
        ctx = node.ctx()
        parser = ctx.parser()

        op = ctx.current_op
        limit = getattr(parser, "defer_bytes", 0)
        if limit and op.opcode in DEFERRABLE_BYTES_OPS and op.byte_len > limit:
            # The payload is stepped over, not read: it must be all there (its last byte is checked), and the
            # VM stack gets an UNLOADED node over exactly those bytes.
            from thirdparty.pparse.lazy.protobuf.state import require_payload

            require_payload(ctx, op.byte_len)
            op.param = parser.new_node(
                node, reader=ctx.reader().cursor(), length=op.byte_len, state=PickleParsingDeferredBytes,
                ctx_class=pparse.NodeContext,
            )  # fmt: skip
            ctx.skip(op.byte_len)
            ctx._next_state(PickleInterpreter)
            return pparse.AGAIN
        data = ctx.peek_exact(op.byte_len, "pickle opcode parameter")

        # Cast to correct primitive type.
        if op.opcode in [PklOp.LONG1, PklOp.LONG4]:
            op.param = int.from_bytes(data[0 : op.byte_len], "little", signed=True)
        elif op.opcode == PklOp.BINSTRING:  # a Python 2 str: text when it decodes, else the bytes
            try:
                op.param = data[0 : op.byte_len].decode("utf-8")
            except UnicodeDecodeError:
                op.param = bytes(data[0 : op.byte_len])
        elif op.opcode in [PklOp.BINUNICODE, PklOp.SHORT_BINUNICODE, PklOp.BINUNICODE8]:
            op.param = data[0 : op.byte_len].decode("utf-8", "surrogatepass")  # as pickle writes it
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
        if op.byte_len < 0:
            pparse.unexpected(f"{op.alias} with a negative length", node)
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
    value_push_ops: list[int] = [
        PklOp.SHORT_BINBYTES,
        PklOp.BINBYTES,
        PklOp.BINBYTES8,
        PklOp.BYTEARRAY8,
        PklOp.SHORT_BINSTRING,
        PklOp.BINSTRING,
        PklOp.BINUNICODE8,
    ]


    def parse_data(self, node: pparse.Node) -> int:
        try:
            return self._execute(node)
        except _VM_ERRORS as exc:
            op = node.ctx().current_op
            raise pparse.UnsupportedFormatException(
                f"pickle opcode {op.alias} at {op.tell()} does not fit the VM state: {type(exc).__name__}: {exc}"
            ) from exc


    def _execute(self, node: pparse.Node) -> int:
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
            value = tuple(ctx.stack[-3:])  # in stack order (the last item pushed is the last element)
            del ctx.stack[-3:]
            ctx.stack.append(value)
            _record(ctx, op)
            return pparse.AGAIN

        if op.opcode == PklOp.TUPLE2:
            if len(ctx.stack) < 2:
                pparse.unexpected("Missing TUPLE2 arguments.", node)
            value = tuple(ctx.stack[-2:])
            del ctx.stack[-2:]
            ctx.stack.append(value)
            _record(ctx, op)
            return pparse.AGAIN

        if op.opcode == PklOp.TUPLE1:
            if len(ctx.stack) < 1:
                pparse.unexpected("Missing TUPLE1 arguments.", node)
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
            if not ctx.stack:
                pparse.unexpected("BUILD without an object", node)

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
            if ctx.parser().joblib and joblib.wrapper_kind(obj) == "array":
                _joblib_start(ctx, node, obj)
            return pparse.AGAIN

        if op.opcode == PklOp.SETITEMS:
            # Expect dict before mark.
            mark_index = None
            for i in range(len(ctx.stack) - 1, -1, -1):
                if isinstance(ctx.stack[i], MarkNode):
                    mark_index = i
                    break
            if mark_index is None:
                pparse.unexpected("Mark not found for SETITEMS", node)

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

            # Roll up the key/value pairs above the MARK into the dictionary, in stream order.
            items = ctx.stack[mark_index + 1 :]
            if len(items) % 2:
                pparse.unexpected("SETITEMS with an odd number of items", node)
            del ctx.stack[mark_index + 1 :]
            for i in range(0, len(items), 2):
                dict_obj[items[i]] = items[i + 1]

            # if isinstance(dict_obj, ReduceNode):
            #     breakpoint()

            # Consume the MARK
            ctx.stack.pop()

            _record(ctx, op)

            # TODO: Record instructions that involve tuple.
            return pparse.AGAIN

        if op.opcode == PklOp.ADDITEMS:
            items = _pop_to_mark(ctx, op, node)
            target = ctx.stack[-1] if ctx.stack else None
            if isinstance(target, CallNode):
                target.extend(items)
                _record(ctx, op)
                return pparse.AGAIN
            if not isinstance(target, set):
                pparse.unexpected(f"ADDITEMS on a {type(target).__name__} is not supported yet", node)
            try:
                target.update(items)
            except TypeError:
                pparse.unexpected("ADDITEMS with an unhashable item", node)
            _record(ctx, op)
            return pparse.AGAIN

        if op.opcode == PklOp.APPENDS:
            # Expect dict before mark.
            mark_index = None
            for i in range(len(ctx.stack) - 1, -1, -1):
                if isinstance(ctx.stack[i], MarkNode):
                    mark_index = i
                    break
            if mark_index is None:
                pparse.unexpected("Mark not found for APPENDS", node)

            arr_obj = ctx.stack[mark_index - 1]

            # ! Note: arr_obj can be a REDUCE_CALL/NEW_CALL here.
            """
                Presumably, REDUCE_CALL can be associated with any SET* type.
                Therefore, we need to consider a way to adjust the kind of
                type REDUCE_CALL represents relative to the SET* subtype.
                ... for now I'm only doing `dict`.
            """
            if not isinstance(arr_obj, (list, CallNode)):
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
            # The stack holds [..., module, qualname]: the name is on top (pickle STACK_GLOBAL).
            name = ctx.stack.pop()
            mod = ctx.stack.pop()
            # TODO: Track this import better?
            ctx.stack.append((mod, name))
            _record(ctx, op)
            return pparse.AGAIN

        if op.opcode == PklOp.FRAME:
            # Skipping Frame. Supposedly only a chunk wrapper.
            _record(ctx, op)
            return pparse.AGAIN

        if op.opcode in PickleInterpreter.value_push_ops:
            # Byte and string payloads (joblib object arrays and sklearn states use SHORT_BINBYTES).
            ctx.stack.append(op.param)
            _record(ctx, op)
            return pparse.AGAIN

        if op.opcode == PklOp.POP:
            if not ctx.stack:
                pparse.unexpected("POP on an empty stack", node)
            ctx.stack.pop()
            _record(ctx, op)
            return pparse.AGAIN

        if op.opcode == PklOp.DUP:
            if not ctx.stack:
                pparse.unexpected("DUP on an empty stack", node)
            ctx.stack.append(ctx.stack[-1])
            _record(ctx, op)
            return pparse.AGAIN

        if op.opcode in (PklOp.POP_MARK, PklOp.LIST, PklOp.DICT, PklOp.FROZENSET):
            items = _pop_to_mark(ctx, op, node)
            if op.opcode == PklOp.LIST:
                ctx.stack.append(items)
            elif op.opcode == PklOp.FROZENSET:
                try:
                    ctx.stack.append(frozenset(items))
                except TypeError:
                    pparse.unexpected("FROZENSET with an unhashable item", node)
            elif op.opcode == PklOp.DICT:
                if len(items) % 2:
                    pparse.unexpected("DICT with an odd number of items", node)
                ctx.stack.append({items[i]: items[i + 1] for i in range(0, len(items), 2)})
            _record(ctx, op)
            return pparse.AGAIN

        # Protocol 0 and 1: parameters as text, instances built from the items above a MARK.
        if op.opcode in (PklOp.INT, PklOp.LONG, PklOp.FLOAT, PklOp.STRING, PklOp.UNICODE):
            ctx.stack.append(_text_param(op))
            _record(ctx, op)
            return pparse.AGAIN

        if op.opcode == PklOp.PUT:
            ctx.memo[int(op.param)] = ctx.stack[-1]
            _record(ctx, op)
            return pparse.AGAIN

        if op.opcode == PklOp.GET:
            ctx.stack.append(ctx.memo[int(op.param)])
            _record(ctx, op)
            return pparse.AGAIN

        if op.opcode == PklOp.PERSID:
            name = op.param.rstrip(b"\r\n").decode("utf-8", "replace")
            ctx.stack.append(PersistentNode.derive(op, {'id': None, 'arg': name}))
            _record(ctx, op)
            return pparse.AGAIN

        if op.opcode in (PklOp.INST, PklOp.OBJ):
            items = _pop_to_mark(ctx, op, node)
            module_call = (op.param, op.param2) if op.opcode == PklOp.INST else items.pop(0)
            newop = ReduceNode.derive_call(op, module_call, tuple(items))
            ctx.stack.append(newop)
            _record(ctx, newop)
            return pparse.AGAIN

        if op.opcode == PklOp.NEWOBJ_EX:
            kwargs, args, module_call = ctx.stack.pop(), ctx.stack.pop(), ctx.stack.pop()
            newop = NewNode.derive_call(op, module_call, args)
            newop._value['kwargs'] = kwargs
            ctx.stack.append(newop)
            _record(ctx, newop)
            return pparse.AGAIN

        if op.opcode in (PklOp.EXT1, PklOp.EXT2, PklOp.EXT4):
            # A code of the copyreg extension registry: the class it stands for is not in the file.
            ctx.stack.append(("copyreg", f"extension {op.param}"))
            _record(ctx, op)
            return pparse.AGAIN

        pparse.unexpected(f"pickle opcode {op.alias} is not supported yet", node)


def _joblib_start(ctx: Any, node: pparse.Node, wrapper: CallNode) -> None:
    """After a NumpyArrayWrapper's BUILD: read the inline array next (TASK-101)."""
    info = joblib.describe(wrapper, node)
    ctx.joblib_pending = {"info": info, "pad": None}
    if info["hasobject"]:
        # An object array is a complete nested pickle: interpret it with a fresh VM, keep the outer one.
        ctx.nested.append(
            {
                "proto": ctx.proto,
                "stack": ctx.stack,
                "memo": ctx.memo,
                "next_memo": ctx.next_memo,
                "pending": ctx.joblib_pending,
                "start": ctx.tell(),
            }
        )
        ctx.proto, ctx.stack, ctx.memo, ctx.next_memo, ctx.joblib_pending = None, [], {}, 0, None
        if len(ctx.nested) > 32:
            raise pparse.UnsupportedFormatException("joblib object arrays nested too deeply", offset=ctx.tell())
        ctx._next_state(PickleParsingOpCode)
    elif info["alignment"] is not None:
        ctx._next_state(JoblibArrayPad)
    else:
        ctx._next_state(JoblibArrayData)


def _joblib_replace(ctx: Any, arr: JoblibArrayNode) -> None:
    """Put the array where the wrapper was on the VM stack, as joblib's load_build does."""
    if not ctx.stack or joblib.wrapper_kind(ctx.stack[-1]) != "array":
        raise pparse.UnsupportedFormatException("joblib array wrapper is no longer on the stack", offset=ctx.tell())
    arr._value["wrapper"] = ctx.stack[-1]
    ctx.stack[-1] = arr
    _record(ctx, arr)


class JoblibArrayPad(PickleParsingState):
    """The pad-count byte and the fill before a joblib array (count byte + fill read together)."""


    def parse_data(self, node: pparse.Node) -> int:
        ctx = node.ctx()
        offset = ctx.tell()
        count = ctx.peek_exact(1, "joblib pad count")[0]
        raw = ctx.peek_exact(1 + count, "joblib alignment fill")
        base = ctx.parser().source().open().tell()
        ctx.joblib_pending["pad"] = joblib.pad_region(offset, raw, base, ctx.joblib_pending["info"]["alignment"])
        ctx.skip(1 + count)
        ctx._next_state(JoblibArrayData)
        return pparse.AGAIN


class JoblibArrayData(PickleParsingState):
    """The raw bytes of a joblib array: bounded by the remaining data, skipped, never read."""


    def parse_data(self, node: pparse.Node) -> int:
        ctx = node.ctx()
        pending = ctx.joblib_pending
        nbytes = pending["info"]["nbytes"]
        left = ctx.left()
        if nbytes > left:
            raise ctx.not_enough(nbytes, left, "joblib array data")
        offset = ctx.tell()
        value = {**pending["info"], "offset": offset, "pad": pending["pad"], "object_data": None}
        arr = JoblibArrayNode.create(ctx, offset, nbytes, value)
        ctx.skip(nbytes)
        ctx.joblib_pending = None
        _joblib_replace(ctx, arr)
        ctx._next_state(PickleParsingOpCode)
        return pparse.AGAIN


def _joblib_end_nested(ctx: Any, op: OpNode) -> None:
    """STOP of an object array's nested pickle: restore the outer VM and replace the wrapper."""
    result = ctx.stack[-1] if ctx.stack else None
    saved = ctx.nested.pop()
    ctx.proto, ctx.stack, ctx.memo, ctx.next_memo = saved["proto"], saved["stack"], saved["memo"], saved["next_memo"]
    ctx.joblib_pending = None
    start = saved["start"]
    info = saved["pending"]["info"]
    value = {**info, "offset": start, "pad": None, "object_data": result}
    _joblib_replace(ctx, JoblibArrayNode.create(ctx, start, ctx.tell() - start, value))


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
                if ctx.nested:
                    _joblib_end_nested(ctx, op)
                    ctx._next_state(PickleParsingOpCode)
                    return pparse.AGAIN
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
        limit = 1 if getattr(parser, "single_stream", False) else getattr(parser, "max_streams", 0)
        if (limit and len(node._value) >= limit) or node.ends_at(ctx.tell()):
            # We're done.
            ctx._next_state(PickleParsingComplete)
            return pparse.ASCEND

        ctx.peek_exact(1, "pickle opcode")  # at least one opcode must follow

        # ! TODO: Consider handling PROTO as part of the stream.
        # Let Node.load() drive (queue=True).
        pkl_stream = parser.new_node(
            node, value=None, node_class=Node, ctx_class=NodeVmContext, state=PickleParsingOpCode, queue=True, required=True
        )
        node._value.append(pkl_stream)

        # parent = parser.current
        # newpkl = NodePickle(parent, ctx.reader())
        # newpkl.ctx()._next_state(PickleParsingOpCode)
        # parent.value.append(newpkl)
        # parser.current = newpkl
        log.debug("Starting new pkl stream.")

        return pparse.AGAIN
