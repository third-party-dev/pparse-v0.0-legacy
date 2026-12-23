#!/usr/bin/env python3
"""Pickle parse-tree nodes.

Besides the stream ``Node`` the parser walks, the pickle VM *derives* objects
while interpreting opcodes (calls, persistent ids, marks, the opcodes
themselves). Rule R1 says such objects are nodes, so they are modelled as
``PickleNode`` subclasses: synthetic nodes (no context, value set at
creation) whose reader covers the opcode bytes that produced them. In pdb,
``node.tell()`` therefore points at the producing opcode in the pickle data.

The call nodes keep the dict-like behaviour of the old ``ReduceCall`` /
``NewCall`` classes (``node[key]``, ``key in node``, ``node.keys()``, ...):
their mapping protocol reads and writes the ``entries`` populated by
``SETITEM``/``SETITEMS``.
"""

from __future__ import annotations

import logging
from typing import Any, Dict, Iterator, Optional

log = logging.getLogger(__name__)

import io
import thirdparty.pparse.lib as pparse
from thirdparty.pparse.lazy.pickle.meta import PklOp
from thirdparty.pparse.lib.plain import short_repr
from thirdparty.pparse.dump import Dumper, _print_cb


def try_decode_and_strip(val: Any) -> str:
    newval = val
    if isinstance(val, bytes):
        newval = val.decode("utf-8")
    return newval.strip()


class NodeVmContext(pparse.NodeContext):
    """Context of a pickle stream node: the state of the (safe) pickle VM."""

    XML_FIELDS = ("proto", "current_op", "stack", "memo", "next_memo", "history", "joblib_pending", "nested")


    def __init__(self, parent: Optional[pparse.Node], reader: pparse.Range, parser: pparse.Parser) -> None:
        if type(reader).__name__ != "Range":
            raise Exception("protobuf NodeContext reader must be a pparse.Range")
        super().__init__(parent, reader, parser)

        self.proto: Any = None
        self.current_op: Optional[OpNode] = None
        self.stack: list[Any] = []
        self.memo: dict[int, Any] = {}
        self.next_memo: int = 0

        # Note: Save the history to the node, forever allocating that memory.
        #       (Disable with the pickle parser option keep_history=False.)
        self.history: list[Any] = []

        # joblib (TASK-101): the array wrapper whose inline bytes are being read, and the saved
        # outer VM state while a nested pickle (an object array) is interpreted.
        self.joblib_pending: Optional[dict[str, Any]] = None
        self.nested: list[dict[str, Any]] = []


class Node(pparse.Node):


    def _dump_steps(self, depth: int = 0, step: int = 2, dumper: Optional[PickleDumper] = None) -> Any:
        if not dumper:
            dumper = PickleDumper()
        # TODO: Consider the ReduceCall dict AND _value.
        return dumper._dispatch("Node", self._value, '', depth=depth, step=step)


class PickleNode(Node):
    """Base class of synthetic nodes derived by the pickle VM."""


    @classmethod
    def derive(cls, op: OpNode, value: Any) -> PickleNode:
        """Create a synthetic node covering the same bytes as ``op``.

        Args:
            op: The opcode node that produced this object.
            value: The node's value.

        Returns:
            The new node.
        """
        return cls.synthetic(op._reader, value)


class OpNode(PickleNode):
    """One pickle opcode: its byte range is the opcode plus its parameters.

    ``_value`` is ``{'opcode', 'param', 'param2', 'byte_len'}``; the static
    opcode properties (``alias``, ``pbytes``, ``lbytes``, ``fmt``) are derived
    from ``opcode``.
    """


    @classmethod
    def create(cls, ctx: pparse.NodeContext, opcode: int, offset: int) -> OpNode:
        """Create an opcode node starting at ``offset`` (length set once its params are read).

        Args:
            ctx: The stream node's context (supplies a reader over the data).
            opcode: The opcode byte.
            offset: Absolute offset of the opcode byte.
        """
        # A plain cursor: the length is unknown until the parameters are read (set_length()).
        cursor = ctx.reader().cursor()
        cursor.seek(offset)
        return cls.synthetic(cursor, {'opcode': opcode, 'param': None, 'param2': None, 'byte_len': 0})


    @property
    def opcode(self) -> int:
        return self._value['opcode']


    @property
    def alias(self) -> str:
        return PklOp.alias(self.opcode)


    @property
    def pbytes(self) -> int:
        return PklOp.pbytes(self.opcode)


    @property
    def lbytes(self) -> int:
        return PklOp.lbytes(self.opcode)


    @property
    def fmt(self) -> str:
        return PklOp.fmt(self.opcode)


    @property
    def param(self) -> Any:
        return self._value['param']


    @param.setter
    def param(self, value: Any) -> None:
        self._value['param'] = value


    @property
    def param2(self) -> Any:
        """Second parameter (``GLOBAL`` name)."""
        return self._value['param2']


    @param2.setter
    def param2(self, value: Any) -> None:
        self._value['param2'] = value


    @property
    def byte_len(self) -> int:
        """Length of a length-prefixed parameter payload."""
        return self._value['byte_len']


    @byte_len.setter
    def byte_len(self, value: int) -> None:
        self._value['byte_len'] = value


    @property
    def byte_offset(self) -> int:
        """Absolute offset of the opcode byte (same as ``tell()``)."""
        return self.tell()


    def __repr__(self) -> str:
        if self.param is not None and self.param2 is not None:
            return f"{self.alias}({self.param, self.param2})"
        elif self.param is not None:
            return f"{self.alias}({self.param})"
        return f"{self.alias}()"


class MarkNode(PickleNode):
    """A ``MARK`` on the VM stack (only ever lives in the VM context)."""


    def __repr__(self) -> str:
        return "**MARK**"


class PersistentNode(PickleNode):
    """A ``BINPERSID`` persistent-id call. ``_value`` is ``{'id', 'arg'}``."""


    @property
    def id(self) -> Any:
        return self._value['id']


    @property
    def arg(self) -> Any:
        return self._value['arg']


    def __repr__(self) -> str:
        return f"PERSID_CALL(\n  arg={short_repr(self.arg)}\n)"


    def pparse_repr(self, depth: int = 0, step: str = " ") -> str:
        from thirdparty.pparse.steps import drive

        return drive(self._pparse_repr_steps(depth, step))


    def _pparse_repr_steps(self, depth: int, step: str) -> Any:
        from thirdparty.pparse.utils import repr_steps

        res = ["PERSID_CALL(  # PERSID_CALL\n"]
        spacer = depth * step
        res.append(f"{spacer}{step}id: {self.id}\n")
        res.append(f"{spacer}{step}arg: ")
        res.append(f"{(yield repr_steps(self.arg, depth + 1, step))}")
        res.append(f"{spacer})")
        return "".join(res)


    def _dump_steps(self, depth: int = 0, step: int = 2, dumper: Optional[PickleDumper] = None) -> Any:
        return (dumper or PickleDumper())._dump_persidcall_wrapper(obj=self, depth=depth, step=step)


class CallNode(PickleNode):
    """Base of ``REDUCE``/``NEWOBJ`` calls.

    ``_value`` is ``{'module_call', 'module', 'function', 'arg', 'state', 'entries'}``:

    - ``module_call``: the ``(module, name)`` pair as found in the pickle.
    - ``module`` / ``function``: decoded, stripped names.
    - ``arg``: the call arguments.
    - ``state``: the object state set by ``BUILD`` (or ``None``).
    - ``entries``: items set by ``SETITEM``/``SETITEMS`` (the mapping protocol).
    - ``items`` (only when used): items added by ``APPEND``/``APPENDS``/``ADDITEMS`` to a list or set subclass.
    - ``kwargs`` (only for ``NEWOBJ_EX``): keyword arguments.

    ``module_call`` is another call node when the callable itself was computed (``functools.partial``, ``getattr``);
    ``module`` and ``function`` then name the inner callable, with ``()`` appended for each level.
    """

    _repr_name = "CALL"


    @classmethod
    def derive_call(cls, op: OpNode, module_call: Any, arg: Any) -> CallNode:
        if isinstance(module_call, CallNode):
            module, function = module_call.module, f"{module_call.function}()"
        else:
            names = module_call
            if isinstance(names, PersistentNode):  # legacy torch.save: ("module", class, source file, source text)
                names = names.arg[1]
            module, function = (try_decode_and_strip(part) for part in names)
        value = {
            'module_call': module_call,
            'module': module,
            'function': function,
            'arg': arg,
            'state': None,
            'entries': {},
        }
        return cls.derive(op, value)  # type: ignore[return-value]


    @property
    def module_call(self) -> Any:
        return self._value['module_call']


    @property
    def module(self) -> str:
        return self._value['module']


    @property
    def function(self) -> str:
        return self._value['function']


    @property
    def arg(self) -> Any:
        return self._value['arg']


    @property
    def state(self) -> Any:
        return self._value['state']


    @state.setter
    def state(self, value: Any) -> None:
        self._value['state'] = value


    @property
    def entries(self) -> Dict[Any, Any]:
        """The items set on this object by ``SETITEM``/``SETITEMS``."""
        return self._value['entries']


    @property
    def appended(self) -> list:
        """The items added by ``APPEND``/``APPENDS``/``ADDITEMS``."""
        return self._value.get('items', [])


    def extend(self, items: Any) -> None:
        self._value.setdefault('items', []).extend(items)


    def append(self, item: Any) -> None:
        self.extend([item])


    # ----- mapping protocol over entries (compatible with the old dict subclasses) -----
    def __getitem__(self, key: Any) -> Any:
        return self.entries[key]


    def __setitem__(self, key: Any, value: Any) -> None:
        self.entries[key] = value


    def __contains__(self, key: Any) -> bool:
        return key in self.entries


    def __iter__(self) -> Iterator[Any]:
        return iter(self.entries)


    def __len__(self) -> int:
        return len(self.entries)


    def keys(self) -> Any:
        return self.entries.keys()


    def values(self) -> Any:
        return self.entries.values()


    def items(self) -> Any:
        return self.entries.items()


    def get(self, key: Any, default: Any = None) -> Any:
        return self.entries.get(key, default)


    def __repr__(self) -> str:
        return (
            f"{self._repr_name}(\n"
            f"  mod={self.module},\n"
            f"  func={self.function},\n"
            f"  arg={short_repr(self.arg)}\n"
            f"  state={short_repr(self.state)}\n"
            ")"
        )


    def pparse_repr(self, depth: int = 0, step: str = "  ") -> str:
        from thirdparty.pparse.steps import drive

        return drive(self._pparse_repr_steps(depth, step))


    def _pparse_repr_steps(self, depth: int, step: str) -> Any:
        from thirdparty.pparse.utils import repr_steps

        spacer = depth * step
        res = [
            f"{self.module}.{self.function}(\n",
        ]
        res.append(f"{spacer}{step}*(  # ARG\n")
        res.append(f"{spacer}{step}{step}")
        res.append((yield repr_steps(self.arg, depth + 2, step)))
        res.append(f"{spacer}{step})  # End of ARG\n")
        res.append(f"\n{spacer}{step}# STATE\n")
        res.append(f"{spacer}{step}")
        res.append((yield repr_steps(self.state, depth + 1, step)))
        res.append(f"\n{spacer}{step}# ITEMS\n")
        res.append(f"{spacer}{step}")
        res.append((yield repr_steps(dict(self.entries), depth + 1, step)))
        res.append(f"{spacer})")
        return "".join(res)


class ReduceNode(CallNode):
    """A ``REDUCE`` call: ``module.function(*arg)``."""

    _repr_name = "REDUCE_CALL"


    def _dump_steps(self, depth: int = 0, step: int = 2, dumper: Optional[PickleDumper] = None) -> Any:
        return (dumper or PickleDumper())._dump_reducecall_wrapper(obj=self, depth=depth, step=step)


class NewNode(CallNode):
    """A ``NEWOBJ`` call: ``cls.__new__(cls, *arg)``."""

    _repr_name = "NEW_CALL"


    def _dump_steps(self, depth: int = 0, step: int = 2, dumper: Optional[PickleDumper] = None) -> Any:
        return (dumper or PickleDumper())._dump_newcall_wrapper(obj=self, depth=depth, step=step)


class JoblibArrayNode(PickleNode):
    """A numpy array joblib wrote inline after its ``NumpyArrayWrapper`` (TASK-101).

    The node's reader covers the array bytes (raw data, or the nested pickle of an object
    array); they are not read while parsing. ``_value`` holds ``wrapper`` (the wrapper call
    node), ``dtype``, ``type`` (registry name or None), ``byteorder``, ``itemsize``, ``shape``,
    ``order``, ``elem_count``, ``nbytes``, ``offset``, ``alignment``, ``pad`` (region dict or
    None), ``hasobject``, ``object_data`` (the nested pickle's result for object arrays) and a
    few wrapper fields (``subclass``, ``allow_mmap``, ``structured``, ``has_alignment_field``).
    """


    @classmethod
    def create(cls, ctx: pparse.NodeContext, offset: int, length: int, value: Dict[str, Any]) -> JoblibArrayNode:
        cursor = ctx.reader().cursor()
        cursor.seek(offset)
        return cls.synthetic(cursor, value, length)  # type: ignore[return-value]


    def data(self, limit: Optional[int] = None) -> bytes:
        """Read the array bytes (at most ``limit``) on demand."""
        n = self.length() if limit is None else min(limit, self.length())
        return bytes(self._reader.dup().peek(n)) if n else b""


    def __repr__(self) -> str:
        v = self._value
        return f"JOBLIB_ARRAY(dtype={v.get('dtype')}, shape={v.get('shape')}, order={v.get('order')}, nbytes={v.get('nbytes')})"


class PickleDumper(Dumper):


    def __init__(self, dumpers: Optional[list[Any]] = None, cb: Any = _print_cb, dst: Any = None) -> None:
        import numbers
        from thirdparty.pparse.lib import Node
        from collections.abc import Iterable

        self.dumpers = dumpers
        if self.dumpers is None:
            self.dumpers = [
                [NewNode, self._dump_newcall_wrapper],
                [ReduceNode, self._dump_reducecall_wrapper],
                [PersistentNode, self._dump_persidcall_wrapper],
                [Node, self._dump_node_wrapper],
                [dict, self._dump_dict_wrapper],
                [bytes, self._dump_bytes_wrapper],
                [str, self._dump_str_wrapper],
                [int, self._dump_misc_wrapper],
                [float, self._dump_misc_wrapper],
                [numbers.Number, self._dump_misc_wrapper],
                [bool, self._dump_misc_wrapper],
                [type(None), self._dump_misc_wrapper],
                [io.BytesIO, self._dump_bytesio_wrapper],
                [Iterable, self._dump_iter_wrapper],
            ]
        super().__init__(dumpers=self.dumpers, cb=cb, dst=dst)
        self._printed: set[int] = set()  # ids of the call nodes printed so far (the tree keeps them alive)


    def _dump_call(self, tag: str, obj: CallNode, depth: int, step: int, empty_dict_closed: bool) -> Any:
        """Steps (a generator, see ``Dumper``) that print a call node.

        An object used in several places is printed in full once and named after that: objects that share
        each other would otherwise be printed once per path to them, which can be more text than fits on a disk.
        """
        spacer = self._spacer(depth)
        attrs = ' '.join(
            [
                f'mod="{obj.module}"',
                f'func="{obj.function}"',
            ]
        )
        if id(obj) in self._printed:
            self.cb(self.dst, f'{spacer}<{tag} {attrs} printed_above="y" />')
            return
        self._printed.add(id(obj))
        self.cb(self.dst, f'{spacer}<{tag} {attrs}>')

        if obj.arg is None or len(obj.arg) == 0:
            self.cb(self.dst, f'{self._spacer(depth + step)}<args is_empty="y" />')
        else:
            self.cb(self.dst, f'{self._spacer(depth + step)}<args count="{len(obj.arg)}">')
            yield self._dump_list(obj.arg, depth + (step * 2))
            self.cb(self.dst, f'{self._spacer(depth + step)}</args>')

        if obj.state is None:
            self.cb(self.dst, f'{self._spacer(depth + step)}<state is_empty="y" />')
        elif not isinstance(obj.state, dict):  # __getstate__ may return anything, e.g. a tuple
            self.cb(self.dst, f'{self._spacer(depth + step)}<state>')
            steps = self._dispatch("entry", obj.state, '', depth=depth + (step * 2), step=step)
            if steps is not None:
                yield steps
            self.cb(self.dst, f'{self._spacer(depth + step)}</state>')
        else:
            self.cb(self.dst, f'{self._spacer(depth + step)}<state key_count="{len(obj.state)}">')
            yield self._dump_dict(obj.state, depth + (step * 2))
            self.cb(self.dst, f'{self._spacer(depth + step)}</state>')

        if len(obj) == 0:
            # Note: Historical output differs between NewCall and ReduceCall here.
            close = ' /' if empty_dict_closed else ''
            self.cb(self.dst, f'{self._spacer(depth + step)}<dict is_empty="y"{close}>')
        else:
            self.cb(self.dst, f'{self._spacer(depth + step)}<dict key_count="{len(obj)}">')
            yield self._dump_dict(dict(obj.entries), depth + (step * 2))
            self.cb(self.dst, f'{self._spacer(depth + step)}</dict>')

        self.cb(self.dst, f'{spacer}</{tag}>')


    def _dump_newcall_wrapper(
        self, elem_name: str = "NewCall", obj: Any = None, attrs: str = '', depth: int = 0, step: int = 2
    ) -> Any:
        return self._dump_call("NewCall", obj, depth, step, empty_dict_closed=False)


    def _dump_reducecall_wrapper(
        self, elem_name: str = "ReduceCall", obj: Any = None, attrs: str = '', depth: int = 0, step: int = 2
    ) -> Any:
        return self._dump_call("ReduceCall", obj, depth, step, empty_dict_closed=True)


    def _dump_persidcall_wrapper(
        self, elem_name: str = "PersistentCall", obj: Any = None, attrs: str = '', depth: int = 0, step: int = 2
    ) -> Any:
        spacer = self._spacer(depth)
        attrs = ' '.join(
            [
                f'id="{obj.id}"',
            ]
        )
        self.cb(self.dst, f'{spacer}<PersistentCall {attrs}>')

        self.cb(self.dst, f'{self._spacer(depth + step)}<args>')
        # self.cb(self.dst, f'{self._spacer(depth + step)}{obj.arg}')
        yield self._dump_list(obj.arg, depth + (step * 2))
        self.cb(self.dst, f'{self._spacer(depth + step)}</args>')

        self.cb(self.dst, f'{spacer}</PersistentCall>')
