from __future__ import annotations

import io
import sys
import json
from typing import Any, Generator, Optional

from thirdparty.pparse.utils import ListType

'''
  The Dumper needs to be made more consistent with how it manages sampling truncation. At the
  moment, iterables can be annotated to be output as JSON. This is different than nodes that 
  are parsed as bytes where the data is only printed as a sample.

  Ideally we'd have a common CLI interface to represent what we want dumped.

  TODO: --dump-max-depth
  --print - A dump to STDOUT
  TODO: --dump-file - A dump to PATH
  TODO: --dump-max-array - A value of len() to use to determine when to snip arrays.
  TODO: --dump-max-string - A value of len() to use to determine when to snip arrays.
  TODO: --dump-json - Use a JSON dumper (lossy)

  Note: The above (except for --print) is prefixed with --dump to remain independent of the parsing
        arguments which may also include RecursionControl settings (--max-depth).
'''


# Default for ``Dumper(indent_max=...)``: the indentation stops growing at this column.
DUMP_INDENT_MAX = @@DUMP_INDENT_MAX@@

# What a dump method that walks nested data returns: a generator run by ``_drive``.
Steps = Generator[Any, Any, Any]

_UNSET: Any = object()


def _drive(steps: Steps) -> Any:
    """Run a generator that yields its sub-steps (generators of the same kind).

    Values are nested as deeply as the parsed data, so the dump methods do not
    call each other: a method yields the generator of the step it needs and this
    loop runs it. The pending steps live in a list, so nesting depth adds no
    Python call depth. An exception raised by a step is thrown into the step
    that yielded it.
    """
    stack = [steps]
    value: Any = None
    error: Optional[BaseException] = None
    while stack:
        top = stack[-1]
        try:
            if error is not None:
                raised, error = error, None
                step = top.throw(raised)
            else:
                step = top.send(value)
        except StopIteration as stop:
            stack.pop()
            value = stop.value
            continue
        except BaseException as e:
            stack.pop()
            if not stack:
                raise
            error = e
            continue
        stack.append(step)
        value = None
    return value


def _own_dump(obj: Any) -> bool:
    """Whether ``obj``'s class overrides ``dump`` below the class that gives it ``_dump_steps``."""
    for cls in type(obj).__mro__:
        if "_dump_steps" in cls.__dict__:
            return False
        if "dump" in cls.__dict__:
            return True
    return True


def _print_cb(dst: Any = None, value: str = '') -> None:
    try:
        print(value, file=sys.stdout if dst is None else dst)
    except BrokenPipeError:
        # Thrown when truncating output (e.g. head).
        return


class Dumper:
    """Prints a value tree as indented, XML-like text.

    ``dump()`` is the public call. A method that prints nested values is a
    generator (see ``_drive``): it yields the steps for each nested value
    instead of calling them. ``_dispatch`` returns those steps, or ``None``
    when the value has been printed.

    Args:
        indent_max: Widest indentation in columns. Lines nested deeper stay at
            that column, so the output grows with the number of lines and not
            with the square of the nesting depth. ``None``: no limit. ``0``: no
            indentation. Default: ``Dumper.default_indent_max``, which starts as
            ``DUMP_INDENT_MAX`` and is what nested nodes' own dumpers use.
    """

    MAX_DEPTH: int = 9223372036854775807
    _default: Optional[Dumper] = None
    default_indent_max: Optional[int] = DUMP_INDENT_MAX


    @classmethod
    def default(cls) -> Dumper:
        if cls._default is None:
            cls._default = cls()
        return cls._default


    def __init__(
        self,
        dumpers: Optional[list[Any]] = None,
        cb: Any = _print_cb,
        dst: Any = None,
        max_array: int = MAX_DEPTH,
        max_depth: int = MAX_DEPTH,
        indent_max: Any = _UNSET,
    ) -> None:
        import numbers
        from thirdparty.pparse.lib import Node
        from collections.abc import Iterable

        self.max_array: int = max_array
        if self.max_array < 4:
            # Less than 4 over complicates the snip output.
            self.max_array = 4

        self.max_depth: int = max_depth
        if indent_max is not _UNSET and indent_max is not None:
            if isinstance(indent_max, bool) or not isinstance(indent_max, int) or indent_max < 0:
                raise ValueError("indent_max must be None, 0 or a positive integer")
        self._indent_max: Any = indent_max

        self.dumpers: list[Any] = dumpers
        if self.dumpers is None:
            self.dumpers = [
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

        self.cb = cb
        # None means "sys.stdout at write time" (see _print_cb), so a replaced or
        # redirected stdout is honoured even by the cached Dumper.default().
        self.dst = dst


    @property
    def indent_max(self) -> Optional[int]:
        """Widest indentation in columns (``None``: no limit, ``0``: none)."""
        return type(self).default_indent_max if self._indent_max is _UNSET else self._indent_max


    def _spacer(self, depth: int) -> str:
        """The indentation of a line at ``depth`` columns, limited by ``indent_max``."""
        limit = self.indent_max
        return " " * (depth if limit is None or depth < limit else limit)


    def _dump_node_wrapper(
        self, elem_name: str = "entry", obj: Any = None, attrs: str = '', depth: int = 0, step: int = 2
    ) -> Steps:
        if depth > self.max_depth:
            return

        spacer = self._spacer(depth)
        self.cb(self.dst, f'{spacer}<{elem_name} value_is="Node" {attrs}>')
        # The nested node prints through its own default dumper (as before).
        if _own_dump(obj):
            obj.dump(depth + step)  # a plain dump() override: called, so not safe for deep nesting
        else:
            steps = obj._dump_steps(depth + step)
            if steps is not None:
                yield steps
        closing_attrs = ''
        if attrs and len(attrs) > 0:
            closing_attrs = f'<!-- tag_attrs: {attrs} -->'
        self.cb(self.dst, f'{spacer}</{elem_name}>{closing_attrs}')


    def _dump_dict_wrapper(
        self, elem_name: str = "entry", obj: Any = None, attrs: str = '', depth: int = 0, step: int = 2
    ) -> Optional[Steps]:
        if depth > self.max_depth:
            return None

        if len(obj.keys()) == 0:
            spacer = self._spacer(depth)
            self.cb(self.dst, f'{spacer}<{elem_name} value_is="dict" {attrs} empty="y"></{elem_name}>')
            return None
        return self._dump_dict_steps(elem_name, obj, attrs, depth, step)


    def _dump_dict_steps(self, elem_name: str, obj: Any, attrs: str, depth: int, step: int) -> Steps:
        spacer = self._spacer(depth)
        self.cb(self.dst, f'{spacer}<{elem_name} value_is="dict" {attrs}>')
        yield self._dump_dict(obj, depth + step)
        closing_attrs = ''
        if attrs and len(attrs) > 0:
            closing_attrs = f'<!-- tag_attrs: {attrs} -->'
        self.cb(self.dst, f'{spacer}</{elem_name}>{closing_attrs}')


    def _dump_bytes_wrapper(
        self, elem_name: str = "entry", obj: Any = None, attrs: str = '', depth: int = 0, step: int = 2
    ) -> None:
        if depth > self.max_depth:
            return

        spacer = self._spacer(depth)
        if len(obj) == 0:
            self.cb(self.dst, f'{spacer}<{elem_name} value_is="bytes" {attrs} empty="y"></{elem_name}>')
        else:
            self.cb(self.dst, f'{spacer}<{elem_name} value_is="bytes" {attrs} length="{len(obj)}">')
            self._dump_bytes(obj, depth + step)
            closing_attrs = ''
            if attrs and len(attrs) > 0:
                closing_attrs = f'<!-- tag_attrs: {attrs} -->'
            self.cb(self.dst, f'{spacer}</{elem_name}>{closing_attrs}')


    def _dump_str_wrapper(
        self, elem_name: str = "entry", obj: Any = None, attrs: str = '', depth: int = 0, step: int = 2
    ) -> None:
        if depth > self.max_depth:
            return

        spacer = self._spacer(depth)
        if len(obj) == 0:
            self.cb(self.dst, f'{spacer}<{elem_name} value_is="str" {attrs} empty="y"></{elem_name}>')
        else:
            self.cb(self.dst, f'{spacer}<{elem_name} value_is="str" {attrs} length="{len(obj)}">')
            self._dump_str(obj, depth + step)
            closing_attrs = ''
            if attrs and len(attrs) > 0:
                closing_attrs = f'<!-- tag_attrs: {attrs} -->'
            self.cb(self.dst, f'{spacer}</{elem_name}>{closing_attrs}')


    def _dump_misc_wrapper(
        self, elem_name: str = "entry", obj: Any = None, attrs: str = '', depth: int = 0, step: int = 2
    ) -> None:
        if depth > self.max_depth:
            return

        spacer = self._spacer(depth)
        self.cb(self.dst, f'{spacer}<{elem_name} value_is="scalar" {attrs}>{obj}</{elem_name}>')


    def _dump_bytesio_wrapper(
        self, elem_name: str = "entry", obj: Any = None, attrs: str = '', depth: int = 0, step: int = 2
    ) -> None:
        if depth > self.max_depth:
            return

        spacer = self._spacer(depth)
        self.cb(self.dst, f'{spacer}<{elem_name} value_is="BytesIO" {attrs}>{obj}</{elem_name}>')


    def _dump_iter_wrapper(
        self, elem_name: str = "entry", obj: Any = None, attrs: str = '', depth: int = 0, step: int = 2
    ) -> Optional[Steps]:
        if depth > self.max_depth:
            return None

        spacer = self._spacer(depth)
        if len(obj) == 0:
            self.cb(self.dst, f'{spacer}<{elem_name} value_is="list" {attrs} empty="y"></{elem_name}>')
            return None

        elif hasattr(obj, "_pparse_type") and obj._pparse_type != ListType.MIXED:
            if obj._pparse_type == ListType.INT:
                attrs = f'{attrs} type="int" count="{len(obj)}"'
                self.cb(self.dst, f'{spacer}<{elem_name} value_is="list" encoding="json" {attrs}>')
                self.cb(self.dst, f'{self._spacer(depth + step)}{json.dumps(obj)}')
                closing_attrs = ''
                if attrs and len(attrs) > 0:
                    closing_attrs = f'<!-- tag_attrs: {attrs} -->'
                self.cb(self.dst, f'{spacer}</{elem_name}>{closing_attrs}')
                return None

            if obj._pparse_type == ListType.FLOAT:
                attrs = f'{attrs} type="float" count="{len(obj)}"'
                self.cb(self.dst, f'{spacer}<{elem_name} value_is="list" encoding="json" {attrs}>')
                ## TODO: I don't like this. I'd rather use hex values, but that isn't JSON compliant. :(
                # for i in range(0, len(obj), 3):
                #    chunk = obj[i:i+3]
                #    # Note: fp64 - 17, fp32 - 9, fp16 - 6
                #    line = ' '.join(f'{n:20.9g}{"," if i + j < len(obj) - 1 else ""}' for j, n in enumerate(chunk))
                #    #line = ''.join(f'{n:3d}, ' for n in obj[i:i+16])
                #    self.cb(self.dst, f'{spacer}{line}')
                self.cb(self.dst, f'{self._spacer(depth + step)}{json.dumps(obj)}')
                closing_attrs = ''
                if attrs and len(attrs) > 0:
                    closing_attrs = f'<!-- tag_attrs: {attrs} -->'
                self.cb(self.dst, f'{spacer}</{elem_name}>{closing_attrs}')
                return None
            if obj._pparse_type == ListType.UBYTE:
                attrs = f'{attrs} type="ubyte" count="{len(obj)}"'
                self.cb(self.dst, f'{spacer}<{elem_name} value_is="list" encoding="json" {attrs}>')
                self.cb(self.dst, f'{self._spacer(depth + step)}{json.dumps(obj)}')
                closing_attrs = ''
                if attrs and len(attrs) > 0:
                    closing_attrs = f'<!-- tag_attrs: {attrs} -->'
                self.cb(self.dst, f'{spacer}</{elem_name}>{closing_attrs}')
                return None

            if obj._pparse_type == ListType.BYTE:
                attrs = f'{attrs} type="byte" count="{len(obj)}"'
                self.cb(self.dst, f'{spacer}<{elem_name} value_is="list" encoding="json" {attrs}>')
                # for i in range(0, len(obj), 16):
                #    chunk = obj[i:i+16]
                #    line = ' '.join(f'{n:3d}{"," if i + j < len(obj) - 1 else ""}' for j, n in enumerate(chunk))
                #    #line = ''.join(f'{n:3d}, ' for n in obj[i:i+16])
                #    self.cb(self.dst, f'{spacer}{line}')
                self.cb(self.dst, f'{self._spacer(depth + step)}{json.dumps(obj)}')
                closing_attrs = ''
                if attrs and len(attrs) > 0:
                    closing_attrs = f'<!-- tag_attrs: {attrs} -->'
                self.cb(self.dst, f'{spacer}</{elem_name}>{closing_attrs}')
                return None

        # Fall through catch all.
        return self._dump_iter_steps(elem_name, obj, attrs, depth, step)


    def _dump_iter_steps(self, elem_name: str, obj: Any, attrs: str, depth: int, step: int) -> Steps:
        spacer = self._spacer(depth)
        self.cb(self.dst, f'{spacer}<{elem_name} value_is="list" {attrs}>')
        yield self._dump_list(obj, depth + step)
        closing_attrs = ''
        if attrs and len(attrs) > 0:
            closing_attrs = f'<!-- tag_attrs: {attrs} -->'
        self.cb(self.dst, f'{spacer}</{elem_name}>{closing_attrs}')


    def _dump_else_wrapper(
        self, elem_name: str = "entry", obj: Any = None, attrs: str = '', depth: int = 0, step: int = 2
    ) -> None:
        if depth > self.max_depth:
            return

        spacer = self._spacer(depth)
        self.cb(self.dst, f'{spacer}<{elem_name} value_is="unknown" {attrs}>')
        self.cb(self.dst, f'{spacer}{obj}')
        closing_attrs = ''
        if attrs and len(attrs) > 0:
            closing_attrs = f'<!-- tag_attrs: {attrs} -->'
        self.cb(self.dst, f'{spacer}</{elem_name}>{closing_attrs}')


    def _dump_str(self, obj: Any, depth: int = 0, step: int = 2) -> None:
        if depth > self.max_depth:
            return

        spacer = self._spacer(depth)
        self.cb(self.dst, f'{spacer}<string>{obj}</string>')


    def _dump_bytes(self, obj: Any, depth: int = 0, step: int = 2) -> None:
        if depth > self.max_depth:
            return

        # Bytes can be expressed in many ways:
        # hex dump, byte string dump, byte hex string dump, snippets.

        # As a default, we'll dump as is for first 16 bytes. If larger than
        # 16 bytes, we'll print the first 16 bytes and last 16 bytes.

        spacer = self._spacer(depth)
        if len(obj) <= 16:
            self.cb(self.dst, f'{spacer}{obj}')
        elif len(obj) > 16:
            self.cb(self.dst, f'{spacer}{obj[:16]}')
            if len(obj) >= 32:
                self.cb(self.dst, f'{spacer}... snip ...')
                self.cb(self.dst, f'{spacer}{obj[-16:]}')
            else:
                self.cb(self.dst, f'{spacer}{obj[16:]}')


    # from thirdparty.pparse.lib import Node
    # print(ppobj.root_node().dump())
    def _dump_list(self, obj: Any, depth: int = 0, step: int = 2) -> Steps:
        if depth > self.max_depth:
            return

        for idx in range(len(obj)):
            entry = obj[idx]
            entry_attrs = [f'idx="{idx}"']
            steps = self._dispatch("entry", entry, ' '.join(entry_attrs), depth=depth, step=step)
            if steps is not None:
                yield steps


    def _dump_dict(self, obj: Any, depth: int = 0, step: int = 2) -> Steps:
        if depth > self.max_depth:
            return

        for key in obj:
            entry = obj[key]
            entry_attrs = [f'key="{key}"']
            steps = self._dispatch("entry", entry, ' '.join(entry_attrs), depth=depth, step=step)
            if steps is not None:
                yield steps


    def _dispatch(
        self, elem_name: str = "entry", obj: Any = None, attrs: str = '', depth: int = 0, step: int = 2
    ) -> Optional[Steps]:
        """Print ``obj`` with the wrapper for its type.

        Returns:
            ``None`` when it has been printed, else the steps that print it: the
            caller must ``yield`` them (or pass them to ``_drive``) before it
            prints anything else. A wrapper that is a plain function (it returns
            ``None``) still works; it is only not safe for deep nesting.
        """
        if depth > self.max_depth:
            return None

        for dumper in self.dumpers:
            if isinstance(obj, dumper[0]):
                return dumper[1](elem_name=elem_name, obj=obj, attrs=attrs, depth=depth, step=step)
        self._dump_else_wrapper(elem_name=elem_name, obj=obj, attrs=attrs, depth=depth, step=step)
        return None


    # ** The only public call. **
    def dump(self, elem_name: str = "entry", obj: Any = None, attrs: str = '', depth: int = 0, step: int = 2) -> None:
        steps = self._dispatch(elem_name, obj, attrs, depth=depth, step=step)
        if steps is not None:
            _drive(steps)
