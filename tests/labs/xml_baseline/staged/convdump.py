s = open('dump.orig.py').read()
def rep(old, new, count=1):
    global s
    assert s.count(old) == count, (s.count(old), old[:70])
    s = s.replace(old, new)

rep('''from typing import Any, Optional
''', '''from typing import Any, Generator, Optional
''')
rep('''def _print_cb(dst: Any = None, value: str = '') -> None:''', '''# Default for ``Dumper(indent_max=...)``: the indentation stops growing at this column.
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


def _print_cb(dst: Any = None, value: str = '') -> None:''')
rep('''class Dumper:
    MAX_DEPTH: int = 9223372036854775807
    _default: Optional[Dumper] = None
''', '''class Dumper:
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
''')
rep('''        max_array: int = MAX_DEPTH,
        max_depth: int = MAX_DEPTH,
    ) -> None:''', '''        max_array: int = MAX_DEPTH,
        max_depth: int = MAX_DEPTH,
        indent_max: Any = _UNSET,
    ) -> None:''')
rep('''        self.max_depth: int = max_depth
''', '''        self.max_depth: int = max_depth
        if indent_max is not _UNSET and indent_max is not None:
            if isinstance(indent_max, bool) or not isinstance(indent_max, int) or indent_max < 0:
                raise ValueError("indent_max must be None, 0 or a positive integer")
        self._indent_max: Any = indent_max
''')
rep('''    def _dump_node_wrapper(
        self, elem_name: str = "entry", obj: Any = None, attrs: str = '', depth: int = 0, step: int = 2
    ) -> None:
        if depth > self.max_depth:
            return

        spacer = " " * depth
        self.cb(self.dst, f'{spacer}<{elem_name} value_is="Node" {attrs}>')
        obj.dump(depth + step)
''', '''    @property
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
''')
rep('''    def _dump_dict_wrapper(
        self, elem_name: str = "entry", obj: Any = None, attrs: str = '', depth: int = 0, step: int = 2
    ) -> None:
        if depth > self.max_depth:
            return

        spacer = " " * depth
        if len(obj.keys()) == 0:
            self.cb(self.dst, f'{spacer}<{elem_name} value_is="dict" {attrs} empty="y"></{elem_name}>')
        else:
            self.cb(self.dst, f'{spacer}<{elem_name} value_is="dict" {attrs}>')
            self._dump_dict(obj, depth + step)
''', '''    def _dump_dict_wrapper(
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
        if True:
            self.cb(self.dst, f'{spacer}<{elem_name} value_is="dict" {attrs}>')
            yield self._dump_dict(obj, depth + step)
''')
# iter wrapper: split into plain front and a generator for the fall-through
rep('''    def _dump_iter_wrapper(
        self, elem_name: str = "entry", obj: Any = None, attrs: str = '', depth: int = 0, step: int = 2
    ) -> None:
        if depth > self.max_depth:
            return

        spacer = " " * depth
        if len(obj) == 0:
            self.cb(self.dst, f'{spacer}<{elem_name} value_is="list" {attrs} empty="y"></{elem_name}>')

        elif''', '''    def _dump_iter_wrapper(
        self, elem_name: str = "entry", obj: Any = None, attrs: str = '', depth: int = 0, step: int = 2
    ) -> Optional[Steps]:
        if depth > self.max_depth:
            return None

        spacer = self._spacer(depth)
        if len(obj) == 0:
            self.cb(self.dst, f'{spacer}<{elem_name} value_is="list" {attrs} empty="y"></{elem_name}>')
            return None

        elif''')
rep('''                self.cb(self.dst, f'{spacer}</{elem_name}>{closing_attrs}')
                return
''', '''                self.cb(self.dst, f'{spacer}</{elem_name}>{closing_attrs}')
                return None
''', 4)
rep('''        # Fall through catch all.
        self.cb(self.dst, f'{spacer}<{elem_name} value_is="list" {attrs}>')
        self._dump_list(obj, depth + step)
''', '''        # Fall through catch all.
        return self._dump_iter_steps(elem_name, obj, attrs, depth, step)


    def _dump_iter_steps(self, elem_name: str, obj: Any, attrs: str, depth: int, step: int) -> Steps:
        spacer = self._spacer(depth)
        self.cb(self.dst, f'{spacer}<{elem_name} value_is="list" {attrs}>')
        yield self._dump_list(obj, depth + step)
''')
rep('''    def _dump_list(self, obj: Any, depth: int = 0, step: int = 2) -> None:
        if depth > self.max_depth:
            return

        for idx in range(len(obj)):
            entry = obj[idx]
            entry_attrs = [f'idx="{idx}"']
            self.dump("entry", entry, ' '.join(entry_attrs), depth=depth, step=step)


    def _dump_dict(self, obj: Any, depth: int = 0, step: int = 2) -> None:
        if depth > self.max_depth:
            return

        for key in obj:
            entry = obj[key]
            entry_attrs = [f'key="{key}"']
            self.dump("entry", entry, ' '.join(entry_attrs), depth=depth, step=step)


    # ** The only public call. **
    def dump(self, elem_name: str = "entry", obj: Any = None, attrs: str = '', depth: int = 0, step: int = 2) -> None:
        if depth > self.max_depth:
            return

        for dumper in self.dumpers:
            if isinstance(obj, dumper[0]):
                dumper[1](elem_name=elem_name, obj=obj, attrs=attrs, depth=depth, step=step)
                return
        self._dump_else_wrapper(elem_name=elem_name, obj=obj, attrs=attrs, depth=depth, step=step)
''', '''    def _dump_list(self, obj: Any, depth: int = 0, step: int = 2) -> Steps:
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
''')
# remaining spacers
n = s.count('''        spacer = " " * depth\n''')
s = s.replace('''        spacer = " " * depth\n''', '''        spacer = self._spacer(depth)\n''')
m = s.count('''{spacer}{" " * step}''')
s = s.replace('''{spacer}{" " * step}''', '''{self._spacer(depth + step)}''')
print('spacers', n, 'inner', m)
s = s.replace('''        spacer = self._spacer(depth)
        if True:
            self.cb(self.dst, f'{spacer}<{elem_name} value_is="dict" {attrs}>')
            yield self._dump_dict(obj, depth + step)
            closing_attrs = ''
            if attrs and len(attrs) > 0:
                closing_attrs = f'<!-- tag_attrs: {attrs} -->'
            self.cb(self.dst, f'{spacer}</{elem_name}>{closing_attrs}')''', '''        spacer = self._spacer(depth)
        self.cb(self.dst, f'{spacer}<{elem_name} value_is="dict" {attrs}>')
        yield self._dump_dict(obj, depth + step)
        closing_attrs = ''
        if attrs and len(attrs) > 0:
            closing_attrs = f'<!-- tag_attrs: {attrs} -->'
        self.cb(self.dst, f'{spacer}</{elem_name}>{closing_attrs}')''')
assert 'if True' not in s
open('dump.new.py','w').write(s)
