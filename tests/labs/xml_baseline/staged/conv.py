import re, sys
s = open('xmlio.orig.py').read()
def rep(old, new, count=1):
    global s
    assert s.count(old) == count, (s.count(old), old[:80])
    s = s.replace(old, new)

# ---------- options ----------
rep('''        checkpoint_inline_max: Budget for encoded checkpoint windows in one document;
            past it, windows are dropped from the largest streams first.
    """
''', '''        checkpoint_inline_max: Budget for encoded checkpoint windows in one document;
            past it, windows are dropped from the largest streams first.
        indent_max: Deepest indentation, in levels of two spaces. Elements nested
            deeper than this stay at that column, so the size of a document grows
            with the number of elements and not with the square of the nesting
            depth. ``None``: no limit (every level is indented). ``0``: no
            indentation (one element per line, at column 0). The setting changes
            white space between elements only; documents load the same.
    """
''')
rep('''    checkpoint_inline_max: int = 64 << 20


@dataclass
class ImportOptions:''', '''    checkpoint_inline_max: int = 64 << 20
    indent_max: Optional[int] = XML_INDENT_MAX


@dataclass
class ImportOptions:''')
rep('''FIDELITIES = ("index", "values", "resume")
''', '''FIDELITIES = ("index", "values", "resume")

# Default for ``ExportOptions.indent_max``: indentation stops growing at this many levels.
XML_INDENT_MAX = @@XML_INDENT_MAX@@

_NESTED: Any = object()  # returned by XmlReader._read_leaf for a value element that has child elements


def _drive(steps: Generator[Any, Any, Any]) -> Any:
    """Run a generator that yields its sub-steps (generators of the same kind) and return its result.

    The writer and the reader walk trees whose depth is chosen by the data, so
    their methods do not call each other: a method yields the generator of the
    step it needs, and this loop runs it and sends its return value back. The
    pending steps live in a list, so nesting depth adds no Python call depth.
    An exception raised by a step is thrown into the step that yielded it, so
    ``try``/``finally`` blocks and error handling work as they do with calls.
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


def _safe_repr(value: Any) -> str:
    """``repr(value)`` for messages; a value nested too deeply for ``repr`` is named by its type."""
    try:
        return repr(value)
    except RecursionError:
        return f"<{type(value).__name__}: too deeply nested to show>"
''')

# ---------- emitter ----------
rep('''    def __init__(self, out: IO[str]) -> None:
        self.out = out
        self.depth = 0
''', '''    def __init__(self, out: IO[str], indent_max: Optional[int] = None) -> None:
        self.out = out
        self.depth = 0
        self.indent_max = indent_max
        # Line starts ("\\n" + indentation) by depth, up to the limit.
        self._pads: List[str] = ["\\n"]


    def _pad(self) -> str:
        depth = self.depth
        if self.indent_max is not None and depth > self.indent_max:
            depth = self.indent_max
        pads = self._pads
        while len(pads) <= depth:
            pads.append(pads[-1] + "  ")
        return pads[depth]
''')
rep('''        self.out.write(f"\\n{'  ' * self.depth}<{tag}{self._attrs(list(attrs))}>")
        self.depth += 1''', '''        self.out.write(f"{self._pad()}<{tag}{self._attrs(list(attrs))}>")
        self.depth += 1''')
rep('''        self.depth -= 1
        self.out.write(f"\\n{'  ' * self.depth}</{tag}>")''', '''        self.depth -= 1
        self.out.write(f"{self._pad()}</{tag}>")''')
rep('''            self.out.write(f"\\n{'  ' * self.depth}<{tag}{a}/>")
        else:
            self.out.write(f"\\n{'  ' * self.depth}<{tag}{a}>{_esc_text(text)}</{tag}>")''', '''            self.out.write(f"{self._pad()}<{tag}{a}/>")
        else:
            self.out.write(f"{self._pad()}<{tag}{a}>{_esc_text(text)}</{tag}>")''')

# ---------- writer ----------
rep('''        self.registry = registry or default_registry()
        self.base_dir = self.options.relative_to or base_dir
        self.em = _Emitter(out)
''', '''        indent_max = self.options.indent_max
        if indent_max is not None and (isinstance(indent_max, bool) or not isinstance(indent_max, int) or indent_max < 0):
            raise ValueError("indent_max must be None, 0 or a positive integer")
        self.registry = registry or default_registry()
        self.base_dir = self.options.relative_to or base_dir
        self.em = _Emitter(out, indent_max)
''')
rep('''        self._write_extraction(root)

        self.em.start("results")''', '''        _drive(self._write_extraction(root))

        self.em.start("results")''')
rep('''                self._write_node(node, enclosing=None, parser=parser, extraction=extraction)
                self.em.end("result")''', '''                _drive(self._write_node(node, enclosing=None, parser=parser, extraction=extraction))
                self.em.end("result")''')
rep('''                self._write_node(node, enclosing=None, parser=None, extraction=None)
                pending.extend''', '''                _drive(self._write_node(node, enclosing=None, parser=None, extraction=None))
                pending.extend''')
rep('''    def _write_extraction(self, extraction: Extraction) -> None:
''', '''    def _write_extraction(self, extraction: Extraction) -> Steps:
''')
rep('''            for child in children:
                self._write_extraction(child)
            self.em.end("children")''', '''            for child in children:
                yield self._write_extraction(child)
            self.em.end("children")''')
rep('''        self._write_value("options", options, track=False)
        self.em.end("parser")''', '''        step = self._write_value("options", options, track=False)
        if step is not None:
            _drive(step)
        self.em.end("parser")''')
rep('''    def _write_node(self, node: Node, enclosing: Optional[Node], parser: Any, extraction: Optional[Extraction]) -> None:
''', '''    def _write_node(self, node: Node, enclosing: Optional[Node], parser: Any, extraction: Optional[Extraction]) -> Steps:
''')
rep('''            if not unload:
                self._write_value("value", value)
            if snapshot is not None:
                self._write_snapshot(ctx, snapshot)
            if write_context:
                self._write_context(node)
            self.em.end("node")''', '''            if not unload:
                step = self._write_value("value", value)
                if step is not None:
                    yield step
            if snapshot is not None:
                yield self._write_snapshot(ctx, snapshot)
            if write_context:
                yield self._write_context(node)
            self.em.end("node")''')
rep('''    def _write_states(self, states: List[Tuple[str, Dict[str, Any]]]) -> None:
        self.em.start("states")
        for name, fields in states:
            if fields:
                self.em.start("state", [("name", name)])
                self._write_value("fields", fields, track=False)
                self.em.end("state")''', '''    def _write_states(self, states: List[Tuple[str, Dict[str, Any]]]) -> Steps:
        self.em.start("states")
        for name, fields in states:
            if fields:
                self.em.start("state", [("name", name)])
                step = self._write_value("fields", fields, track=False)
                if step is not None:
                    yield step
                self.em.end("state")''')
rep('''    def _write_snapshot(self, ctx: NodeContext, snap: InitSnapshot) -> None:
''', '''    def _write_snapshot(self, ctx: NodeContext, snap: InitSnapshot) -> Steps:
''')
rep('''        self._write_states([(cls.__name__, fields) for cls, fields in snap.states])
        self._write_value("fields", self._encode_fields(ctx, snap.fields), track=False)
        if snap.value is not UNLOADED_VALUE:
            self._write_value("value", snap.value)
        self.em.end("init")''', '''        yield self._write_states([(cls.__name__, fields) for cls, fields in snap.states])
        step = self._write_value("fields", self._encode_fields(ctx, snap.fields), track=False)
        if step is not None:
            yield step
        if snap.value is not UNLOADED_VALUE:
            step = self._write_value("value", snap.value)
            if step is not None:
                yield step
        self.em.end("init")''')
rep('''    def _write_context(self, node: Node) -> None:
''', '''    def _write_context(self, node: Node) -> Steps:
''')
rep('''        self._write_states([(type(s).__name__, state_xml_fields(s)) for s in ctx._state_stack])
        try:
            fields = ctx._xml_fields()  # already ref-encoded
        except (TypeError, KeyError) as e:
            raise self._fail(f"cannot encode context field: {e}") from None
        self._write_value("fields", fields, track=False)
        self._write_value("descendants", list(ctx._descendants), track=False)
        self.em.end("context")''', '''        yield self._write_states([(type(s).__name__, state_xml_fields(s)) for s in ctx._state_stack])
        try:
            fields = ctx._xml_fields()  # already ref-encoded
        except (TypeError, KeyError) as e:
            raise self._fail(f"cannot encode context field: {e}") from None
        step = self._write_value("fields", fields, track=False)
        if step is not None:
            yield step
        step = self._write_value("descendants", list(ctx._descendants), track=False)
        if step is not None:
            yield step
        self.em.end("context")''')
rep('''    def _write_value(self, tag: str, value: Any, attrs: Optional[Attrs] = None, track: bool = True) -> None:
        """Write ``value`` as element ``tag`` (``<value>``, ``<entry>``, ``<options>``, ...).

        ``track=False`` writes a top-level wrapper container (options, field maps)
        by value, without an id; containers nested inside it are still tracked.
        """''', '''    def _write_value(self, tag: str, value: Any, attrs: Optional[Attrs] = None, track: bool = True) -> Optional[Steps]:
        """Write ``value`` as element ``tag`` (``<value>``, ``<entry>``, ``<options>``, ...).

        ``track=False`` writes a top-level wrapper container (options, field maps)
        by value, without an id; containers nested inside it are still tracked.

        Returns:
            ``None`` when the element has been written (scalars, bytes, references,
            empty containers). Otherwise the steps that write it, started but not
            run: the caller must ``yield`` them (or pass them to ``_drive``)
            before it writes anything else.
        """''')
rep('''            else:
                self._write_node_entry(tag, attrs, value)
        elif t in annotated_types():
            self._write_annotated(tag, attrs, value)
        elif t is io.BytesIO:
            done = self._ids.get(id(value))
            if done is not None:
                self.em.leaf(tag, attrs + [("type", "ref"), ("ref", done)])
                return
''', '''            else:
                return self._write_node_entry(tag, attrs, value)
        elif t in annotated_types():
            return self._write_annotated(tag, attrs, value)
        elif t is io.BytesIO:
            done = self._ids.get(id(value))
            if done is not None:
                self.em.leaf(tag, attrs + [("type", "ref"), ("ref", done)])
                return None
''')
rep('''            kind = {list: "list", dict: "map", set: "set", OrderedDict: "odict"}[t]
            self._write_container(tag, attrs + [("type", kind)], value)
        elif t in (list, dict, set, OrderedDict):
            done = self._ids.get(id(value))
            if done is not None:
                self.em.leaf(tag, attrs + [("type", "ref"), ("ref", done)])
                return
            cid = self.id_for(value, "c")
            kind = {list: "list", dict: "map", set: "set", OrderedDict: "odict"}[t]
            self._write_container(tag, attrs + [("type", kind), ("id", cid)], value)
        elif t in (tuple, frozenset):
            self._write_container(tag, attrs + [("type", t.__name__)], value)
        else:
            raise self._fail(f"{t.__module__}.{t.__qualname__} is not a plain value (rule R1)")
''', '''            kind = {list: "list", dict: "map", set: "set", OrderedDict: "odict"}[t]
            return self._write_container(tag, attrs + [("type", kind)], value)
        elif t in (list, dict, set, OrderedDict):
            done = self._ids.get(id(value))
            if done is not None:
                self.em.leaf(tag, attrs + [("type", "ref"), ("ref", done)])
                return None
            cid = self.id_for(value, "c")
            kind = {list: "list", dict: "map", set: "set", OrderedDict: "odict"}[t]
            return self._write_container(tag, attrs + [("type", kind), ("id", cid)], value)
        elif t in (tuple, frozenset):
            return self._write_container(tag, attrs + [("type", t.__name__)], value)
        else:
            raise self._fail(f"{t.__module__}.{t.__qualname__} is not a plain value (rule R1)")
        return None
''')
rep('''    def _write_node_entry(self, tag: str, attrs: Attrs, node: Node) -> None:
        self.em.start(tag, attrs + [("type", "node")])
        enclosing, parser, extraction = self._node_stack[-1] if self._node_stack else (None, None, None)
        self._write_node(node, enclosing=enclosing, parser=parser, extraction=extraction)
        self.em.end(tag)


    def _write_container(self, tag: str, attrs: Attrs, value: Any) -> None:
        if len(value) == 0:
            self.em.leaf(tag, attrs)
            return
        self.em.start(tag, attrs)
        if isinstance(value, dict):
            for k, v in value.items():
                self._path.append(f"[{k!r}]")
                if type(k) is str and _xml_legal(k):
                    self._write_value("entry", v, [("name", k)])
                else:
                    self.em.start("item")
                    self._write_value("entry", k)
                    self._write_value("entry", v)
                    self.em.end("item")
                self._path.pop()
        else:
            items = sorted(value, key=_set_key) if isinstance(value, (set, frozenset)) else value
            for i, v in enumerate(items):
                self._path.append(f"[{i}]")
                self._write_value("entry", v)
                self._path.pop()
        self.em.end(tag)


    def _write_annotated(self, tag: str, attrs: Attrs, value: Any) -> None:
        cls = type(value)
        attrs = attrs + [
            ("class", f"{cls.__module__}.{cls.__qualname__}"),
            ("hint", getattr(value, "_pparse_type", None)),
        ]
        if isinstance(value, bytes):
            self._write_bytes(tag, attrs, bytes(value))
        else:
            base = tuple if isinstance(value, tuple) else list
            self._write_container(tag, attrs + [("type", base.__name__)], base(value))
''', '''    def _write_node_entry(self, tag: str, attrs: Attrs, node: Node) -> Steps:
        self.em.start(tag, attrs + [("type", "node")])
        enclosing, parser, extraction = self._node_stack[-1] if self._node_stack else (None, None, None)
        yield self._write_node(node, enclosing=enclosing, parser=parser, extraction=extraction)
        self.em.end(tag)


    def _write_container(self, tag: str, attrs: Attrs, value: Any) -> Optional[Steps]:
        """Write a container; an empty one at once, otherwise as steps (see ``_write_value``)."""
        if len(value) == 0:
            self.em.leaf(tag, attrs)
            return None
        return self._write_items(tag, attrs, value)


    def _write_items(self, tag: str, attrs: Attrs, value: Any) -> Steps:
        self.em.start(tag, attrs)
        if isinstance(value, dict):
            for k, v in value.items():
                self._path.append(f"[{_safe_repr(k)}]")
                if type(k) is str and _xml_legal(k):
                    step = self._write_value("entry", v, [("name", k)])
                    if step is not None:
                        yield step
                else:
                    self.em.start("item")
                    step = self._write_value("entry", k)
                    if step is not None:
                        yield step
                    step = self._write_value("entry", v)
                    if step is not None:
                        yield step
                    self.em.end("item")
                self._path.pop()
        else:
            items = sorted(value, key=_set_key) if isinstance(value, (set, frozenset)) else value
            for i, v in enumerate(items):
                self._path.append(f"[{i}]")
                step = self._write_value("entry", v)
                if step is not None:
                    yield step
                self._path.pop()
        self.em.end(tag)


    def _write_annotated(self, tag: str, attrs: Attrs, value: Any) -> Optional[Steps]:
        cls = type(value)
        attrs = attrs + [
            ("class", f"{cls.__module__}.{cls.__qualname__}"),
            ("hint", getattr(value, "_pparse_type", None)),
        ]
        if isinstance(value, bytes):
            self._write_bytes(tag, attrs, bytes(value))
            return None
        base = tuple if isinstance(value, tuple) else list
        return self._write_container(tag, attrs + [("type", base.__name__)], base(value))
''')

# ---------- reader ----------
rep('''        self.pending: List[Tuple[str, ET.Element]] = []
        self.stack: List[ET.Element] = []''', '''        self.pending: Deque[Tuple[str, ET.Element]] = deque()
        self.stack: List[ET.Element] = []''')
rep('''        event, elem = self.pending.pop(0)''', '''        event, elem = self.pending.popleft()''')
rep('''                self.root = self._read_extraction(child, parent=None)
            elif child.tag == "results":
                self._read_results(child)''', '''                self.root = _drive(self._read_extraction(child, parent=None))
            elif child.tag == "results":
                _drive(self._read_results(child))''')
rep('''                    self._read_node(node_el, enclosing=None, parser=None, extraction=None)
            else:
                raise XmlImportError(f"unexpected <{child.tag}> in <pparse>")''', '''                    _drive(self._read_node(node_el, enclosing=None, parser=None, extraction=None))
            else:
                raise XmlImportError(f"unexpected <{child.tag}> in <pparse>")''')
rep('''    def _read_extraction(self, elem: ET.Element, parent: Optional[Extraction]) -> Extraction:
''', '''    def _read_extraction(self, elem: ET.Element, parent: Optional[Extraction]) -> Steps:
''')
rep('''                    self._read_extraction(sub, extraction)''', '''                    yield self._read_extraction(sub, extraction)''')
rep('''            options = self._read_value(child)
            if self.ev.child_or_end(elem) is not None:
                raise XmlImportError("unexpected element after <options>")''', '''            options = self._read_value(child)
            if self.ev.child_or_end(elem) is not None:
                raise XmlImportError("unexpected element after <options>")''')
rep('''    def _read_results(self, elem: ET.Element) -> None:
''', '''    def _read_results(self, elem: ET.Element) -> Steps:
''')
rep('''            node = self._read_node(node_el, enclosing=None, parser=parser, extraction=extraction)
            if self.ev.child_or_end(res) is not None:''', '''            node = yield self._read_node(node_el, enclosing=None, parser=parser, extraction=extraction)
            if self.ev.child_or_end(res) is not None:''')
rep('''        self, elem: ET.Element, enclosing: Optional[Node], parser: Any, extraction: Optional[Extraction]
    ) -> Node:
''', '''        self, elem: ET.Element, enclosing: Optional[Node], parser: Any, extraction: Optional[Extraction]
    ) -> Steps:
''')
rep('''                if child.tag == "value":
                    node._value = self._read_value(child)
                elif child.tag == "init":
                    self._read_snapshot(child, node, parser)
                elif child.tag == "context":
                    self._read_context(child, node, parser, data)
                    has_context = True''', '''                if child.tag == "value":
                    value = self._read_leaf(child)
                    if value is _NESTED:
                        value = yield self._read_nested(child)
                    node._value = value
                elif child.tag == "init":
                    yield self._read_snapshot(child, node, parser)
                elif child.tag == "context":
                    yield self._read_context(child, node, parser, data)
                    has_context = True''')
rep('''    def _read_states(self, elem: ET.Element, parser: Any) -> List[Tuple[type, Dict[str, Any]]]:
''', '''    def _read_states(self, elem: ET.Element, parser: Any) -> Steps:
''')
rep('''            if f_el is not None:
                fields = self._read_value(f_el)
                if self.ev.child_or_end(st) is not None:''', '''            if f_el is not None:
                fields = self._read_leaf(f_el)
                if fields is _NESTED:
                    fields = yield self._read_nested(f_el)
                if self.ev.child_or_end(st) is not None:''')
rep('''                raise XmlImportError(f"{type(ctx).__name__}.{name}: cannot resolve {value!r}: {e}") from None''',
    '''                raise XmlImportError(f"{type(ctx).__name__}.{name}: cannot resolve {_safe_repr(value)}: {e}") from None''')
rep('''    def _read_snapshot(self, elem: ET.Element, node: Node, parser: Any) -> None:
''', '''    def _read_snapshot(self, elem: ET.Element, node: Node, parser: Any) -> Steps:
''')
rep('''            if child.tag == "states":
                states = self._read_states(child, parser)
            elif child.tag == "fields":
                fields = self._decode_fields(ctx, self._read_value(child))
            elif child.tag == "value":
                value = self._read_value(child)
            else:''', '''            if child.tag == "states":
                states = yield self._read_states(child, parser)
            elif child.tag == "fields":
                raw = self._read_leaf(child)
                if raw is _NESTED:
                    raw = yield self._read_nested(child)
                fields = self._decode_fields(ctx, raw)
            elif child.tag == "value":
                value = self._read_leaf(child)
                if value is _NESTED:
                    value = yield self._read_nested(child)
            else:''')
rep('''    def _read_context(self, elem: ET.Element, node: Node, parser: Any, data: Data) -> None:
''', '''    def _read_context(self, elem: ET.Element, node: Node, parser: Any, data: Data) -> Steps:
''')
rep('''                stack = []
                for cls, fields in self._read_states(child, parser):
                    state = cls()''', '''                stack = []
                for cls, fields in (yield self._read_states(child, parser)):
                    state = cls()''')
rep('''            elif child.tag == "fields":
                ctx._xml_restore(self._read_value(child))
            elif child.tag == "descendants":
                ctx._descendants = list(self._read_value(child))''', '''            elif child.tag == "fields":
                raw = self._read_leaf(child)
                if raw is _NESTED:
                    raw = yield self._read_nested(child)
                ctx._xml_restore(raw)
            elif child.tag == "descendants":
                raw = self._read_leaf(child)
                if raw is _NESTED:
                    raw = yield self._read_nested(child)
                ctx._descendants = list(raw)''')
rep('''    def _read_value(self, elem: ET.Element) -> Any:
        """Read a value element (``<value>``, ``<entry>``, ``<options>``, ...)."""
        t = elem.get("type", "map")
        enc = elem.get("encoding")
''', '''    def _read_value(self, elem: ET.Element) -> Any:
        """Read a value element (``<value>``, ``<entry>``, ``<options>``, ...). Not for use inside a step."""
        value = self._read_leaf(elem)
        return _drive(self._read_nested(elem)) if value is _NESTED else value


    def _read_leaf(self, elem: ET.Element) -> Any:
        """Read a value element that has no child elements.

        Returns:
            The value, or ``_NESTED`` (nothing consumed) when the element holds a
            node or a container: the caller then yields ``_read_nested(elem)``.
        """
        t = elem.get("type", "map")
        enc = elem.get("encoding")
''')
rep('''            return self.register(elem.get("id"), buf)
        if t == "node":''', '''            return self.register(elem.get("id"), buf)
        if t in ("node", "list", "tuple", "set", "frozenset", "map", "odict"):
            return _NESTED
        raise XmlImportError(f"unknown value type {t!r}")


    def _read_nested(self, elem: ET.Element) -> Steps:
        """Steps that read a node entry or a container (see ``_read_leaf``) and return its value."""
        t = elem.get("type", "map")
        if t == "node":''')
rep('''            node = self._read_node(node_el, enclosing=enclosing, parser=parser, extraction=extraction)
            if self.ev.child_or_end(elem) is not None:
                raise XmlImportError('<entry type="node"> must contain exactly one <node>')''', '''            node = yield self._read_node(node_el, enclosing=enclosing, parser=parser, extraction=extraction)
            if self.ev.child_or_end(elem) is not None:
                raise XmlImportError('<entry type="node"> must contain exactly one <node>')''')
rep('''                v = self._read_value(child)
                if isinstance(mutable, set):''', '''                v = self._read_leaf(child)
                if v is _NESTED:
                    v = yield self._read_nested(child)
                if isinstance(mutable, set):''')
rep('''                    k = self._read_value(k_el)
                    v_el = self.ev.child_or_end(child)
                    if v_el is None:
                        raise XmlImportError("<item> must contain a key and a value")
                    mapping[k] = self._read_value(v_el)''', '''                    k = self._read_leaf(k_el)
                    if k is _NESTED:
                        k = yield self._read_nested(k_el)
                    v_el = self.ev.child_or_end(child)
                    if v_el is None:
                        raise XmlImportError("<item> must contain a key and a value")
                    v = self._read_leaf(v_el)
                    if v is _NESTED:
                        v = yield self._read_nested(v_el)
                    mapping[k] = v''')
rep('''                    mapping[name] = self._read_value(child)
            return mapping''', '''                    v = self._read_leaf(child)
                    if v is _NESTED:
                        v = yield self._read_nested(child)
                    mapping[name] = v
            return mapping''')
open('xmlio.new.py','w').write(s)
