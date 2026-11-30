# Writing a Parser

This chapter is for adding a new format to pparse. It covers:

- the package layout;
- how states work;
- the shared building blocks every parser uses;
- how to give the format a view and a CLI command.

Copy the structure of a small existing parser (zip or safetensors) and follow
the conventions below. Phase 2 of the consistency plan will add a template
package and a conformance suite.

## Package layout

```
src/thirdparty/pparse/lazy/<format>/
  __init__.py   # configure_pparser (+ the Parser class), register(registry); docstring: value layout
  state.py      # <Format>ParsingState(pparse.State) and the parsing states
  node.py       # context class(es) and Node subclasses (only if needed)
  meta.py       # constants, magic numbers, schema helpers (only if needed)
```

- `configure_pparser(**options)` is decorated with
  `@pparse.parser_factory("thirdparty.pparse.lazy.<format>")`. Options must
  be plain values: strings, numbers, lists and dicts.
- `register(registry)` registers the factory, the format's state base class,
  and any context or `Node` subclasses. Then add the module to
  `BUILTIN_PARSER_MODULES` in `lib/registry.py`.
- A package that only holds schema helpers (like `lazy/onnx`) says so in its
  docstring and does not register a parser.

## States and the return contract

A node is parsed by a stack of states. `Node.load()` calls the top state's
`parse_data(node)` until the node is complete:

| A state ... | meaning |
|---|---|
| returns `pparse.AGAIN` | Run the top state again, usually after replacing itself with `ctx._next_state(NextState)`. |
| returns `pparse.NEXT` | Pop the top state (if more than one is stacked), then run the new top. |
| returns `pparse.ASCEND` | The node is complete. |
| raises `EndOfDataException` | Not enough data *yet*. Raise it **before consuming anything**; the read helpers below do this. The state then simply runs again when more data arrives (resume). |
| raises `UnsupportedFormatException` | The data does not match the format. |

Any other return value is a bug, and `Node.load()` raises
`UnsupportedFormatException` for it.

```python
class FooParsingState(pparse.State):
    """Base class of foo parser states."""

class FooParsingComplete(FooParsingState, pparse.CompleteState):
    """Terminal state: the node is complete."""

class FooParsingHeader(FooParsingState):
    def parse_data(self, node):
        ctx = node.ctx()
        magic, count = ctx.unpack("<4sI", "foo header")
        if magic != b"FOO1":
            raise pparse.UnsupportedFormatException(f"bad magic {magic!r}")
        node._value["count"] = count
        ctx._next_state(FooParsingRecords)
        return pparse.AGAIN
```

- A state that keeps instance attributes lists them in `XML_FIELDS`, so they
  are saved with the parse state.
- A state that holds something that can't be saved (a live decompressor, say)
  sets `xml_resumable = False`. It also lists those attributes in
  `XML_TRANSIENT`.

## Reading bytes

Use the `NodeContext` helpers instead of `peek` + length check + `raise`.
Every one of them raises `EndOfDataException` *before* moving, with a
standard message: `Not enough data to parse <what> (need N bytes at offset X,
have K)`.

| Helper | Use |
|---|---|
| `ctx.peek_exact(n, what)` / `ctx.read_exact(n, what)` | Exactly `n` bytes. |
| `ctx.peek_at_least(minimum, window, what)` | Scanners that look at a window (text formats). |
| `ctx.unpack(fmt, what)` / `ctx.peek_unpack(fmt, what)` | `struct` formats. |
| `ctx.read_u8/u16/u32/u64/i8/.../i64(byteorder="<")`, `ctx.read_int(kind)`, `ctx.peek_int(kind)` | Integers. |
| `ctx.read_varint()` / `ctx.peek_varint()` | LEB128 (protobuf-style) varints. |
| `ctx.read_until(delim, max_len)`, `ctx.read_cstring(max_len, encoding)` | Delimited data. |
| `raise ctx.not_enough(needed, available, what, unit="bytes")` | Any other short-data condition, with the same message format. |

**Read a whole field at once when you can** (e.g. a length prefix and its
body together). A state that stops half-way through a multi-part read can't
simply be re-run.

## Creating child nodes

```python
child = parser.new_node(parent, value={}, state=FooParsingRecord, queue=True, _type_desc=desc)
```

- `value`: the initial value. Use `UNLOADED_VALUE` (the default), or an empty
  container that the states fill.
- `state`: the child's initial state (validated against the parser's states).
- `ctx_class`: defaults to the parser's `CONTEXT_CLASS`.
- `reader` / `length`: where the child starts (default: the parent's current
  position) and, optionally, its exact size.
- `queue=True`: `Node.load()` loads the child after the parent's current state
  returns.
- `**ctx_fields`: context attributes to set. Each must be declared in the
  context class's `XML_FIELDS`.

Small named helpers such as `new_map_node` are fine as one-line wrappers.

## Finishing a child

When a child's data ends, its last state calls `ctx.finish(node)`. That sets
the child's length to the bytes consumed and moves the parent past it. A root
node is left unchanged.

## Views and the CLI

A view is the convenience entry point: open a file or URL, parse it, and
expose helpers. Subclass `View` (`view/base.py`):

```python
class Foo(View):
    """Foo files."""

    PARSER_MODULE = "thirdparty.pparse.lazy.foo"
    RESULT_KEY = "foo"
    DEFAULT_NAME = "unnamed.foo"
    PARSER_OPTIONS = {}            # or override parser_options(fname)

    def _after_load(self):         # optional post-processing
        ...
```

`open_fpath`, `from_bytesio`, `open_url`, `root_node`, `errors`, `complete`
and `print_errors` come from the base class:

- Parse errors are recorded in `view.errors`.
- `EndOfDataException` (a partial file) never raises.
- Other errors raise only with `Foo(tolerant=False)`.

To add a `pparse foo view PATH` command, add a `FormatCommands` entry to
`VIEWS` in `cli/formats.py`. Then add a small `cli/pparse_foo.py` whose
registrar calls `register_format(subparsers, "foo")`, and an entry point in
`pyproject.toml`. The generated command supports:

- `--print`;
- `--save-xml` / `--fidelity` / `--hash`;
- http(s) URLs as the path;
- `--breakpoint`, which drops into pdb with `obj`, `root`, and any names
  from the entry's `locals`.

## Checklist

- [ ] States derive from your `<Format>ParsingState(pparse.State)`, and the
  terminal state from `pparse.CompleteState`.
- [ ] All reads use the context helpers. No `if len(data) < n: raise ...`.
- [ ] Children are created with `parser.new_node(...)` and finished with
  `ctx.finish(node)`.
- [ ] Every attribute set on a context or state is declared (`XML_FIELDS`).
  Run `pparse.lib.audit.audit(extraction)` on a sample.
- [ ] States read *other* nodes with `.value`, not `._value`. Imported nodes
  load on demand.
- [ ] Options are plain values, and schemas are given as package resources.
- [ ] A `View` subclass and a `VIEWS` entry.
- [ ] Tests:
  - a small generated sample in `tests/unit`;
  - the audit is clean;
  - an XML round trip (`tests/unit/test_xml_parsers.py` shows how).
