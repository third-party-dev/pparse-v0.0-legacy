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

## How `Node.load()` walks the tree

`Node.load()` is one loop for the node and everything queued below it. It keeps
a single pointer to the node it is working on and repeats three rules:

1. The node has queued children: take the first one. If it has to be loaded it
   becomes the current node, otherwise it is dropped from the queue.
2. Otherwise, if the node's last step returned `ASCEND`, the node is done. Go
   back to its parent and drop it from the parent's queue.
3. Otherwise run one state step of the node.

What this means for a parser:

- **A step always finishes first.** The state sets the node's own fields and
  queues children; no child starts before the state returns.
- **Then the queued children load, in queue order**, each with everything
  below it (depth first). After the last one, the node's next step runs.
- **Nesting costs no call depth.** The loop finds its way back up through the
  parent each context already has. Data nested 100,000 levels deep loads with
  Python's default recursion limit, so a parser needs no depth cap of its own.
  Keep it that way: a state must not call itself or another state for a
  nested value. It queues a child and returns.
- **A child stays first in the queue until it is done.** When the data runs out,
  `load()` raises `EndOfDataException`; calling it again walks down the first
  queued children to the node that stopped.
- **A resumed parse equals an uninterrupted one.** Each context keeps what its
  node's last step returned until the loop has acted on it. A `NEXT` or `ASCEND`
  that was waiting for a child when the data ran out is carried out after the
  child, and it is saved with `resume` fidelity (`<context pending="next">`).
- **A queued child's context parent must be the node that queued it.**
  `new_node(parent, queue=True)` guarantees this.

### States never load a node

A state must not call `load()`, and must not read `.value` of a node that is
not loaded yet. That would start a second loop inside the first. When a state
needs what a child holds, split it in two: one state queues the child and
moves to the next state, and the next state reads the loaded child.

```python
class FooParsingHeader(FooParsingState):
    def parse_data(self, node):
        ctx = node.ctx()
        node._value["index"] = ctx.parser().new_node(
            node, state=FooParsingIndex, queue=True, required=True
        )
        ctx._next_state(FooParsingBody)
        return pparse.AGAIN          # the index loads before FooParsingBody runs

class FooParsingBody(FooParsingState):
    def parse_data(self, node):
        index = node._value["index"].value   # loaded already: nothing to load here
        ...
```

`Node.load()` notices a load started from inside a state step. By default it
logs one warning per state class and carries on. With
`pparse.set_strict_loads(True)` (or `PPARSE_STRICT_LOADS=1`) it raises
`NestedLoadError`; the unit tests run this way.

The child in the example is queued with `required=True`, because the next
state reads it. The next section says why that matters.

### Required children

A caller can limit which nodes load: `Node.load(recursion=RecursionControl(...))`
skips queued children below a depth, or when a callback says so. The scanner
does this to bound memory. A skipped child stays incomplete and loads later
when someone asks for it.

That only works for a child the parse can do without. Mark a queued child as
required when the node that queues it cannot go on correctly until the child
is complete. There are two cases:

- **A later state reads the child.** The safetensors root queues its JSON
  header and reads the tensor list from it one state later. So do the pytorch
  root (zip, then pickle), the safetensors index (index, then each shard) and
  the gzip root (name of the first member).
- **The node's own next byte is only known once the child is parsed.** A JSON
  object does not know where it continues until the array inside it has ended.
  Every child of a sequential format is like this: JSON, XML, pickle streams,
  tar entries, zip entries read in file order.

```python
ctx.parser().new_node(node, state=FooParsingRecord, queue=True, required=True)
ctx.queue(other_parser.new_result_root(parent=node), required=True)   # a child made elsewhere
```

`Node.load()` loads a required child whatever the `RecursionControl` says. The
depth is still counted, and the callback is still called for it (so a node
budget counts it and a callback that raises still stops the load), but its
answer is not used. Inside the callback `recursion.must_load()` says so.

The mark covers that child only. What the child queues is decided by the
child's own marks, which is why a sequential parser marks every child it
queues.

Leave a child unmarked when its position does not depend on parsing it and no
state reads it: a protobuf length-delimited field (the parent has stepped
over it), a flatbuffers table (found by offset), an om partition. A zip entry
located from the central directory would be of this kind; entries found by
walking the file in order are not.

A skipped child that was created with a starting value (`value={}`) has a
value but is not complete. Test for it with `node.is_complete()`, not by
looking at the value.

What happens if a needed child is not marked: with a limit, a sequential
parser reads the child's bytes as its own and returns a wrong tree, fails, or
never finishes; a state that reads the child starts a nested load.
`tests/unit/test_load_limits.py` loads every fixture of `test_load_order.py`
under several limits and catches both. Add a fixture for a new parser there.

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

### Short data: what protobuf does

- `read()` and `skip()` stop at the end of a range without raising. Check the
  length of what came back, and move back before raising `EndOfDataException`.
- A payload that no later step visits (a string, a `bytes` field above
  `defer_bytes`, an unknown field) must be all there, or the step raises
  `EndOfDataException` before consuming the field. Only its last byte is read.
- A nested message that is cut short is still entered, so the partial tree shows
  it. The parent remembers where the field ends and moves there when it goes on.
- A field number the descriptor does not have is not an error. The message value
  lists it under `_unknown_fields` as `number`, `wire_type`, `offset` and
  `length` (of the payload, which is not read).
- Protobuf has no end marker: a file cut between two top-level fields loads as a
  whole message.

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
  returns (see "How `Node.load()` walks the tree").
- `required=True` (with `queue=True`): the parent cannot go on without this
  child, so a depth limit does not skip it (see "Required children"). For a
  child created another way, use `ctx.queue(child, required=True)`.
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
- [ ] No state loads a node: a child a state needs is queued by the state
  before it. No function calls itself for nested data.
- [ ] Every queued child the parse cannot do without is queued with
  `required=True`. The parser has a fixture in `tests/unit/test_load_order.py`,
  so `test_load_limits.py` loads it under depth limits.
- [ ] Options are plain values, and schemas are given as package resources.
- [ ] A `View` subclass and a `VIEWS` entry.
- [ ] Tests:
  - a small generated sample in `tests/unit`;
  - the audit is clean;
  - an XML round trip (`tests/unit/test_xml_parsers.py` shows how).
