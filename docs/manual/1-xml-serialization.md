# Saving and Restoring Parse State (XML)

pparse can save the whole state of a parse to one XML document and restore it
later, possibly on another machine. The state covers:

- every extraction, and where its bytes come from;
- every parser, and the options it was configured with;
- every result tree of nodes.

Parsing then continues where it stopped. This includes parses that stopped
because a file was still being downloaded or written.

The document is an **index into the data, not a copy of it**. It records
offsets, lengths and small values. Bulk data (tensor weights, decompressed zip
entries, large strings) stays in the original files and is re-read when it is
first accessed.

## Quick start

```python
import thirdparty.pparse.lib as pparse
from thirdparty.pparse.view.pytorch import PyTorch

model = PyTorch().open_fpath("yolov5su.pt")
pparse.save_xml(model._extraction, "yolov5su.pparse.xml.gz", fidelity="values")

# Later, or on another machine:
root = pparse.load_xml("yolov5su.pparse.xml.gz", path_map={"/home/me/models": "/data/models"})
tree = root.results()["pt"]        # the pytorch root node
tree.value["tensors"]              # loads on access
```

From the command line:

```text
pparse pytorch view yolov5su.pt --save-xml state.xml.gz --fidelity values
pparse xmlstate info state.xml.gz
pparse xmlstate load state.xml.gz --path-map /home/me/models=/data/models --breakpoint
```

Every format `view` command accepts these options:

- `--save-xml PATH`
- `--fidelity index|values|resume`
- `--hash sampled|full`
- `--xml-indent-max N|0|none` (see [Deep trees and indentation](#deep-trees-and-indentation))
- `--dump-indent-max N|0|none` (for `--print`)

`pparse scan` accepts `--save-xml`, `--fidelity` and `--xml-indent-max`.

`pparse xmlstate load` accepts these options:

- `--path-map OLD=NEW`
- `--search-dir DIR`
- `--verify hash|length|none`
- `--allow-append`
- `--resume`
- `--print`
- `--dump-indent-max N|0|none`

## Fidelity

| `fidelity` | Contents | Use it for |
|---|---|---|
| `index` | Extractions, parsers, and node structure (offsets, lengths, classes). Only cheap values are kept. | The smallest document. Everything else re-parses on access. |
| `values` (default) | `index` plus all loaded values, except bulk data. | Inspecting results without the original parse time. |
| `resume` | `values` plus each node's parser context (state machine, positions, pending children). | Continuing a parse that stopped (`EndOfDataException`). |

A node that can re-parse itself is written *unloaded* when its value is
expensive: `BytesIO` buffers, bytes longer than `inline_buffer_max` (64 KiB),
or very long sequences. At `index` fidelity the threshold is much lower. On
import, such a node re-parses the first time its `.value` is read. Only the
bytes it needs are read.

## Deep trees and indentation

The depth of a parsed tree is chosen by the data. Saving, loading and
`Node.dump()` do not use one Python call per level, so a tree that is 100,000
levels deep is saved, loaded and printed with Python's default recursion
limit.

A document is indented two spaces per level. Indentation that grows with the
depth would make a deep document grow with the square of its depth, so the
writer stops adding indentation after a limit:

| `indent_max` | Result |
|---|---|
| a number N | Levels deeper than N are written at the indentation of level N. The default is `pparse.XML_INDENT_MAX` (256 levels). |
| `0` | No indentation. Every element still starts on its own line. |
| `None` (`none` on the command line) | No limit. Do not use it for deep trees. |

```python
pparse.save_xml(extraction, "state.xml", indent_max=32)
```

The setting changes only the white space at the start of lines. A document
loads to the same tree with any setting, and a document that is shallower
than the limit is the same byte for byte.

`Node.dump()` has the same setting, counted in columns:
`Dumper(indent_max=...)` for one dumper, `Dumper.default_indent_max` for all
of them (default `DUMP_INDENT_MAX`, 256 columns), and `--dump-indent-max` on
the command line.

A deep document is still large, because every line below the limit carries
the full indentation. Measured for 100,000 nested JSON arrays:

| `indent_max` | `index` or `values` | `resume` |
|---|---|---|
| 256 (default) | 870 MB | 1,466 MB |
| 64 | 256 MB | 430 MB |
| 0 | 51 MB | 84 MB |

Use a small limit or `0` for trees that are thousands of levels deep.

## Resuming a parse on a truncated file

```python
try:
    root.load()
except pparse.EndOfDataException:
    pparse.save_xml(extraction, "state.xml", fidelity="resume")

# ... later, after the file has been completed:
root = pparse.load_xml("state.xml", allow_append=True).results()["json"]
root.load()   # continues from where it stopped
```

`allow_append=True` accepts a data file that is longer than when the document
was saved, as long as the recorded prefix still matches.

## Moving documents and data

Each file is recorded by its absolute path, by a path relative to the document,
and with a length and hash. On import, a file is looked for in this order:

1. `path_map` prefix rewrites;
2. the recorded absolute path;
3. the relative path, next to the document (and, for files a parser opened
   itself, such as safetensors shards, next to the parent file);
4. `search_dirs`.

If the data directory moved together with the document, no options are
needed.

## Verification

Offsets in the document are only meaningful for the exact bytes that were
parsed. If a different file is used, for example a newer model with the same
name, pparse would quietly read garbage. Every exported file and URL is
therefore recorded with its length and a hash:

| `verify` (export) | Hash |
|---|---|
| `sampled` (default) | sha256 over the length, the first and last 1 MiB, and 16 evenly spaced 1 MiB windows. About 18 MiB of reads at any file size. |
| `full` | sha256 of every byte. |

On import, the `verify` option controls the check:

- `hash` (default): checks the length and the recorded hash.
- `length`: checks the length only.
- `none`: skips checks and logs a warning.

A mismatch raises `XmlVerifyError`. Decompressed zip entries are checked
against their zip CRC32 when they are first computed.

## Schemas given as files

The protobuf (`pb_path`) and flatbuffers (`json_schema_path`) parsers can take
a schema from a host file path. The document then depends on that file:

- **Export** logs a warning.
- **Import** logs a warning and uses the file if it is still at that path.
  Otherwise the path is remapped like a data file. If it still can't be found,
  import fails with an error.

Prefer package resources (`pkg_namespace` + `relative_path`). The built-in
views use them.

## Safety

Every parser and class named in a document is resolved through the
`TypeRegistry` allow-list (`pparse.default_registry()`). A document cannot
make pparse import arbitrary modules. Documents that contain a DTD or entity
declarations are refused (`XmlSecurityError`).

## Writing parsers that serialize

A parser works with XML state when it follows these rules (the audit tool
checks them; see `thirdparty.pparse.lib.audit.audit`):

- **Plain values only (R1).** Node values and context fields hold only:
  - `None`, `bool`, `int`, `float`, `str`, `bytes`
  - `list`, `tuple`, `dict`, `set`, `frozenset`, `OrderedDict`
  - registered annotated types (`utils.TypedBytes`, `utils.TypedTuple`)
  - `io.BytesIO`
  - `Node`, also as a dictionary key (compared by identity)

  Any other object must be modelled as a `Node` subclass (see the pickle
  `ReduceNode` family). Shared and cyclic containers are preserved.
- **Declared fields.** Every attribute a state sets on a context must be
  listed in the context class's `XML_FIELDS`. Fields that hold schema objects
  go in `SCHEMA_FIELDS`, and the context implements
  `_xml_encode_field`/`_xml_decode_field` to store them as names.
- **State attributes.** Parser state classes list their instance attributes in
  `XML_FIELDS`. A state that cannot be saved (a live `zlib` object, say) sets
  `xml_resumable = False`. Its node then restarts from the beginning instead
  of resuming.
- **Linked extractions.** Nested parsers create their extraction with
  `parent=` (`from_reader`, `from_bytesio`, `from_fpath`). They create their
  root with `new_result_root()`. Data that isn't a plain slice of the parent
  needs explicit provenance (`Derived`, `File`).
- **Plain options.** `configure_pparser(**options)` takes only plain values
  and is decorated with `@pparse.parser_factory(module, format_version=N)`.
  Bump `format_version` when context or state fields change incompatibly.
- **Read other nodes with `.value`, not `._value`.** Imported nodes may be
  unloaded until accessed. Inside a state, read only nodes that an earlier
  state queued (see "States never load a node" in
  [Writing a Parser](2-writing-a-parser.md)).

## Document format

The format is documented by `thirdparty/pparse/data/pparse-1.xsd`. In
outline:

```xml
<pparse version="1">
  <extraction id="e0" type="BytesExtraction" name="model.pt">
    <datasource type="FileData"><path kind="posix" rel="model.pt">/abs/model.pt</path>
      <verify length="..." algo="sha256-sampled" chunk="1048576" samples="16">...</verify></datasource>
    <reader kind="range" start="0" length="..." pos="0"/>
    <parser id="p0" key="pt" module="thirdparty.pparse.lazy.pytorch" format_version="1"><options type="map"/></parser>
    <children> <extraction id="e1" ...><datasource type="Slice" of="e0" offset="0" length="..."/> ... </children>
  </extraction>
  <results>
    <result extraction="e0" key="pt" parser="p0">
      <node id="n0" offset="0" length="...">
        <value type="map" id="c0"> <entry name="zip" type="node"><node id="n1" parser="p1" .../></entry> ... </value>
        <init pos="0" start="0"> ... </init>          <!-- how to re-parse this node -->
        <context pos="..." start="0" done="1"> ... </context>   <!-- resume fidelity only -->
        <!-- an unfinished node may carry pending="next" or pending="ascend": what its last state
             step returned, when the parse stopped before acting on it (a queued child ran out of data);
             and required="1": the node that queued it cannot go on without it, so a resumed load
             takes it whatever depth limit applies -->
      </node>
    </result>
  </results>
</pparse>
```
