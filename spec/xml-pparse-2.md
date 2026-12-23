# pparse-2 XML projection v1

pparse-2 is the store dump ([store-dump.md](store-dump.md)) written as XML.
Every CDDL type in `value.cddl` and `store.cddl` has exactly one XML form,
given below, so a reader rebuilds the same dump records byte for byte.

## Document

A document is UTF-8 XML 1.0 with root
`<pparse version="2" fidelity="index|values|resume">`. Its children are, in
order, `<sources>`, `<nodes>`, `<fixed>`, `<thunks>`, `<overlays>`,
`<errors>` and `<requests>`, each holding one element per row in dump order
(`source`, `node`, `fixed-state`, `thunk`, `overlay`, `error`, `request`).
Empty sections are written as empty elements.

## Characters

- Character data and attribute values are written with `&lt;`, `&amp;`,
  `&gt;` and `&quot;` as usual. U+000D is always written as `&#13;` and, in
  attributes, U+0009 and U+000A as `&#9;` and `&#10;`, because XML parsers
  normalize them otherwise. No other whitespace is added or removed inside a
  Value element.
- Byte strings are padded base64 (RFC 4648 section 4) without whitespace.

## Values

| Value | XML |
|---|---|
| null | `<null/>` |
| bool | `<bool value="true"/>` or `<bool value="false"/>` |
| int | `<int>-7</int>` (signed decimal, no leading zeros, no `+`) |
| bigint | `<bigint>18446744073709551616</bigint>` (signed decimal) |
| float | `<float width="16" bits="7e00"/>`: width 16, 32 or 64, and exactly 4, 8 or 16 lowercase hex digits of the IEEE bit pattern |
| text (tstr) whose characters are all allowed in XML 1.0 | `<text>hello</text>` |
| text (tstr) containing a character XML 1.0 forbids (C0 controls other than tab, LF and CR; U+FFFE; U+FFFF) | `<text form="base64">BASE64-OF-UTF-8</text>` |
| encoded text (tag 40001) | `<encoded-text encoding="latin-1">BASE64-OF-RAW</encoded-text>` |
| bytes | `<bytes>AP8=</bytes>` |
| span | `<span source="1" offset="4" length="8"/>` |
| list | `<list>` with the item Values as children, in order |
| map (tag 40003) | `<map>` with `<pair>` children in order, each holding exactly two Values (key, then value); duplicate keys kept |
| noderef | `<noderef id="12" generation="1"/>` |

`<text form="base64">` always rebuilds a plain text string and
`<encoded-text>` always rebuilds tag 40001, so the two never collide.

## Rows

The rule for every row is the same:

- **Attributes** hold the fields whose CDDL type is an unsigned integer
  (`u64`, unsigned decimal), a `bool` (`true`/`false`), a fixed text choice
  (`kind`, `algorithm`, the error `code`), a `tstr` that is a name
  (`unipath`, `kind` of a node, parser `id` and `version`, `codec`) or a
  `digest256` (lowercase hex). A null value of such a field is written by
  omitting the attribute only where the CDDL allows null
  (`source-order`).
- **Child elements**, named after the CDDL field, in CDDL order, hold every
  other field: Values, spans, noderefs, nested arrays and fields that may be
  null. A child element holds exactly one Value element, or `<null/>`.

So, for example:

```xml
<node id="2" generation="0" ordinal="0" kind="member"
      loaded="true" truncated="false" failed="false" required="false">
  <parent><noderef id="1" generation="0"/></parent>
  <span><span source="1" offset="0" length="1024"/></span>
  <parser id="tar" version="1.0" fixed-digest="b0b2...5f13"/>
  <state><null/></state>
  <value><map><pair><text>name</text><text>a</text></pair></map></value>
</node>
```

| Row | Attributes | Children |
|---|---|---|
| source | id, generation, unipath, kind | `end`, `verification`, `derivation`, `holes`, `checkpoints` |
| node | id, generation, ordinal, kind, loaded, truncated, failed, required | `parent`, `span`, `parser`, `state`, `value` |
| fixed-state | digest | `contents` |
| thunk | required | `node`, `parser`, `init-state`, `span` |
| overlay | kind, source, source-order (absent when null), emission-order | `target`, `by`, `detail` |
| error | ordinal | `node`, `error` |
| request | | `node`, `request` |

Composite fields:

- `parser` is an empty element with attributes `id`, `version` and
  `fixed-digest`.
- `end` is `<end state="unknown"/>`, `<end state="pending" length="n"/>` or
  `<end state="final" length="n"/>`.
- `verification` holds `<verification size="n" algorithm="...">` with
  `<sample offset="o" length="l" digest="hex"/>` children; a null
  verification is `<verification><null/></verification>`. The same null
  rule applies to `derivation`.
- `derivation` is `<derivation codec="...">` with `<params>` (one Value) and
  `<inputs>` (span Values).
- `hole` is `<hole offset="o" length="l">` with an `<error>` child.
- `checkpoint` is `<checkpoint input-offset="i" output-offset="o">` with the
  state as base64 character data (inline codec checkpoint).
- `error` is `<error code="...">` with the message as character data.
- `request` is the request message written as a Value tree: `<list>` with
  the request's items (its name as `<text>`, ids as `<int>`), so it rebuilds
  exactly. Requests are rare and small; this keeps one form for all of them.

A detached node has `<parent><null/></parent>`. Missing optional data is an
explicit null, never an invented value.

## Fidelity

| Level | Contains |
|---|---|
| `index` | Sources (identity, end, verification, derivation, holes), node identity, topology, kind, parser identity, spans, flags, fixed-state rows by digest only, thunks, overlays, errors. `state` and `value` are written as `<state omitted="true"/>` and `<value omitted="true"/>` except cheap values (null, bool, int, float, and text or bytes up to 64 bytes). |
| `values` | `index` plus every loaded `value`. Bulk data stays a span. |
| `resume` | `values` plus every `state`, fixed-state `contents`, checkpoints and the `requests` section (pending requests, with their `required` flags in child requests). |

Only `resume` is lossless. At `resume` fidelity CBOR dump → XML → CBOR dump
is byte-identical by construction: every row field has exactly one form,
every Value distinction (int vs bigint, float width and bits, text vs
encoded text, map order and duplicate keys) has its own form, and nothing is
omitted.

## Verification and streaming

On import the host verifies each source's verification facts (size and
sampled digests) before resuming. A changed or inaccessible source is
reported, and any explicit append policy is applied by the host.

Writers stream rows and Value children in order without buffering the whole
store. Readers enforce the configured depth, item and byte limits of the
CBOR profile while reading.
