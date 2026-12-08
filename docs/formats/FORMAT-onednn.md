# FORMAT: onednn

Status: identified   Updated: 2026-12-04
(identified = key set and layout seen on the first and last 4 KiB of one public sample and matched against two independent source readers; nothing else confirmed on bytes)
Blocked: none (plain JSON; `lazy/json` exists, no pparse-cont needed)
Producer(s): oneDNN Graph API (`dnnl_graph_graph::serialize`, triggered by `ONEDNN_GRAPH_DUMP`), benchdnn graph test inputs        Extensions: .json (generic)        Backlog: TASK-55

Resolution: "oneDNN" is a **library**, not a model format. The task text
("oneDNN files (.json)") and the `onednn` entry in
`ident/extensions.py:576-588` (`exts: ['.json']`, note "Low-level operator
library; no standard model format.") are right that there is no *standard*
model format, but there **is** one de-facto file artifact: the **oneDNN Graph
API graph dump**, a JSON file holding a graph of ops over logical tensors
(no weights). Netron reads exactly this (`source/onednn.js`). The other thing
named in the assignment, the primitive cache blob, is documented as opaque,
GPU-only, same-system-only and is not a distinct model format (see
"Not a format" below). So: one real but small, weightless, JSON-only format,
no tensors with data, plus a library that has no format.

## Sources
| Source | Kind (official / RE / folklore) | Covers | Notes |
| --- | --- | --- | --- |
| `netron/source/onednn.js` (commit dd82f5d, 290 lines; match at :6-11, graph build :32-95, attribute types :105-182, dtype map :222-237) | RE (reader) | Match rule, top-level keys, `graph[]` layer shape, attr types, dtype names | Access 2026-12-04. Netron is MIT (`netron/LICENSE`). Netron has a reader: **yes** |
| `netron/source/onednn-metadata.json` (149 `"name"` entries counted) | RE | Op kind names, categories, named input/output slots per op | Access 2026-12-04. Op names only; not a schema |
| `netron/test/models.json:4377-4413` | RE | 5 public sample links (versions 3.0.0, 3.1.0, 3.3.0, 3.6.0), all from Netron issue #1006 | zips on GitHub attachments, not fetched |
| https://raw.githubusercontent.com/oneapi-src/oneDNN/main/src/graph/interface/graph.cpp (`dnnl_graph_graph::serialize`, ~:205-243; dump sites ~:402-408 and ~:454-471; repo now at `uxlfoundation/oneDNN`) | official (writer source) | Top-level keys and their order: `version`, `engine_kind`, `fpmath_mode`, `fpmath_mode_apply_to_int`, `deterministic`, `input_ports`, `output_ports`, `graph`; dump names `graph-<id>.json`, `graph-<id>-partitioning.json` | Access 2026-12-04, raw file read with line numbers. Apache-2.0 (header line 2-14) |
| `.../src/graph/interface/op.hpp:591-610` (`op_t::save`) | official | Op object keys: `id`, `name`, `kind`, `attrs`, `inputs`, `outputs`; `op_depth` and `matched` attrs are dropped before writing | Access 2026-12-04 |
| `.../src/graph/interface/value.hpp:170-196` (`value_t::save`) | official | Logical-tensor keys: `id`, `dtype`, `shape`, `stride`, `layout_type`, `property_type`; unknown shape/stride written as `[-1]` | Access 2026-12-04 |
| `.../src/graph/utils/attribute_value.hpp:203-222` | official | Attr object `{type,value}` with types `bool`, `s64`, `f32`, `f32[]`, `s64[]`, `string` | Access 2026-12-04 |
| `.../tests/benchdnn/graph/deserialize.cpp` (`deserialized_graph_t::load` ~:412-420; dtype map ~:69-100; property map ~:101-110) | official (reader source) | The library's own reader of the same JSON: declared fields incl. all eight top-level keys; dtype and property_type strings | Access 2026-12-04. Reader is in benchdnn, not in libdnnl |
| https://uxlfoundation.github.io/oneDNN/dev_guide_graph_dump.html | official doc | `ONEDNN_GRAPH_DUMP=graph[,subgraph]`, build flag `ONEDNN_ENABLE_GRAPH_DUMP` (default ON), example names `graph-100001.json`, `graph-100001-partitioning.json`, `graph-100002-<digits>.json` | Fetch summary; internal JSON structure not documented there |
| https://uxlfoundation.github.io/oneDNN/dev_guide_persistent_cache.html | official doc | Primitive cache blob: opaque, OpenCL/Level Zero GPU only, "safely used only on the system where it is created" | Fetch summary, quotes not verified on raw page |
| https://github.com/uxlfoundation/oneDNN/tree/main/tests/benchdnn/inputs/graph (e.g. `pattern/f32/avgpool_3d_chain_fusion.json`, 5927 bytes) | official (test corpus) | Many small public sample graphs | Apache-2.0 (repo LICENSE) |

## Versions
| Format version | Producer versions | Differences from previous | Samples |
| --- | --- | --- | --- |
| No format-version field. The JSON `version` string is the **oneDNN library version** (`major.minor.patch` from `dnnl_version()`, `graph.cpp` serialize) | 3.0.0 (Netron test list, and the benchdnn sample seen), 3.1.0 (sample "with ports": `input_ports`/`output_ports` present), 3.3.0 (f8), 3.6.0 (int4), current release tag v3.14.2 (published 2026-11-04, GitHub API) | Keys added over time: `input_ports`/`output_ports` (3.1.0 sample name suggests; unconfirmed which release added them), `fpmath_mode_apply_to_int`, `deterministic` (present in current writer; absent in the 3.0.0 sample seen), dtypes `f8_*`, `s4`/`u4` (Netron tests 3.3.0 / 3.6.0). Netron requires only `version`, `engine_kind`, `fpmath_mode`, `graph` (`onednn.js:8`) | see Samples |

## Samples
| File | sha256 | Size | Version | Source | License | Produced by (tool + command) |
| --- | --- | --- | --- | --- | --- | --- |
| `avgpool_3d_chain_fusion.json` (only first/last 4 KiB read; kept in scratchpad `onednn_src/sample/`, not in PKG) | not computed (partial read) | 5927 B (GitHub API listing) | "3.0.0" | https://github.com/uxlfoundation/oneDNN/blob/main/tests/benchdnn/inputs/graph/pattern/f32/avgpool_3d_chain_fusion.json | Apache-2.0 | oneDNN benchdnn corpus (graph dump) |
| `resnet50-sample-graph.json`, `sample-graph-100001.json`, `sample-graph-with-ports-100001.json`, `f8_matmul.json`, `int4-matmul.json` | n/a | unknown | 3.0.0/3.0.0/3.1.0/3.3.0/3.6.0 | Netron `test/models.json:4377-4413` (GitHub issue attachments, zipped) | unknown (user attachments) | oneDNN graph dumps (`ONEDNN_GRAPH_DUMP=graph`) |
| Many `*.json` | n/a | mostly small | various | `tests/benchdnn/inputs/graph/{pattern,op,harness...}` | Apache-2.0 | benchdnn |
| Local in PKG | - | - | - | `find` over `tests/data` and `tests/labs` for `*onednn*`, `*dnnl*`: none | - | - |

Small samples can be generated by any application that builds a oneDNN Graph
and runs with `ONEDNN_GRAPH_DUMP=graph` (e.g. benchdnn `--graph`), but the
public corpus above already covers it.

## Schema and family
- Schema: **none** published (no `.proto`/JSON Schema). The writer source
  (`op_t::save`, `value_t::save`, `attribute_value_t::save`) is the de-facto
  spec. Shippable: n/a (hand-written layout, fields recorded below as facts
  only, not copied code).
- Netron reader: **yes** (`netron/source/onednn.js`, `onednn-metadata.json`).
- Family (§4 catalog): none fits exactly; the closest is "Companion-file sets"
  only in the sense of claim-by-content. It is a **plain JSON graph document**
  (non-model-weights artifact). Parser to copy: `lazy/json` (`probe` at
  `lazy/json/__init__.py:97-102`, Rank.MAGIC `{`, Rank.EXTENSION `.json`)
  plus a thin schema layer on top; `lazy/safetensors` handles its JSON header
  but is not otherwise relevant.

## Identification
- Magic / signature: **none** (text JSON). First bytes of the sample read:
  `{\n  "version": "3.0.0",\n  "engine_kind": "cpu",\n  "fpmath_mode": "strict",\n  "graph": [` (E3: matches `onednn.js:8` and `graph.cpp` writer).
- Cheap structural checks (<=4 KiB head): parse as JSON; require keys
  `version` (string), `engine_kind` (`cpu`/`gpu`), `fpmath_mode`, `graph`
  (array of objects with `id`, `kind`, `inputs`, `outputs`); this is exactly
  Netron's predicate (`onednn.js:8`). Current writer emits `version`
  first, then `engine_kind`, `fpmath_mode`, `fpmath_mode_apply_to_int`,
  `deterministic`, `input_ports`, `output_ports`, `graph` last
  (`graph.cpp` serialize), so in recent files `graph` may fall after 4 KiB of
  ports; the 3.0.0 sample put `graph` right after `fpmath_mode`. Key order is
  not a stable rule: a probe should look for the key names, not their order.
  Tail check: sample ends `}\n  ]\n}` (end of `graph` array and top-level object),
  consistent with the writer's `end_object` + `write_newline`.
- Distinguish from: other `.json` model files; a oneDNN dump has no `nodes`,
  `model_config` etc. The `version`+`engine_kind`+`fpmath_mode` triple is the
  discriminator. Key-name collisions with other JSON in `ident/extensions.py`
  (`onnx` also claims `.json`, extension list line 590) make extension alone
  useless.
- Probe design: Rank.STRUCTURE on key set (Rank.EXTENSION `.json` as weak).
  Weak signals: `"engine_kind"`, `"fpmath_mode"`, `"layout_type"`,
  `"property_type"` substrings in first 4 KiB.

## File map
not covered in breadth pass (a JSON document; "file map" will be the JSON
tree: top-level object -> `graph[]` -> op -> `inputs[]`/`outputs[]`/`attrs`).

## Structures
Facts below are source-stated and consistent with the sample head; marked
unconfirmed beyond that sample.
- Top-level object keys (writer `graph.cpp` serialize; reader
  `deserialize.cpp` load): `version`, `engine_kind`, `fpmath_mode`,
  `fpmath_mode_apply_to_int`, `deterministic`, `input_ports` (array of tensor
  ids), `output_ports`, `graph` (array of ops). (unconfirmed on bytes except
  `version`, `engine_kind`, `fpmath_mode`, `graph`)
- Op object (`op.hpp:591-610`; sample confirms keys): `id`, `name`, `kind`
  (op kind string, e.g. `AvgPool`), `attrs` (map name -> `{type,value}`),
  `inputs[]`, `outputs[]` (logical tensors).
- Logical tensor (`value.hpp:170-196`; sample confirms): `id`, `dtype`,
  `shape`, `stride`, `layout_type`, `property_type`. `shape == [-1]` means
  unknown (`value.hpp:181`; `onednn.js:41`).
- Attr types (`attribute_value.hpp:203-222`): `bool` (value 0/1 in sample),
  `s64`, `f32`, `f32[]`, `s64[]`, `string`. Netron additionally tolerates
  numbers encoded as strings and `[..L]` style strings (`onednn.js:117-170`),
  so some producers write values as text. Unknown attr type -> Netron throws.

## Tensors
- Metadata: logical tensors inside each op's `inputs`/`outputs`, keyed by
  numeric `id`; the same id repeats across ops (producer output = consumer
  input). Netron requires repeated ids to have identical dtype/shape
  (`onednn.js:44-47`).
- **Data: none.** The file has no weight bytes. Netron treats a graph-level
  `Wildcard` op with no inputs as a placeholder whose output ids are the
  graph's tensors (`onednn.js:28-30`) and sets `property_type` as the tensor
  category; `constant` tensors still carry no data.
- dtype strings -> registry names (Netron map `onednn.js:222-237`; library map
  `deserialize.cpp:69-100`): `f32`, `f16`, `bf16`, `f8_e4m3`, `f8_e5m2`, `s8`,
  `u8`, `s4`, `u4`, `s32`, `s64`, `boolean`, `undef`. No packed/quantized
  layout bytes exist since there is no data.
- `property_type`: `constant`, `variable`, `host_scalar`, `undef`
  (`deserialize.cpp:101-110`). `layout_type`: sample shows `strided`; other
  values unconfirmed.

## Graph
- Nodes: `graph[]` entries, op type = `kind` string; Netron's metadata lists
  149 names (`onednn-metadata.json`) with categories and named
  input/output slots; ordering of `inputs[]` is positional.
- Edges: by numeric tensor `id`. Graph `input_ports`/`output_ports` (when
  present) list tensor ids; absent in older dumps (sample "3.0.0" has none).
- Subgraphs / control flow: none in the JSON. `ONEDNN_GRAPH_DUMP=subgraph`
  produces separate files per partition (doc page), each the same shape.
  Post-partition dumps (`graph-<id>-partitioning.json`) set extra attrs
  `partition_id` and `backend` on ops (per fetch of `graph.cpp`; unconfirmed
  on raw lines). Fused ops are ordinary ops with `kind` names; no nested graph.

## Provenance metadata
`version` (library version), `engine_kind`, `fpmath_mode`,
`fpmath_mode_apply_to_int`, `deterministic`; op `name` strings; post-partition
`partition_id`/`backend` attrs. No timestamp, host or tool string.

## Companion files and dependencies
None. Sibling dump files for subgraphs/partitioning share a graph id in the
file name (`graph-<id>*.json`) but no file references another.
Containers without a pparse parser: none (JSON exists in `lazy/json`).

### Not a format
- **Primitive cache blob** (`dnnl_primitive_get_cache_blob`): doc says content
  and size are "not specified", GPU (OpenCL / Level Zero) only, tied to
  oneDNN version + git hash and to the device (doc page above). Applications
  store it under their own key/file name, so there is no extension, magic or
  layout to identify. Out of scope for pparse unless a sample appears.
- **oneDNN verbose / primitive descriptors** are log lines, not files.
- `.json` model inputs for other frameworks are unrelated.

## Schemas
None to ship. If a view is built, the Op/LogicalTensor/Attr key tables above
are the schema (hand-written, derived from facts, no copied code).

## Inferences
- Claim: the sample `avgpool_3d_chain_fusion.json` is a oneDNN Graph dump.
  Evidence **E3** (redundancy across two independent readers and the writer):
  head 4 KiB shows keys `version`/`engine_kind`/`fpmath_mode`/`graph`, op keys
  `id`/`name`/`kind`/`attrs`/`inputs`/`outputs`, logical tensor keys
  `id`/`dtype`/`shape`/`stride`/`layout_type`/`property_type`, attr
  `{type,value}` pairs with types `string`, `s64[]`, `bool`; tail 4 KiB
  closes `outputs` -> op -> `graph` -> object (`}` `]` `}`). Counter-evidence
  checked: no `input_ports`/`output_ports`/`deterministic` keys in this
  3.0.0 file, which fits the older writer, and Netron does not require them.
  Not read: the middle of the file, so op/id consistency is not verified.

## Open questions / next session
- Fingerprint a second sample with `input_ports` (3.1+), and a recent
  (3.14) dump, to learn real key order and whether `graph` can start beyond
  4 KiB; fetch one of Netron's issue-1006 zips (small) to confirm.
- Which release introduced `input_ports`/`output_ports`,
  `fpmath_mode_apply_to_int`, `deterministic` (git blame/release notes).
- Full list of `layout_type` values and op kind names (from
  `src/graph/interface/c_types_map.hpp`/`op_def.hpp`; not fetched) and the
  `data_type2str` writer table (only reader tables checked).
- Value of a parser: no tensor data, graph is of library-level fused ops;
  suggest a Graph view only (decision-3) and treat `.json` identification as
  structure-ranked. Decide with the owner whether to ship it at all.
- Sibling formats with no task: none noted.

## Test vectors
not covered in breadth pass.

Priority note: Phase A: status=identified schema=none netron=yes samples=public blockers=none family=none(plain JSON graph document, no weights) effort=S
