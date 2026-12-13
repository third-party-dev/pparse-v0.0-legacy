# FORMAT: jax-export

Status: researched   Updated: 2026-12-09
(researched = from sources only, nothing confirmed on bytes; no sample was read)
Blocked: none for the FlatBuffers wrapper; the embedded MLIR bytecode needs the MLIR bytecode parser (TASK-46)
Producer(s): `jax.export.export(...)` then `Exported.serialize()` (JAX, `jax/_src/export/serialization.py`; `serialization_version` and `calling_convention_version` are in the file)        Extensions: `.jax`, `.jax_export`, `.jax_exported` (these three are Netron's registration; JAX itself returns a `bytearray` and does not name a file, **not verified**)        Backlog: TASK-95

Resolution: a JAX Export file is a **FlatBuffers** buffer with root table `jax_export.serialization.Exported`
(schema `serialization.fbs` in the JAX repo) that holds the function's signature (input/output abstract
values, pytree definitions, shardings, platforms, effects) and the program itself as **serialized MLIR
bytecode** (StableHLO) in `mlir_module_serialized`. It is not a Flax checkpoint (FORMAT-flax.md, TASK-36). The
schema has **no file identifier**, so identification is by extension and structure only. Found missing by the
Netron gap list (TASK-81).

Priority note: Phase A: status=researched schema=official netron=yes samples=none blockers=container:MLIR bytecode (TASK-46) for the program body family=FlatBuffers effort=S

## Sources
| Source | Kind (official / RE / folklore) | Covers | Notes |
| --- | --- | --- | --- |
| https://raw.githubusercontent.com/jax-ml/jax/main/jax/_src/export/serialization.fbs (accessed 2026-12-09; 5113 bytes, sha256 d2f3b6bb4fac...) | official | the whole schema; `namespace jax_export.serialization`, `root_type Exported` (l.217); the header comment says the Python bindings are generated with `flatc --python --gen-onefile` | Apache-2.0 (The JAX Authors, 2023). No `file_identifier` line |
| Netron `source/jax.js` (146 lines), `source/jax-schema.js` (227) (local checkout 280e6cc7, accessed 2026-12-09) | RE (third-party reader) | detection (`jax.js:9-18`: **any** buffer that `flatbuffers.BinaryReader.open` accepts, gated only by the registered extensions), decode as `Exported` (l.23), MLIR child (`module.mlirbc`, l.24-36), dtype table (l.105-129) | MIT. Registered `['.jax', '.jax_export', '.jax_exported']` at `view.js:7339`; README lists "JAX" as experimental |
| FORMAT-flax.md (this repo) | internal | "not to be confused with" note | |

Netron reader: yes.

## Versions
| Format version | Producer versions | Differences from previous | Samples |
| --- | --- | --- | --- |
| `Exported.serialization_version` (u16, id 0) | JAX versions not mapped; `jax_version` string (id 26) records the producer | none known; fields appended at the end of the table over time (shardings by index, abstract meshes, `jax_version` come after `vjp`) | none |
| `calling_convention_version` (u16, id 14) | same | meaning of the numbers is JAX-internal | none |

## Samples
| File | sha256 | Size | Version | Source | License | Produced by (tool + command) |
| --- | --- | --- | --- | --- | --- | --- |
| none local; none located | | | | | | |

Generate with a CPU-only `jax` install outside pparse: `jax.export.export(jax.jit(f))(jax.ShapeDtypeStruct((2,), jnp.float32)).serialize()` written to `tiny.jax_export` (API from memory, **check against the installed version**). A one-op function gives a few hundred bytes. JAX is an oracle only, never a pparse dependency. `Exported.deserialize` and `mlir_module()` give the expected function name, avals and MLIR text for comparison.

## Schema and family
- Schema: official `.fbs`, Apache-2.0, shippable under `data/fbs/jax_export/`. Includes enums `PyTreeDefKind`, `DType` (30 values), `MemorySpace`, `AxisType`, `ShardingKind`, `DisabledSafetyCheckKind`, and tables `PyTreeDef`, `AbstractDevice`, `AbstractMesh`, `PartitionSpec`, `NamedSharding`, `AbstractValue`, `Sharding`, `Effect`, `DisabledSafetyCheck`, `Exported`.
- Netron reader: yes.
- Family (§4): FlatBuffers; parser to copy `lazy/flatbuffers` (schema-as-data). `Exported.vjp` is a nested `Exported` (recursive table): the generic state must bound recursion depth.

## Identification
- Magic / signature: none (no file identifier).
- Cheap structural checks: u32 root offset at 0 in range; root vtable sane; vtable has at least the slots up to `serialization_version` and `function_name`; `serialization_version` small non-zero; `function_name` is a printable string; optionally `mlir_module_serialized` starts with the MLIR bytecode magic `4D 4C EF 52` ("ML\xefR", FORMAT-mlir.md) once the vector is located.
- Distinguish from: every other identifier-less FlatBuffers file (MNN, RKNN, TFLite without `TFL3` in old files): by extension plus the `Exported` slot pattern and the nested MLIR magic. Netron's own detection is looser (any FlatBuffers) and would claim any file with these extensions.
- Probe design: Rank.MAGIC (not STRUCTURE: no signature) for extension plus structure including the nested bytecode magic; weak signal: extension alone = Rank.EXTENSION.

## File map
Source-stated only: one FlatBuffers buffer. The MLIR bytecode is a byte vector inside it (`mlir_module_serialized: [byte]`), so it is a nested region to expose as a child extraction (`embedded:mlir-bytecode`). No framing known.

## Structures
`Exported` (root; vtable ids, byte slot = 4 + 2*id; Netron `jax-schema.js:196-227` and the `.fbs` agree on order):

| id | Field | Type |
| --- | --- | --- |
| 0 | serialization_version | uint16 |
| 1 | function_name | string |
| 2 | in_tree | PyTreeDef |
| 3 | in_avals | [AbstractValue] |
| 4 | out_tree | PyTreeDef |
| 5 | out_avals | [AbstractValue] |
| 6 | nr_devices_short | int16 |
| 7 | in_shardings | [Sharding] |
| 8 | out_shardings | [Sharding] |
| 9 | platforms | [string] |
| 10 | ordered_effects | [Effect] |
| 11 | unordered_effects | [Effect] |
| 12 | disabled_checks | [DisabledSafetyCheck] |
| 13 | mlir_module_serialized | [byte] |
| 14 | calling_convention_version | uint16 |
| 15 | module_kept_var_idx | [uint16] |
| 16 | uses_global_constants | bool |
| 17 | vjp | Exported (recursive) |
| 18 | nr_devices | uint32 |
| 19 | unique_avals | [AbstractValue] |
| 20 | unique_abstract_meshes | [AbstractMesh] |
| 21 | unique_named_shardings | [NamedSharding] |
| 22-25 | in_avals_idxs, out_avals_idxs, in_shardings_idxs, out_shardings_idxs | [uint32] (indices into the `unique_*` tables, newer files) |
| 26 | jax_version | string |

(Slot ids derived from Netron's byte offsets 4..56 step 2; the two lists were not diffed line by line beyond the order.) `AbstractValue`: kind, shape:[string] (strings so that symbolic dimensions fit), dtype, memory_space, weak_type.

## Tensors
No weights. The model is a function with typed inputs and outputs: `in_avals`/`out_avals` give dtype and shape per argument. Constants are inside the MLIR module (or passed as arguments; `uses_global_constants`).
- dtype is the schema's `DType` enum: bool 0, i8 1, i16 2, i32 3, i64 4, ui8 5, ui16 6, ui32 7, ui64 8, f16 9, f32 10, f64 11, c64 12, c128 13, bf16 14, i4 15, ui4 16, f8_e4m3b11fnuz 17, f8_e4m3fn 18, f8_e4m3fnuz 19, f8_e5m2 20, f8_e5m2fnuz 21, f0 22, f8_e4m3 23, f8_e3m4 24, f8_e8m0fnu 25, f4_e2m1fn 26, key_fry 27, key_rbg 28, key_unsafe_rbg 29. Registry mapping (decision-2) needs F8 and F4 variants and PRNG key types: add there, not locally.
- **Netron discrepancy**: `jax.js:105-129` maps `aval.dtype` 1 to bool, 2 to int8, ..., 11 to float32, which is the schema's value **plus one** (schema bool = 0, f32 = 10), and throws for values above 22. Either Netron's table is stale/wrong or an older schema numbered them differently. The schema is the authority; Phase B must settle it on a sample (E2: export an f32 and an i32 function).

## Graph
The JAX Export layer has no graph; the graph is the MLIR module (StableHLO ops) in `mlir_module_serialized`. A pparse view would show the signature (inputs/outputs from avals) and delegate the body to the MLIR bytecode parser (TASK-46); Netron does the same (`jax.js:25-36`, falls back to an inputs/outputs-only graph when the module is absent or unrecognised).

## Provenance metadata
`jax_version`, `function_name`, `serialization_version`, `calling_convention_version`, `platforms`, `nr_devices`, `disabled_checks`, `ordered_effects`/`unordered_effects`.

## Companion files and dependencies
- MLIR bytecode: child extraction handed to the scanner; depends on TASK-46 (`pparse mlir`, `.mlirbc` is its binary sub-artifact). No new `pparse-cont:` task.
- `in_tree`/`out_tree` pytree definitions carry `custom_auxdata` bytes whose encoding is JAX-internal (opaque).
- `in_shardings`/`out_shardings` may hold `hlo_sharding_proto` bytes (an XLA protobuf, opaque unless the XLA `.proto` is added).

## Schemas
Not shipped in this pass. Proposed: `data/fbs/jax_export/serialization.fbs` (pinned to a JAX release tag, see the `serialization_version` question) and a rendered `schema.json`.

## Inferences
| Claim | Evidence | Counter-evidence checked |
| --- | --- | --- |
| The file is a FlatBuffers `Exported` without a file identifier. | E5-from-source (the `.fbs` has no `file_identifier`; Netron decodes with `Exported.create`). Not seen on bytes. | none |
| Netron's dtype table is shifted by one against the schema. | E3: two sources in the same Netron checkout (`jax.js` vs `jax-schema.js` enum) disagree; the JAX `.fbs` agrees with the schema file. | which is right on a real file is unchecked |

## Open questions / next session
- Build a sample; confirm identifier-less layout, the slot list, the dtype numbering, and the nested MLIR magic.
- Which JAX release introduced each table field (`*_idxs`, `jax_version`, abstract meshes) and the `serialization_version` values: pin a schema.
- Is the file extension convention real (`.jax_export`)? Search JAX docs/examples.
- Recursion limit for `vjp`; depth seen in practice.
- Does a probe need the MLIR magic, or is `Exported` slot plausibility enough to avoid claiming arbitrary FlatBuffers?

## Test vectors
None (no sample).
