# FORMAT: nnabla

Resolution: "nnabla" is Sony's Neural Network Libraries (NNabla, Apache-2.0). The task text and `ident/extensions.py:510-523` (exts `['.nntxt']`, `.nnp` only in a comment and in the notes) name three extensions; sources resolve them to **two distinct file formats plus members**:

1. **NNP family (the NNabla interchange format)**: one protobuf schema (`NNablaProtoBuf`, root message) stored in up to four physical shapes.
   - `.nnp` = a plain ZIP archive ("Neural Network Pack") holding `nnp_version.txt`, `network.nntxt` and `parameter.h5` *or* `parameter.protobuf` (nnabla `nnp_format.py:17-31`, `get_file_handle.py:455-457`). Not a separate binary format: a container for the next three.
   - `.nntxt` (also `.prototxt`) = text-format protobuf of `NNablaProtoBuf` (network, executors, optimizers, monitors, datasets; parameters only if the user saved them inline). Needs the **protobuf-text** container (TASK-18.2).
   - `parameter.protobuf` = binary protobuf of `NNablaProtoBuf` carrying only `parameter` messages (float32 data).
   - `parameter.h5` = HDF5 file, one dataset per parameter name (`/`-separated group path), attrs `need_grad` and `index`. Needs the **HDF5** container (TASK-18.1). The nnabla docstring says h5 "Will be obsolete soon" (`nnp_format.py:30`) but `save()` still defaults to `.h5` (`save.py:364`).
2. **NNB** (`.nnb`, "NNabla C Runtime binary"): an unrelated, headerless-magic, C-struct-based binary produced from an NNP by `nnabla_cli convert in.nnp out.nnb` (nnabla `converter/README.md:5-6,16-23`; `commands.py:149`) for the NNabla C Runtime (`sony/nnabla-c-runtime`). Inference-only, optionally fixed-point quantized. Not an NNP shape; separate parser needed.

Status: identified   Updated: 2026-12-04
(identified = fingerprint check on the public `lenet_010000.nnp` (87 KB) from `sony/nnabla`: ZIP structure, member list, stored (uncompressed) members and the tiling of member data against the central directory matched the NNP description; first and last 4 KiB only. NNB and `.h5` parameter variants: sources only, nothing confirmed on bytes.)
Blocked: none for `.nnp` with `parameter.protobuf`, `.nntxt`, `.nnb`; `.nnp`/standalone with `parameter.h5` needs pparse-cont: HDF5 (TASK-18.1); human-readable `.nntxt` needs pparse-cont: protobuf-text (TASK-18.2)
Producer(s): NNabla Python (`nnabla.utils.save.save`, `nnabla.utils.nnp_format`), Neural Network Console (Sony GUI, exports `.nnp`), `nnabla_cli convert` (nnabla file format converter, produces `.nnp`/`.nnb`/ONNX/TFLite/C source); `nnp_version.txt` content `0.1` in the sample        Extensions: .nnp, .nntxt, .prototxt (alias), .protobuf and .h5 (members), .nnb        Backlog: TASK-51

Priority note: Phase A: status=identified schema=official netron=yes samples=public blockers=container:HDF5,protobuf-text family=Protobuf graph (+ weights inside or beside) effort=M

## Sources

Access date for all web sources and the local Netron checkout: 2026-12-04. Raw fetches saved under `/tmp/claude-1000/s/807194241304/scratchpad/nnabla-src/` (nnabla `master`, nnabla-c-runtime `master`); line numbers below are of those fetches (`nnabla/` = sony/nnabla repo path, `rt/` = sony/nnabla-c-runtime). Netron checkout at `/tmp/claude-1000/s/807194241304/scratchpad/netron` (commit dd82f5d, MIT).

| Source | Kind | Covers | Notes |
| --- | --- | --- | --- |
| https://github.com/sony/nnabla (raw `src/nbla/proto/nnabla.proto.tmpl`, 323 lines) | official | The full `NNablaProtoBuf` schema as a Mako template; function-parameter messages are generated from `functions.yaml` (`${i + 1001}` field numbers, `nnabla.proto.tmpl:~291-300`) | Apache-2.0 header (`:3-13`). Template, not a plain `.proto`: field numbers of `<Func>Parameter` oneof entries depend on the function list of the producer version |
| https://raw.githubusercontent.com/sony/nnabla/master/python/src/nnabla/utils/nnp_format.py (51 lines) | official | `.nnp` = ZIP; member names `nnp_version.txt`, `*.nntxt`/`*.prototxt`, `*.protobuf`, `*.h5`; extra members ignored (`:17-31`); `nnp_version()` returns `'0.1'`, "Version 0.1: First version" (`:39-48`) | the only version history for NNP |
| `nnabla/python/src/nnabla/utils/get_file_handle.py` | official (code) | writer: `ZipFile(path, 'w')` (`:90`, default `ZIP_STORED`, so members uncompressed), members written in order `nnp_version.txt`, `network.nntxt`, `parameter.<h5|protobuf>` (`:455-457`); reader walks `namelist()` and dispatches by extension, `nnp_version.txt` ignored (`:170-178`); h5 parameter layout: one dataset per parameter key, `attrs['need_grad']`, `attrs['index']` (order) (`:285-313`, saver `:468-473`) | solver-state files (`*_optimizer.h5` / `.protobuf`) can be added as extra members (`:432-451`, unconfirmed detail) |
| `nnabla/python/src/nnabla/utils/save.py`, `load.py` | official (code) | `save(..., extension=".nnp", parameter_format=".h5")` (`save.py:363-364`); `.nnp` saved without inline params (`:493`) | |
| https://nnabla.readthedocs.io/en/latest/format.html (+ `doc/format.rst`) | official | High-level: protobuf internally, params may be HDF5 for performance; `.nntxt`/`.prototxt`, `.protobuf`, `.h5`, `.nnp` = ZIP; "Overall structure" and training sections are empty/TBD | no member list, no NNB |
| https://github.com/sony/nnabla-c-runtime (`doc/FILE_FORMAT.md`, `include/nnablart/network.h` 3545 lines, `VERSION.txt`) | official | NNB design rules and struct definitions (`network.h:39-66`, `:3495-3515`); `NN_BINARY_FORMAT_VERSION (3)`, `MINIMUM (2)`, `NN_API_LEVEL (44)` (`network.h:28-33`); `VERSION.txt`: `NNB_VERSION: 3`, `NNB_MINIMUM_VERSION: 2`, `API_LEVEL: 45` | Apache-2.0 (LICENSE, per repo page); repo archived (end of life 2025-04-03 per README). `FILE_FORMAT.md` gives no byte layout, enum numeric values, or endianness (text states members have fixed size and are referenced by ID) |
| `nnabla/python/src/nnabla/utils/converter/nnablart/nnb.py` (362 lines) | official (writer code, best layout source for NNB) | NNB writer: `struct.pack('IIiIiIiIiIiIII', ...)` network header (`:338-351`), memory index + data area (`:352-358`), 4-byte alignment/alloc (`:48-58`), variable record `IiIBi` (`:235-240`), data types (`:36-44`) | Python `struct` without a prefix uses native order and alignment; endianness is not stated anywhere seen (open question) |
| Netron `source/nnabla.js` (299 lines), `source/nnabla-proto.js` (12407 lines, generated), `source/nnabla-metadata.json` (8013 lines) | third-party reader (MIT) | Reader for `.nntxt` only, with sibling lookup of `nnp_version.txt`, `parameter.protobuf` or `parameter.h5` (`nnabla.js:6-69`); registered `this.register('./nnabla', ['.nntxt'], ['.nnp'])` (`view.js:7329`: `.nnp` as a container whose members are opened); function metadata JSON | **Netron has no NNB reader.** Netron's `nnabla-proto.js` field numbers agree with the upstream template for the fields checked (Parameter 1/20/100/101, NNablaProtoBuf 1/2/10/100/200-600 see below) |
| `ident/extensions.py:510-523` | folklore (pparse seed) | exts `['.nntxt']`, `.nnp` commented out | **Contradicted/incomplete**: `.nnp` is a real, common distribution shape (and should be an extension of record); `.nnb` missing; `.prototxt` is an accepted alias (`get_file_handle.py:49`, `nnp_format.py:24`); `.nnp` is described as "Neural Network Pack" (unconfirmed name; sources say only "ZIP archived file") |

Netron bundled schema: yes (`nnabla-proto.js`, generated from the Apache-2.0 upstream template), Netron-side license MIT.

## Versions

| Format version | Producer versions | Differences from previous | Samples |
| --- | --- | --- | --- |
| NNP `nnp_version.txt` = `0.1` (single version in history, `nnp_format.py:39-48`) | NNabla 1.x (current master `1.38.0.dev1` per `rt/VERSION.txt`) | n/a; schema evolves without bumping this string: new `<Func>Parameter` messages, new Solver/Scheduler params | `lenet_010000.nnp` has `0.1\n` (4 bytes, fingerprint check) |
| `NNablaProtoBuf.version` (field 1, string) | writer sets it if present (not verified); Netron displays it only from `nnp_version.txt` (`nnabla.js:29-33,82`) | unknown | not seen in sample head |
| NNB `version` u32 (first field of `nn_network_t`) | `NN_BINARY_FORMAT_VERSION` 3 (current header `network.h:31`), minimum readable 2 (`:30`); the Python exporter still defaults to 2 (`nnb.py:29`), v3 requires `nnb_version=3` via `--define-version nnb_3` (`commands.py:155-157`) and then "revises buffer size by bytes" (`nnb.py:128-130`) | v3: buffer sizes in bytes rather than data items (`nnb.py:128-130`, unconfirmed semantics) | none public |
| NNB `api_level` u32 (second field) | runtime `NN_API_LEVEL` 44/45 (max 5000, `network.h:32-33`) | "function-level compatibility revision" (`network.h:3508`); older exporters can down-version by omitting tail-appended function args (`nnb.py:~286-296`) | none public |

## Samples

| File | sha256 | Size | Version | Source | License | Produced by (tool + command) |
| --- | --- | --- | --- | --- | --- | --- |
| `lenet_010000.nnp` (local copy only in `/tmp/claude-1000/s/807194241304/scratchpad/nnabla-sample/lenet_010000.nnp`; NOT copied into `PKG/tests`) | `06cf8b4498f8d968cb5738b9fd38d064fe08359b876af763fbf8ee0d33873f3c` | 86886 B | nnp_version `0.1` | https://github.com/sony/nnabla (raw `mnist_nnp/lenet_010000.nnp`, 86886 B in the repo tree) | repo Apache-2.0 | NNabla MNIST LeNet example (network name `runtime`, batch 128); the exact script is not stated |
| `.nntxt` standalone | n/a | n/a | n/a | any `.nnp` member (`unzip`); or `nnabla.utils.save.save('x.nntxt', contents)` (`save.py:373`) | | NNabla Python |
| `.nnb` | none public found (searched sony/nnabla, sony/nnabla-c-runtime, sony/nnabla-examples trees for `.nnb`: none) | | | produce with `nnabla_cli convert in.nnp out.nnb` (needs `pip install nnabla nnabla_converter`, toolchain only) | | NNabla converter |
| Local `PKG/tests/data` or `tests/labs` samples | none (`find` by `*.nnp`, `*.nntxt`, `*.nnb`: no hits) | | | | | |

Neural Network Console exports and the Model Zoo (`nnabla-examples`) provide more `.nnp` files; not downloaded in this pass.

## Schema and family

- Schema: **official** for NNP (`nnabla.proto.tmpl`, Mako template, Apache-2.0, shippable with attribution). Shippable form for pparse: a generated flat `.proto`/descriptor for the **stable core** (NNablaProtoBuf, Network, Variable, Function envelope, Parameter, Shape, Executor, Optimizer, Monitor, Dataset, Solver) plus per-function parameter messages generated from `functions.yaml` (`${i + 1001}` numbering; ~hundreds of functions); Netron's `nnabla-proto.js` already has a flattened version (messages at `nnabla-proto.js:4-3167+`) and is a convenient cross-check. For NNB: **none** (no schema; C struct definitions in `network.h` plus the writer in `nnb.py`, both Apache-2.0, facts only).
- Netron reader: **yes for `.nntxt` (+ `.nnp` as container)**, `source/nnabla.js`; **no for `.nnb`**.
- Family (§4 catalog): NNP = "Protobuf graph (+ weights inside or beside)", copy `lazy/protobuf` (schema-driven, as ONNX) and `lazy/zip` for the `.nnp` wrapper; weights live in a companion member (`parameter.protobuf` as binary protobuf, or `parameter.h5`). NNB = none(C-struct table with index/offset-addressed data area, no magic): nearest in spirit is "Partitioned proprietary container" (`lazy/om`) but with no partition table.

## Identification

- Magic / signature:
  - `.nnp`: ZIP, `PK\x03\x04` at 0 (E4, sample) and EOCD `PK\x05\x06` at the end; member names are the discriminator (`nnp_version.txt`, `*.nntxt`, `parameter.protobuf|h5`). In the sample the first local entry is `nnp_version.txt` with 4 stored bytes `0.1\n` (first 4 KiB, E4). Members are written in the order version, nntxt, parameters (`get_file_handle.py:455-457`; sample matches).
  - `.nntxt`: no magic. Text-protobuf beginning with a `network {` message (sample: `network {\n  name: "runtime"\n  batch_size: 128\n  variable {` at member data start, E4); Netron's match rule is "extension `.nntxt` and top-level tag `network` present" (`nnabla.js:6-15`).
  - `parameter.protobuf`: no magic; binary protobuf of `NNablaProtoBuf`; each `Parameter` should be root field 200 (computed tag bytes `C2 0C`, not seen on bytes). Only the tail of the member was seen (see Inferences); its head is outside the 4 KiB windows.
  - `.nnb`: **no magic** in the writer (`nnb.py:338-358`). Structural check, from the writer (unconfirmed on bytes): file starts with 14 u32 (56 B, `nn_network_t`): `version` in {2,3}, `api_level` plausible (< `NN_API_LEVEL_MAX` 5000), then (size,list_index) pairs for buffers, variables, functions, inputs, outputs, then `num_of_data`, `data_size`; the file size must equal `56 + 4*num_of_data + data_size` (`nnb.py:352-358`). Candidate Rank.STRUCTURE.
- Cheap structural checks (<=4 KiB head, optional tail): for `.nnp`, use the existing zip parser and the central directory in the tail; for `.nnb`, the size equation above plus `version` in {2,3}.
- Distinguish from: other ZIP-based model packs (PyTorch zip: `data.pkl`; MLNet `.zip`; Keras `.keras`): by member names. `.nntxt` vs other text-protobuf (`.prototxt` Caffe `layer {`, ONNX `ir_version:`): top-level `network {` + `executor {`/`optimizer {` blocks. `.nnb` vs random binary: only the size equation (no magic). A standalone `parameter.h5` is an ordinary HDF5 with datasets and `need_grad`/`index` attrs; Netron explicitly stops the `.nntxt` reader from taking `hdf5.parameter.h5`/`keras.h5` (`nnabla.js:73-75`).
- Probe design: `.nnp`: Rank.STRUCTURE (zip member names) or claim by `.nnp` (Rank.EXTENSION fallback); `.nntxt`: Rank.EXTENSION + weak signal first non-space token `network`; `.nnb`: Rank.STRUCTURE (size equation + version), weak signals: `.nnb` extension, version in {2,3}.

## File map

Not covered in breadth pass for NNB or the protobuf members. `.nnp` outer map (sample, tail and head windows only; offsets from local-header and central-directory arithmetic, E4):

| Offset | Length | Name | Type/Encoding | Evidence | Parsed? |
| --- | --- | --- | --- | --- | --- |
| 0x0000 | 30+15 | local header `nnp_version.txt` | zip, method 0 (stored) | E4 | zip parser (existing) |
| 0x002d | 4 | data of `nnp_version.txt` | text `0.1\n` | E4 | |
| 0x0031 | 30+13 | local header `network.nntxt` | zip, stored | E4 | |
| 0x005c | 5517 (0x158d) | data of `network.nntxt` | embedded: protobuf-text | E4 | needs TASK-18.2 |
| 0x15e9 | 30+18 | local header `parameter.protobuf` | zip, stored | E4 | |
| 0x1619 | 81023 (0x13c7f) | data of `parameter.protobuf` | embedded: protobuf-binary | E4 | lazy/protobuf |
| 0x15298 | 0xb8 | central directory (3 entries) | zip | E4 | |
| 0x15350 | 22 | EOCD (3 entries) | zip | E4 | |

(0x1619+0x13c7f = 0x15298; 0x15298+0xb8+22 = 0x15366 = 86886 = file size.)

## Structures

Only what sources state (unconfirmed on bytes unless marked).

NNP root message `NNablaProtoBuf` (`nnabla.proto.tmpl:38-49`, Netron `nnabla-proto.js:146-243`, field numbers agree): `version` string=1, `global_config`=2, `training_config`=10, repeated `network`=100, `parameter`=200, `dataset`=300, `optimizer`=400, `monitor`=500, `executor`=600. Other messages: `Network{name=1, batch_size=10, repeat_info=11, variable=100, function=200}`; `Variable{name=1, type=2 ("Buffer"|"Parameter" strings), repeat_id=3, shape=20, initializer=100}`; `Function{name=1, type=2, repeat_id=3, context=10, input=20 (variable names), output=30, oneof <func>_param=1001+index, repeat_param=100, recurrent_param=101}`; `Parameter{variable_name=1, shape=20, data=100 (repeated float, packed), need_grad=101}` (`nnabla.proto.tmpl:105-110`; Netron `nnabla-proto.js:674-700`); `Shape{dim=1 repeated int64 packed}` (`:24-26`); `Executor{name=1, network_name=10, num_evaluations=20, need_back_propagation=30, data_variable=50, generator_variable=60, loss_variable=70, output_variable=80, parameter_variable=90}` (`:266-283`).

NNB structures (`network.h`, `nnb.py`; all u32/i32; byte order of the file not stated): `nn_list_t {u32 size; i32 list}` (`network.h:39-46`), where `list` is an index into the memory index table, not a byte offset; `nn_network_t {u32 version; u32 api_level; nn_list_t buffers, variables, functions, inputs, outputs; nn_memory_t {u32 num_of_data; u32 data_size}}` (`network.h:3495-3515`; the 14-u32 pack at `nnb.py:338-351` matches); after it comes the memory index table of `num_of_data` u32 start offsets (relative to the data area, each item padded to 4 B, `nnb.py:48-58,352-354`), then `data_size` bytes of data. `nn_variable_t {u32 id; nn_list_t shape; data_type:4 bits; fp_pos:4 bits; i32 data_index}` (`network.h:58-66`; written with native-aligned `IiIBi`, `nnb.py:235`: 20 bytes with padding after the byte field, unconfirmed); `data_index < 0` means a runtime buffer index `-(idx+1)` (`network.h:63-65`, `nnb.py:~224`), otherwise an index into the memory table. `nn_function_t {u16 type; u16 impl; nn_list_t inputs; nn_list_t outputs; function-specific args...}` (`network.h:3485-3489` pattern; `nnb.py:255-276`). Function `type` IDs are fixed forever ("existing IDs are not reused", `FILE_FORMAT.md`) with the enum in `network.h` (e.g. `NN_FUNCTION_AFFINE = 0`, `NN_END_OF_FUNCTION = 65535`, `:362`).

## Tensors

- NNP: tensor metadata and data are both in the `Parameter` message: `variable_name` (key), `shape.dim` (int64), `data` (repeated float32, packed field 100), `need_grad`. Names are `/`-separated paths like `Affine/affine/W` (convention, unconfirmed). Variable (activation/buffer) shapes are in `Network.variable.shape` with `-1` for the batch dimension (sample head: `dim: -1, dim: 1, dim: 28, dim: 28`).
- `parameter.h5`: dtype per HDF5 dataset (`ds.dtype`, `get_file_handle.py:303`), shape from the dataset; Netron assumes float32 (`nnabla.js:55`). Order is in attr `index` (`:295`).
- Data location/dtype for decision-2: NNP parameters are always float32 in `.protobuf`; HDF5 may carry other dtypes (unconfirmed); NNB dtypes `FLOAT`(32-bit), `INT16`, `INT8` (fixed point with `fp_pos` fractional-bit position, `scale = 1 << fp_pos`, `nnb.py:197-203`, `fp_pos_max` 15/7), `SIGN` (1-bit binary packed with `np.packbits`, 8-element groups reversed, `nnb.py:185-190`, `network.h:50-53`). Quantized NNB needs a fixed-point and a 1-bit packed dtype in the registry.
- Packed byte length: NNB `FLOAT` 4*n, `INT16` 2*n, `INT8` n, `SIGN` ceil(n/8), each padded to 4 B in the memory area (`nnb.py:55-58`).

## Graph

- NNP: a `Network` = flat list of `Variable` + ordered `Function`s whose `input`/`output` are variable *names* (edges by name, `nnabla.proto.tmpl:64-103,291-`; Netron builds values by name, `nnabla.js:112-131`). Op attributes are in the oneof `<func>_param` message (Netron picks the field whose key ends in `_param`, `nnabla.js:132-141`). Graph entry points are not the networks themselves but the **executors / optimizers / monitors**, which pick a network and name its data/output/loss variables; Netron emits one Graph per executor, optimizer and monitor (`nnabla.js:92-107`), so the same network can appear several times. Loops: `RepeatInfo` + `repeat_id` on variables/functions and the `RepeatParameter`/`RecurrentParameter` messages (`nnabla.proto.tmpl:76-89`) encode repeat/recurrent structure; whether `RepeatStart/RepeatEnd` function pairs are used is unconfirmed. No subgraphs by reference.
- Parameters link to variables by name (variable `type == "Parameter"` and a `Parameter.variable_name` equal to the variable name, `nnabla.js:80-91`).
- NNB: `functions` list (type id, impl id, input/output variable-id lists, per-function packed args), `variables` list, `inputs`/`outputs` as variable-id lists (`nnb.py:100-125`). The graph is a single flat DAG in execution order, no control flow, no names: Graph view needs op-id to name from the `network.h` function enum.

## Provenance metadata

`nnp_version.txt` (format version only); `NNablaProtoBuf.version` string; per-function `context` (backend/array class, e.g. `cpu:float`, unconfirmed) and `global_config.default_context`; dataset `uri`/`cache_dir` paths (can embed training data paths). NNB: `version`, `api_level` only; no producer string.

## Companion files and dependencies

- `.nntxt` alone has the graph but only weights if inline; Netron looks for sibling files `nnp_version.txt`, `parameter.protobuf`, `parameter.h5` in the same directory/archive (`nnabla.js:24-27`); in an `.nnp` they are members.
- Containers without a pparse parser: **HDF5** (`parameter.h5`, TASK-18.1) and **protobuf-text** (`.nntxt`, TASK-18.2). ZIP (incl. zip64) and binary protobuf already exist (`lazy/zip`, `lazy/protobuf`).
- Optimizer solver-state members (`*_optimizer.h5`/`.protobuf`) and dataset caches may travel beside an `.nnp` (unconfirmed).

## Schemas

Not covered in breadth pass (nothing shipped). Plan: generate from `nnabla.proto.tmpl` + `functions.yaml` at a pinned upstream tag; do not import nnabla at runtime.

## Inferences

| Claim | Evidence | Counter-evidence checked |
| --- | --- | --- |
| `lenet_010000.nnp` is a ZIP with exactly 3 stored members: `nnp_version.txt` (4 B `0.1\n`), `network.nntxt` (5517 B), `parameter.protobuf` (81023 B) | E4: local header sizes (head window for first two, central directory in the tail window for the third) tile 0x0..0x15298; CD offset + CD size + 22 = file size 86886; EOCD says 3 entries (tail 4 KiB) | method field 0 for all three (stored), flag bits 0 (no data descriptors) |
| `parameter.protobuf` is binary protobuf of `Parameter` messages with the upstream field numbers 100 (packed float) and 101 (bool) | E3: last 48 bytes before the central directory decode as `Shape{dim:[10]}` (`03 0a 01 0a`), tag `A2 06` = field 100 len-delimited with length 0x28 = 40 = 10 floats x 4 B (count equals shape), then `A8 06 01` = field 101 varint 1 (`need_grad = true`), ending exactly at member end 0x15298 | Only the final record seen; the root framing of preceding records (field 200 tags) not checked; Netron field numbers (`nnabla-proto.js:674-700`) agree |
| `network.nntxt` is protobuf text starting with `network { name: "runtime" batch_size: 128 variable {...` | E4: direct read of the first 4 KiB | n/a |
| `.nnp` is distinct from `.nnb`: the latter is not zip/protobuf | E3 (sources): `nnb.py:338-358` writes raw structs | no sample |

## Open questions / next session

- NNB: byte order of real files (native vs. little-endian), struct padding of `nn_variable_t` (20 vs 17 B), whether the memory index entries are offsets from the data area start, exact `data_index` negative convention, `fp_pos` bit order in the bitfield (writer: `fp_pos << 4 | type`), v3 buffer size semantics; need a real `.nnb` (generate with `nnabla_cli convert`; or hand-build with the writer logic) to fingerprint. The numeric values of `nn_function_type_t` and per-function arg layouts are in `network.h` (3545 lines, only partly read, first 100 KB of the fetch) and the generated exporter tables (`functions.yaml`, `csrc.py`, `resolver.py`); decide whether to read function args or leave them as opaque regions.
- NNP: whether `NNablaProtoBuf.version` is set by the writer; how Neural Network Console `.nnp` differs from the Python `save()` output (extra members, `.prototxt` naming); compression method in console-produced zips (the sample is stored).
- HDF5 parameter file: dtype variety and exact group/dataset naming; whether `index`/`need_grad` attrs always exist (`get_file_handle.py:295,302`).
- Function parameter oneof numbering depends on the producer's `functions.yaml`: to parse older/newer files, pin the schema per nnabla release; check that unknown oneof fields degrade gracefully (opaque).
- Sibling or related formats with no task here: ONNX/TFLite exports from `nnabla_cli convert` (existing formats); the NNabla "NNC project" files (`.sdcproj`, Neural Network Console; not examined, not a model format in these sources).
- `.nnp` "Neural Network Pack" expansion is a pparse-seed note, not found in sources.

## Test vectors

`lenet_010000.nnp` (86886 B): zip entries 3; `network.nntxt` data at 0x5c length 5517; `parameter.protobuf` data at 0x1619 length 81023; tensor/op counts not computed (member bodies not read beyond the 4 KiB windows); coverage not applicable (no parser yet).
