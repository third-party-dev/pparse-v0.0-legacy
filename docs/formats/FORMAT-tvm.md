# FORMAT: tvm

Resolution: "tvm" = Apache TVM artifacts. It is **not one file format** but a family of four different artifacts that share a project name:
1. **Graph-executor graph JSON** (`.json`, e.g. `mod.json`, `deploy_graph.json`): a "nnvm-style" DAG, nodes with `op` = `null` | `tvm_op`. Text, JSON.
2. **Params blob** (`.params`, e.g. `mod.params`, `deploy_param.params`): a dmlc-stream binary list of named NDArrays. Magic `B7 9C 04 05 4F 8D E5 F7` at 0. This is the only TVM-specific binary with a stable, small layout; it is the same in every TVM version we looked at (Relay era and current main).
3. **Compiled runtime module** (`.so` / `.dylib` / `.dll` / `.tar` of object files / `.o`): a native shared library with the kernels; imported device modules (CUDA, OpenCL, metadata, ...) are serialised into a `__tvm_dev_mblob` symbol blob (v0.18.0 source). Generic ELF/Mach-O/PE container around a TVM-specific blob.
4. **Relax VM executable** (current TVM main; Relay/graph executor removed in v0.20.0): binary bytecode file with its own magic `0xD225DE2F4214151D/E`, plus MLC-style `tensor-cache.json` + shard `.bin` weights.
The task text (".json, .params") and ident/extensions.py (l.818-830: exts `.json`, `.params`; note "`.so` / compiled runtime modules + relay IR") are right but incomplete: `.json` is far too generic to claim by extension, `.params` is also used by MXNet (see FORMAT-mxnet.md, magic `0x112`, different) and the notes miss the Relax VM executable and the tensor-cache layout. Also, ident/extensions.py says "relay IR": **Relay itself was deleted from TVM in v0.20.0** (GitHub contents API: `src/relay` is 200 at v0.19.0, 404 at v0.20.0; `src/runtime/graph_executor` 404 at v0.20.0 and main; fetched 2026-12-04); the artifacts above are still produced by <= v0.19 and persist in the wild.

Status: researched   Updated: 2026-12-04
Blocked: none for tiers 1-2 (JSON parser `lazy/json` exists; params is a new hand-written sequential reader). Tier 3 needs a new container `pparse-cont: ELF` (also Mach-O/PE for other OS builds). `.tar` is covered by `lazy/tar`.
Producer(s): TVM `relay.build` / `tvmc compile` / `export_library` (<= v0.19), `relax.build` + `VMExecutable.export_library` (>= v0.18), MLC-LLM (tensor-cache)        Extensions: .json, .params, .so, .tar, .o (+ `.dylib`/`.dll`)        Backlog: TASK-67

Priority note: Phase A: status=researched schema=none netron=yes samples=none blockers=container:ELF family=none(sequential binary NDArray list + JSON graph companion; compiled module in native library) effort=M

## Sources
Access date for all web sources and the local Netron checkout: 2026-12-04. Netron = local checkout at commit dd82f5d. TVM line numbers are from raw files at tag `v0.18.0` (Relay era) unless marked `main` (fetched 2026-12-04, main last pushed 2026-12-02). All TVM sources are Apache-2.0 (GitHub API `license.spdx_id: Apache-2.0`); we record facts only.

| Source | Kind | Covers | Notes |
| --- | --- | --- | --- |
| Netron `source/tvm.js` (387 l.) | RE reader | json match: `.json` with `nodes`, `arg_nodes`, `heads` arrays and every node `op` in {`null`, `tvm_op`} (l.9-14); params signature bytes `B7 9C 04 05 4F 8D E5 F7` (l.17-20); `loadParams` (l.286-306); NDArray record reader (l.308-331); companion lookup `.json` <-> `.params` by name (l.35, 46); graph build incl. initializers from params (l.72-186) | MIT (Lutz Roeder). Gaps: reads `size` bytes without checking `size == prod(shape)*bytes`; ignores `attrs` (dltype/shape/storage_id) except input/output signatures that are never populated (`inputs = {}`, `outputs = {}`, l.108-109); no compiled module, no VM executable. `source/tvm-metadata.json` is referenced (l.29) but is **missing from this checkout** (`ls source | grep tvm` -> only `tvm.js`). `source/mxnet.js:13,175-177` explicitly rejects JSON containing `tvm_op` so TVM graphs are not mistaken for MXNet. |
| https://raw.githubusercontent.com/apache/tvm/v0.18.0/include/tvm/runtime/ndarray.h | official source | `kTVMNDArrayMagic = 0xDD5E40F096B4A13F` (l.451), `SaveDLTensor` (l.453-487) and `NDArray::Load` (l.500-530): record layout | Apache-2.0 |
| https://raw.githubusercontent.com/apache/tvm/v0.18.0/src/runtime/file_utils.cc | official source | `LoadParams` (l.188-208), `SaveParams` (l.210-229): list layout; `runtime.SaveParams*` / `LoadParams*` globals (l.239-262) | Apache-2.0 |
| https://raw.githubusercontent.com/apache/tvm/v0.18.0/src/runtime/file_utils.h | official source | `kTVMNDArrayListMagic = 0xF7E58D4F05049CB7` (l.107) | Apache-2.0 |
| https://raw.githubusercontent.com/apache/tvm/main/src/runtime/vm/params.cc | official source (main) | same list layout in the Relax era (renamed `kTVMTensorListMagic`, same value 0xF7E58D4F05049CB7, l.42; `LoadParams` l.85-106, `SaveParams` l.108-134); the per-array `LoadTensor`/`SaveTensor` bodies are in the tvm-ffi submodule (not fetched) | Apache-2.0. Confirms the params blob did not change when NDArray became `ffi::Tensor`; per-record layout on main is unconfirmed (assumed same, check on a main-built sample). |
| https://raw.githubusercontent.com/apache/tvm/v0.18.0/src/runtime/graph_executor/graph_executor.h | official source | graph JSON loader: node keys `op`, `name`, `inputs`, `attr`/`attrs`, `control_deps` (l.296-307); `attrs` of a `tvm_op` node must contain `func_name`, `num_inputs`, `num_outputs`, `flatten_data` (all four required, l.272-284, bitmask check); graph keys `nodes`, `arg_nodes`, `node_row_ptr`, `heads`, `attrs` all required, `metadata` stops the loader (l.400-416); graph `attrs` keys `dltype` (list_str), `storage_id` (list_int), `shape` (list_shape), `device_index` (list_int) (l.329-375) | Apache-2.0 |
| https://raw.githubusercontent.com/apache/tvm/v0.18.0/src/runtime/graph_executor/graph_executor.cc | official source | op types accepted: `null` (skipped) and `tvm_op` only (l.522, 532); special funcs `__nop`, `__copy` (l.606-608); params loader inside the executor (l.329 checks list magic) | Apache-2.0 |
| https://raw.githubusercontent.com/apache/tvm/v0.18.0/src/runtime/library_module.cc | official source | `CreateModuleFromLibrary` looks up symbol `__tvm_dev_mblob` (l.208-214); `ProcessModuleBlob` (l.137-193): u64le `nbytes`, then dmlc stream: u64 module count, per module `string tkey` (`_lib` placeholder = the DSO itself; `_import_tree` = two u64 vectors `row_ptr` and `child_indices`; any other tkey = `LoadModuleFromBinary(tkey, stream)`); root module is index 0 | Apache-2.0 |
| https://raw.githubusercontent.com/apache/tvm/v0.18.0/include/tvm/runtime/module.h | official source | `tvm_dev_mblob = "__tvm_dev_mblob"` (l.288) | Apache-2.0 |
| https://raw.githubusercontent.com/apache/tvm/v0.18.0/python/tvm/runtime/module.py | official source | `export_library`: `.tar` target uses `_tar.tar`, otherwise `cc.create_shared` (l.580-586); import blob packed into `<prefix>devc.<fmt>` (l.600-614); `.o`/`.tar` re-linked on load (l.685-701) | Apache-2.0 |
| https://raw.githubusercontent.com/apache/tvm/v0.18.0/python/tvm/driver/tvmc/model.py | official source | tvmc package layouts: `.tar` containing `mod.so` or `mod.tar` (classic) or `lib.tar` (VM), `mod.json`, `mod.params`, optional `metadata.json`; or Model Library Format (`executor-config/graph/<name>.graph`) (l.253-254, 386-452) | Apache-2.0 |
| https://raw.githubusercontent.com/apache/tvm/main/src/runtime/vm/executable.cc | official source (main) | Relax VM executable: `kTVMVMBytecodeMagic = 0xD225DE2F4214151D`, `...E` = V2 (l.43-44); header = u64 magic + `string` version, `VM_VERSION "0.14"` (l.163-179; `include/tvm/runtime/vm/executable.h:43`); sections in order: global, (V2 only) memory-scope, constant, code (l.215-232); constants typed by tvm-ffi type index: Tensor, Shape, Str, Int, Float, DataType (l.287-306, 355-373) | Apache-2.0. Strings are dmlc-style length-prefixed; exact widths not verified. |
| https://raw.githubusercontent.com/apache/tvm/main/src/runtime/vm/tensor_cache_support.cc | official source (main) | `tensor-cache.json` (l.114) with `records` (file shards: `dataPath`, `format`, `nbytes`, inner `records` with `name`, `shape`, `dtype`, `format`, `nbytes`, `byteOffset`, l.58-93); older name was `ndarray-cache.json` (unconfirmed for this tag) | Apache-2.0. MLC-LLM weights layout; JSON + raw shard `.bin`, closer to "Companion-file sets". |
| https://raw.githubusercontent.com/dmlc/dlpack/main/include/dlpack/dlpack.h | official header | `DLDataType {u8 code, u8 bits, u16 lanes}` (struct near l.217-227); type codes kDLInt=0, UInt=1, Float=2, OpaqueHandle=3, Bfloat=4, Complex=5, Bool=6, Float8 variants 7-14, Float6 15-16, Float4 17, Bcomplex 18 (enum l.149-187, newest header; older TVM params blobs only use the early codes); device enum kDLCPU=1, kDLCUDA=2, kDLCUDAHost=3, kDLOpenCL=4, kDLVulkan=7, kDLMetal=8, kDLVPI=9, kDLROCM=10, kDLExtDev=12, kDLWebGPU=15, kDLHexagon=16 | Apache-2.0 |
| https://tvm.apache.org/ , https://github.com/apache/tvm | official | project (already in ident/extensions.py) | |
| https://api.github.com/repos/apache/tvm/releases | official | release dates: v0.19.0 2025-01-24, v0.20.0 2025-04-19, v0.21.0 2025-07-17, v0.27.0 2026-09-25 | |

## Versions
| Format version | Producer versions | Differences from previous | Samples |
| --- | --- | --- | --- |
| Graph JSON "graph executor" | TVM up to v0.19 (Relay `relay.build`, tvmc) | five top-level keys `nodes`, `arg_nodes`, `node_row_ptr`, `heads`, `attrs` (+ optional `metadata`), see graph_executor.h l.400-416. No explicit version field in the loader (a `version` key would hit "key is not supported"; unconfirmed that none is written, see Open questions) | none |
| Params blob list (magic B79C...F7) | all versions (up to main, as `kTVMTensorListMagic`) | unchanged across Relay -> Relax; no version field | none |
| NDArray record (magic 3FA1B496F0405EDD) | all up to v0.18.0 verified; main unconfirmed | none known | none |
| Relax VM executable V1/V2 | magic `...1D` V1, `...1E` V2 (adds memory-scope section); `VM_VERSION "0.14"` string must match exactly | main only; first version where V2 appeared not checked | none |
| tensor-cache.json | MLC / TVM main | JSON + raw shards | none |
| `__tvm_dev_mblob` | <= v0.18.0 verified | on main the symbol/loader lives in tvm-ffi (not checked) | none |

## Samples
No local samples (searched PKG/tests by name for `*.params`, `*tvm*`, `*relay*`: none; tests/data/*.json are unrelated). One WebSearch for public deploy_*.json/.params/.so sets found tutorials only, no downloadable tiny sample (2026-12-04). Fingerprint check not done. To produce small ones: with TVM <= v0.19 installed (`pip install apache-tvm`, unconfirmed wheel availability for current Pythons): `tvm.runtime.save_param_dict({"w": tvm.nd.array(np.ones((2,3),"float32"))})` for a params blob; `relay.build(mod, target="llvm")` then `lib.export_library("m.so")`, `lib.get_graph_json()`, `lib.get_params()` for the trio; `tvmc compile --target llvm model.onnx -o m.tar` for a tar (tvmc model.py l.253-254). Hand-writing a params blob from the layout below is also trivial (no TVM needed).

| File | sha256 | Size | Version | Source | License | Produced by |
| --- | --- | --- | --- | --- | --- | --- |
| none yet | | | | | | |

## Schema and family
- Schema: **none**. Graph JSON is dmlc `JSONReader` hand-written (field list in Sources); params/VM executable are C++ stream code only. Nothing to ship; hand-written layout.
- Netron reader: yes (`source/tvm.js`; `tvm-metadata.json` missing from the checkout).
- Family (SKILL §4): none fits cleanly. Graph JSON + params pair = "Companion-file sets" (scanner `Claim`, `lib/identify.py`; Netron pairs by replacing the extension, tvm.js:35,46) with `lazy/json` for the graph; the params blob is a sequential un-indexed binary stream (same shape as MXNet `.params`, see FORMAT-mxnet.md, which is the closest sibling and also the template: one reader style, hand-written, `lazy/om` as the closest versioned-record parser); the tvmc `.tar` = "Compressed/archived wrapper" (`lazy/tar`); the `.so` = native library (needs ELF container) plus an embedded TVM blob.

## Identification
- Params blob: bytes `B7 9C 04 05 4F 8D E5 F7` at 0 = u64le `0xF7E58D4F05049CB7` (file_utils.h:107; Netron tvm.js:17). Then u64 reserved at 8 (file_utils.cc:218-220; tvm.js:294). (E5 from two sources, no sample yet, so E0 on bytes.) Name collision check: MXNet `.params` begins `12 01 00 00 00 00 00 00` (FORMAT-mxnet.md), PaddleLite/others not checked.
- Cheap structural checks (<=4 KiB head, unconfirmed on a sample): u64 `name_count` at 16 followed by `name_count` x (u64 len + bytes) (dmlc `vector<string>`, file_utils.cc:218-224; tvm.js:295, 364-376), then u64 `array_count` which must equal `name_count` (file_utils.cc:196-198; tvm.js:296-299), then records. Each record starts `3F A1 B4 96 F0 40 5E DD` (= u64le 0xDD5E40F096B4A13F, ndarray.h:451) + u64 reserved + {i32 device_type, i32 device_id} + i32 ndim + {u8 code, u8 bits, u16 lanes} + ndim x i64 shape + i64 data_byte_size + data (ndarray.h:453-487; Netron reads dims as u64, tvm.js:327, device as 2 x u32, l.316-319; sign/width of ndim and the device fields is by the C++ types `int`/`Device`, so i32). `data_byte_size == prod(shape) * ((bits+7)/8)` (ndarray.h:459-468, 520-525; lanes not multiplied in that formula, unconfirmed whether lanes>1 occurs). Tail check: file ends with the last array's data (no trailer in SaveParams, file_utils.cc:211-232). No alignment padding in the layout read.
- Graph JSON: top-level object with arrays `nodes`, `arg_nodes`, `heads`; every node has `op` in {`null`,`tvm_op`}; `tvm_op` nodes have `attrs` with `func_name`, `num_inputs`, `num_outputs`, `flatten_data` as strings (graph_executor.h:272-284; Netron tvm.js:11-12). Presence of `node_row_ptr` and `attrs.dltype` separates it from MXNet symbol JSON (which has no `tvm_op`; mxnet.js:13).
- Compiled module `.so`: ELF `7F 45 4C 46` (Mach-O/PE on other OS); TVM-specific proof is the dynamic symbol `__tvm_dev_mblob` (module.h:288), plus `TVMGetFuncPtr`-style exported symbols (not verified). `.tar` from export_library is a tar of object files (`lib0.o`, `devc.o`, ... names unverified).
- Relax VM executable: u64le `0xD225DE2F4214151D` (V1) or `...1E` (V2) at 0, then a string `"0.14"` (executable.cc:43-44, 163-179).
- Distinguish from: MXNet params (magic `12 01 ..`), MXNet symbol JSON (no `tvm_op`), generic JSON, ONNX/TorchScript `.so`-free formats. For `.so` do not claim on extension alone.
- Probe design: Rank.MAGIC for params (8-byte magic), Rank.MAGIC for VM executable; Rank.STRUCTURE for graph JSON (keys + `tvm_op`), never Rank.EXTENSION for `.json`; `.so` only via ELF symbol lookup (needs container parser). Weak signals: companion `.json`/`.params` with same stem, `mod.*` / `deploy_*` names.

## File map
not covered in breadth pass (layouts above are from sources, unconfirmed).

## Structures
Params blob, all little-endian (dmlc stream on LE hosts, ndarray.h:471-487 byte-swaps only on BE hosts), unconfirmed on a sample:
- header: u64 magic `0xF7E58D4F05049CB7`, u64 reserved(0), `vector<string>` names (u64 count; each u64 len + bytes), u64 array_count, then array_count records. (file_utils.cc:188-229)
- record: u64 magic `0xDD5E40F096B4A13F`, u64 reserved, i32 device_type (always kDLCPU=1 on save, ndarray.h:467; loader rejects non-CPU, l.513), i32 device_id, i32 ndim, DLDataType {u8 code, u8 bits, u16 lanes}, i64 x ndim shape, i64 data_byte_size, raw data. (ndarray.h:453-487, 500-530)
Graph JSON node/graph fields: see Sources (graph_executor.h).

## Tensors
- Metadata (name, dtype code/bits/lanes, shape) and data are inline in the params blob, sequential (no offset table: tensor i's offset requires walking records 0..i-1; offset+length can be computed per record without reading data: `data_byte_size` is explicit, so skipping is cheap).
- Data: raw row-major, native (little endian) layout, no alignment padding, byte length `data_byte_size` = `prod(shape) * ceil(bits/8)` (ndarray.h:459-468). Sub-byte types (int4, bool 1-bit, Float4/6) are stored one element per `ceil(bits/8)` bytes by this formula (unconfirmed for packed weights; TVM packs int4 in the *graph*, not in the blob; unverified).
- Names: keys are the graph's `arg_nodes` names (`p0`, `p1`, ... in Relay builds, or original parameter names); the JSON `arg_nodes` entries of param tensors have no value in the JSON, they are matched to the blob by `name` (Netron tvm.js:131-141). Sorted order is not guaranteed (Map iteration order).
- dtype mapping to registry (decision-2): code 0 -> signed int I{bits}; 1 -> unsigned U{bits}; 2 -> F{bits}; 4 -> BF16; 6 -> bool; 7-14 float8 variants; 15-17 float6/4; 5/18 complex; 3 = opaque handle (not tensor data); lanes>1 = vector type (needs registry decision). Graph `attrs.dltype` carries dtype as strings (`float32`, `int8`, ...; list_str, graph_executor.h:329-337).
- Also in tensor-cache layouts (MLC): dtype/shape/byteOffset/nbytes per record in JSON, data in shard `.bin` files (main, tensor_cache_support.cc:58-93); `format` values (e.g. raw vs f32-to-bf16) not enumerated here.

## Graph
- Graph JSON (graph executor): `nodes[]` each {`op`: `null` (input or parameter) | `tvm_op`, `name`, `inputs`: [[node_id, output_index(, version)], ...] (2 or 3 elements; `version` optional and defaults to 0, graph_executor.h:231-248; Netron reads first two, tvm.js:97, 115), `attrs`}. `arg_nodes`: indices of `null` nodes (inputs and params). `heads`: [[node_id, index(, version)], ...] graph outputs. `node_row_ptr`: prefix sums of output counts per node, used to index the per-entry `attrs.dltype/shape/storage_id/device_index` arrays (graph_executor.h:329-375; semantics of `node_row_ptr` is from the loader and unconfirmed here). `tvm_op` `func_name` names a packed function in the compiled module (`module_.GetFunction(func_name)`, graph_executor.cc:622); `__nop`/`__copy` are built-ins. Fused kernels, so op granularity is "fused primitive function", not framework op. No subgraphs, no control flow in this JSON (control flow lives in the VM/Relay VM executable).
- Relax VM executable: global function table, constants (tensors, shapes, strings, ints, floats, dtypes), bytecode instruction stream (executable.cc l.215-232; opcode set not read). Graph shape = register-based VM program, not a DAG; control flow = `If`, calls (executable.cc l.150-154 shows `Opcode::If`).
- Relay IR text/JSON (`tvm.ir.save_json`, `.relay`/`.txt`): not read; Relay is removed from main.

## Provenance metadata
Graph JSON optional top-level `metadata` key (loader breaks at it, graph_executor.h:412; contents not read). tvmc packages carry `metadata.json` (model_library_format) with fields not read (tvmc model.py:389-394). The `.so` dynamic symbol table and embedded mblob carry module keys (`tkey`) and, for LLVM, a target triple (not read).

## Companion files and dependencies
- `.json` <-> `.params` pair, found by swapping the extension (Netron tvm.js:35, 46); in tvmc `.tar` as `mod.json` + `mod.params` + `mod.so`/`mod.tar` (tvmc model.py:253-254, 424-452).
- Containers without a pparse parser: ELF (and Mach-O/PE) for `.so`/`.dylib`/`.dll` -> task `pparse-cont: ELF` (see Backlog note); `tar` exists (`lazy/tar`); JSON exists (`lazy/json`).
- Embedded: device modules inside `__tvm_dev_mblob` (CUDA PTX/cubin, OpenCL source, Vulkan SPIR-V, metadata): `embedded:<format>` regions, formats keyed by `tkey` (not enumerated).

## Schemas
none (no schema to ship).

## Inferences
None yet: nothing was confirmed on bytes (no sample). Next: build a tiny params blob and graph by hand or with TVM <= v0.19, and run the fingerprint checks above.

## Open questions / next session
- Obtain or generate a sample trio (see Samples); confirm the params record layout on bytes (esp. i32 widths of device/ndim, `data_byte_size` vs lanes, padding) and on a TVM main-built blob (per-record `SaveTensor` is in the tvm-ffi submodule, not read).
- Does the graph JSON written by `GraphExecutorCodegen` include a version or `metadata`? (loader tolerates `metadata`, graph_executor.h:412; writer not read.)
- `__tvm_dev_mblob` on main (tvm-ffi era) and the `.tar` object names (`lib0.o`, `devc.o`), `tkey` list per backend, how `nbytes` is encoded (little endian u64, library_module.cc:142-145).
- Relax VM executable: field widths, string encoding, section layouts, opcode table; `VMExecutable.export_library` embedding in `.so` vs the standalone `.ro`/bytecode file (extension not determined).
- Model Library Format (`mlf`) tar: layout (`metadata.json`, `codegen/host/...`, `parameters/*.params`) not read.
- MLC `tensor-cache.json` older name `ndarray-cache.json` and the `format` enum.
- Siblings with no task (not created): MindIR, IREE, TOSA, MXNet (TASK-49, FORMAT-mxnet.md shares the NDArray-list concept and the nnvm JSON ancestry).
- Friction notes (Phase A report): decision-1: `.so` is mostly opaque code regions around a small blob (ELF section/segment map needed for coverage); decision-2: dtype is `{code,bits,lanes}` with lanes>1 and sub-byte widths; decision-3: graph executor JSON is a flat DAG of fused `tvm_op` kernels (no subgraphs), Relax VM is a bytecode program (control flow).

## Test vectors
none (no sample).
