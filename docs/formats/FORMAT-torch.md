# FORMAT: torch

Resolution: "torch" in `ident/extensions.py:791-805` (exts `.t7`, `.net`) is the legacy **Lua Torch7** object serialization (`torch.save` / `torch.load`, class `torch.File`), NOT PyTorch. Evidence: Netron has a separate `source/torch.js` that reads "Torch v7" (`torch.js:34`, registered for `.t7`/`.net` at `view.js:7288`) and a fingerprint check of two public Torch7 files (below) matched the Torch7 serializer. PyTorch (zip of pickles, `.pt`/`.pth`/`.bin`) is TASK-80 / ident key `pytorch` and is a different format. This task is NOT a duplicate of TASK-80, but the two overlap in two places: (a) `ident/extensions.py:643` also lists `.t7` under `pytorch` (inherited from Netron's `pytorch` registration, `view.js:7280`; Netron's `pytorch.js` has no `.t7`/Lua handling, grep found none), so the extension `.t7` alone must route to the Lua-serialization probe first; (b) the `torch` entry's notes (`extensions.py:802`, "Serialization format: .pt / .pth (TorchScript or state_dict)") and links (pytorch.org) are copy-paste from PyTorch and are wrong for this format; the `# TODO: Torch separate from PyTorch?!` at `extensions.py:791` is answered: yes, separate. Maintainer is not "Meta / PyTorch community": Torch7 is `torch/torch7` (Collobert, Kavukcuoglu, Farabet et al., `COPYRIGHT.txt`), declared "not in active development".

Status: identified   Updated: 2026-12-04
(identified = first/last 4 KiB range-read of 3 public samples (ASCII x2, binary x1) matched the grammar derived from the Torch7 source; nothing else confirmed on bytes)
Blocked: none
Producer(s): Torch7 `torch.save(filename, obj [, 'binary'|'ascii'])` (Lua/LuaJIT) with packages nn, cunn/cudnn/cutorch, nngraph, optnet-style user classes; also `torch.serialize`        Extensions: `.t7` (also `.net`, per ident/Netron; both are convention only, any name works)        Backlog: TASK-65

Priority note: Phase A: status=identified schema=none netron=yes samples=public blockers=none family=none(Lua-object stream: tagged values, table/object back-references, nn module tree) effort=M

## Sources

Access date for all web sources and the Netron checkout: 2026-12-04. Line numbers of raw fetches are of the fetched file.

| Source | Kind (official / RE / folklore) | Covers | Notes |
| --- | --- | --- | --- |
| https://raw.githubusercontent.com/torch/torch7/master/File.lua | official (reference serializer) | type tags 0-8 (l.15-23); `writeObject` (l.107-243) and `readObject` (l.245-377): number = double, string = int length + chars, boolean = int 0/1 (l.3-13), table/torch/function = int index first then body, back-reference = index only; torch object = int len + `"V <n>"` (+ int len + class name) then `write`/`read` method or a table of fields (l.332-360); `torch.save`/`torch.load` and the `referenced` option (l.380-412) | BSD 3-clause (`COPYRIGHT.txt`, Idiap/DeepMind/NYU/NEC). Repo README: "Torch is not in active development". |
| https://raw.githubusercontent.com/torch/torch7/master/generic/Tensor.c (l.1249-1296) and generic/Storage.c (l.237-260) | official | Tensor body: int nDimension, long[nDim] size, long[nDim] stride, long storageOffset+1 (Lua 1-based), then the Storage as a nested object (nil if none). Storage body: long size, then size raw elements | |
| https://raw.githubusercontent.com/torch/torch7/master/lib/TH/THDiskFile.c | official | binary vs ASCII (`isBinary`), native endianness default and `littleEndianEncoding`/`bigEndianEncoding` (l.280-304), `longSize` 0/4/8 (l.306-312, 376-404, 438-480), ASCII number formats `%d`, `%.9g` (float), `%.17g` (double), `%ld` (l.347-364, 485), auto-spacing (space between elements, trailing newline, l.108-123) | |
| https://raw.githubusercontent.com/torch/torch7/master/doc/serialization.md (l.11-57) | official | `torch.save` formats `ascii`/`binary` (binary is platform dependent, ASCII portable); `torch.load` modes `ascii`, `binary`, `b32`, `b64` ("saved on a 32/64 bit OS"); `referenced` default true and "files written with `referenced` at true cannot be loaded with `referenced` at false" | |
| Netron `source/torch.js` (940 lines; local checkout dd82f5d), registration `source/view.js:7288` | RE (third-party reader, tested) | detect (l.237-251); `T7Reader` class registry (l.253-605); object stream decoder `read`/`object`/`table`/`function` (l.618-745); binary and text readers (l.747-927); nn module to graph node mapping (l.80-143); `source/torch-metadata.json` (68 entries, categories only) | MIT (Lutz Roeder). Test list: 17 `torch` entries at `test/models.json:8879-8975`. Model is one nested "module tree" node per top-level object, no edges (see Graph). |
| https://raw.githubusercontent.com/bshillingford/python-torchfile/master/torchfile.py (15 KB) | RE (independent pure-Python reader, "mostly direct port of the Lua and C implementation", l.1-4) | same tag numbers (l.38-46); reads index for function types too (l.328-346); `force_8bytes_long` option (l.240, 279-290); Half tensors/storages NOT implemented (l.197-200); `tds.Vec` / `tds.Hash` handlers (l.206-228); binary only (l.28) | BSD 3-clause (`LICENSE`, Brendan Shillingford). |
| https://raw.githubusercontent.com/opencv/opencv/4.x/modules/dnn/src/torch/torch_importer.cpp (54 KB) | RE (C++ importer, `cv::dnn::readNetFromTorch(model, isBinary, evaluate)`, l.1357) | the caller must say binary or ASCII (`isBinary`, l.140-154); class-name parse (l.186-190); storage element types (l.256-291); maps ~28 `nn.*` classes to OpenCV layers, unknown ones parsed as custom (l.186-196 neighbourhood) | Header is the BSD-style "License Agreement For Open Source Computer Vision Library"; facts only. |
| https://github.com/torch/torch7 , https://github.com/torch/nn , https://github.com/torch/nngraph | official | packages whose classes appear in files; torch/nn module field names are the attribute names | Not read in detail (open question). |
| `src/thirdparty/pparse/ident/extensions.py:791-805` and `:643` | project seed | see Resolution | contradiction noted in Resolution |

## Versions

| Format version | Producer versions | Differences from previous | Samples |
| --- | --- | --- | --- |
| Torch7 serialization, per-class version tag `"V <n>"` | Torch7 (all, 2011-2017+) | A class string with no `V ` prefix is "created before existence of versioning system" and read as version 0 (`File.lua:333-340`). Both fingerprinted samples carry `V 1` for `nn.Sequential` and `torch.CudaTensor`. Per-class `read(obj, file, version)` can differ by version (`File.lua:351`); not researched | all three samples |
| Encoding axis (not a version): binary native-endian / ASCII; `long` = 4 or 8 bytes (`b32`/`b64`) | n/a | Binary is platform dependent: byte order = writing CPU (default native, `THDiskFile.c:287-304`), `long` = `sizeof(long)` of the writing build when `longSize` is 0 (`THDiskFile.c:378`). Netron assumes 8-byte longs (`torch.js:774`); torchfile.py has a flag for it | ASCII: cunet, vgg_7. Binary 64-bit LE: inception |
| `referenced` on/off | n/a | With `referenced=false` objects are written in full every time and no memo is used (`File.lua:127,159-161`); readers that always memoise (Netron, torchfile) are unverified for such files | none |

## Samples

No Torch7 file in `tests/data` or `tests/labs` (find by name for `*.t7`, `*.net`). Public files (all from Netron `test/models.json:8879-8975` unless stated); only the first and last 4 KiB of the first three were read (HTTP Range; nothing stored in PKG):

| File | sha256 | Size | Version | Source | License | Produced by (tool + command) |
| --- | --- | --- | --- | --- | --- | --- |
| noise0_model.t7 (waifu2x cunet, art) | whole file not downloaded (head 4 KiB sha256 `01ad9a7bebd69816b34a3228f4654cef57a44b1741d942c72f1d4307b2c2c27e`) | 27,592,163 B | ASCII, `V 1` | https://raw.githubusercontent.com/nagadomi/waifu2x/master/models/cunet/art/noise0_model.t7 (Netron name `cunet_art_14l_scale2.0x_model.t7`) | repo licence not checked | waifu2x training (`torch.save`, cutorch tensors) |
| scale2.0x_model.t7 (waifu2x vgg_7, art) | not computed (head sha256 `d1b0d123d562a0587f840174285a1acea497a80116863280f7499c3873b1adea`) | 4,426,510 B | ASCII, `V 1` | https://raw.githubusercontent.com/nagadomi/waifu2x/master/models/vgg_7/art/scale2.0x_model.t7 | repo licence not checked | same (the only one under 5 MB found) |
| inception.t7 (cpra/fer-cnn-sota) | not computed | 9,797,518 B | binary, 64-bit little-endian, `V 1` | https://raw.githubusercontent.com/cpra/fer-cnn-sota/master/models/inception.t7 | repo licence not checked | Torch7 `torch.save` of an `nn.Sequential` with CudaTensors |
| other Netron-listed: 2ch_notredame.t7, 2ch2stream_liberty.t7, siam_liberty.t7 (cvpr15deepcompare), apple2orange.t7 (CycleGAN), bedrooms_4_net_G.t7, celebA_25_net_G.t7 (dcgan.torch, git-lfs), Helen_8x.t7 (FSRNet, 21.8 MB), net_kitti2015_{fast,slow}_-a_train_all.t7 (netron issue 269), openface.nn4.small2.v1.t7, rnnTracker_r300_l1_n1_m1_d4.t7, vgg.t7 | not fetched | various | Torch v7 | `test/models.json:8879-8975` | unstated | - |

Small generator: Torch7 itself (`luarocks`/torch-distro, needs a C/Lua toolchain; not installed locally, unchecked): `th -e "torch.save('x.t7', nn.Sequential():add(nn.Linear(2,2)), 'binary')"` is the expected way to emit a tiny file (command from the documented API, not run).

## Schema and family

- Schema: none (no formal schema; the grammar is the Lua/C source above; class field names come from the nn/cunn Lua sources). Shippable: nothing to ship; a pparse reader is hand-written.
- Netron reader: yes (`source/torch.js`, `source/torch-metadata.json`; metadata = category per class only).
- Family (§4 catalog): no row fits (`none(Lua-object stream ...)`). Structurally nearest is `lazy/pickle` (typed object graph walked, never executed, with memoised back-references and storage-backed tensors, so the tensor extraction ideas of `lazy/pytorch` apply), but there is no zip and no pickle opcode set; the grammar is a 9-tag recursive value stream. Nothing existing to copy for the byte layer; `lazy/json` or `lazy/pickle` for the "tree of named values" view.

## Identification

- Magic / signature: none, but both encodings are tightly constrained (E1 on 3 samples; grammar from source):
  - Binary (native-endian int32 tags): first int32 is a tag 0-8; normally 4 (torch object) or 3 (table). Little-endian: `04 00 00 00 | 01 00 00 00 (index 1) | 03 00 00 00 | 'V 1' | 0d 00 00 00 | 'nn.Sequential' ...`. Sample inception.t7 first 16 bytes: `04 00 00 00 01 00 00 00 03 00 00 00 56 20 31 0d` (E3: lengths 3 and 13 equal the strings that follow, same in 4 more places in the head). Netron's test: bytes 1-3 of the first 4 are 0 and byte 0 <= 8 (`torch.js:239`). That is weak (a big-endian file would start `00 00 00 04`, which Netron rejects, so BE files are not supported by it).
  - ASCII: lines. First line `4`..`3` etc., second byte is `\n` (`torch.js:244-246`: byte 1 == 0x0a and byte 0 in '0'-'8'). Samples start `4\n1\n3\nV 1\n13\nnn.Sequential\n3\n2\n11\n2\n13\nw2nn_channels\n1\n3\n` (waifu2x cunet; E3 with the same length-equals-string checks).
- Cheap structural checks (<=4 KiB head, optional tail): decode a few tokens with the source grammar: tag 4, index >= 1, version string starting `V `, class name matching `^[A-Za-z_][\w.]*$` with a known prefix (`nn.`, `torch.`, `cudnn.`, `nngraph.`, ...), then tag 3 (table) with count; strings fully inside the buffer. Tail: the last object is closed with no trailing bytes (sample tails end exactly after the last value: binary `... _type, 'torch.CudaTensor'`; ASCII `train 5 0` + newline).
- Distinguish from: PyTorch zip (`PK\x03\x04`, or legacy pickle `80 02/80 04`, extension overlaps `.t7`), TorchScript, ExecuTorch (`....ET12`), and any ASCII integer-per-line text. A Lua bytecode blob can appear inside a Torch7 file as a function (`LuaFunction`: int size + `string.dump` bytes, `\x1bLJ`/`\x1bLua` header, not verified here).
- Probe design: Rank.STRUCTURE for a successful decode of the first object with a plausible class name; `.t7`/`.net` is a weak extension signal (`.net` is generic). Both encodings must be tried; endianness and `long` width (4/8) cannot be known from a header, only inferred from the first tensor (nDimension small, long fields plausible) - the first-object trace above is the discriminator.

## File map

Not covered in breadth pass beyond what the sources state (unconfirmed except where marked). A file is one top-level `readObject` value; there is no header, footer or alignment (File.lua:245-377; sample tails end exactly after the last value, E1):

| Offset | Length | Name | Type/Encoding | Evidence | Parsed? |
| --- | --- | --- | --- | --- | --- |
| 0 | rest of file | one serialized object (typically a torch object, e.g. `nn.Sequential`, or a table of several) | tagged value stream, see Structures | E3 for the first ~40 bytes of 3 samples | no |

Whole-file tiling (every object, storage payload) awaits Phase B.

## Structures

From `File.lua` and the C sources (unconfirmed on bytes beyond the sample prefixes). `int` = 4 bytes, `long` = 8 (or 4 for `b32` files), `double` = 8; binary integers use the writer's byte order; ASCII mode writes every scalar as text on its own line and array items space-separated on one line:

- value := int tag, then by tag: 0 nil (nothing); 1 number (double); 2 string (int length, then bytes; may contain NUL); 5 boolean (int 0/1); 3 table; 4 torch object; 6 function (legacy); 8 recursive function (7 legacy alias) (`File.lua:15-23,145-153`).
- table := int index, then (if index unseen) int count, count x (key value) pairs (l.153-170,224-237,361-373). A seen index means "reference to the earlier object" (l.159-162), so graphs may share and cycle. A table whose keys are 1..n is a Lua list (Netron converts, `torch.js:692-726`).
- torch object := int index, string `"V <n>"` (or, version 0, the class name directly), if versioned: string class name, then the class `read` body (l.332-360). Classes with no custom `read` store one table of fields (`writeObject(var, typename)`, l.211-220): that is how every `nn` module is stored (a table of its Lua fields: `weight`, `bias`, `modules`, `train`, scratch buffers such as `output`, `gradInput`, `_type`).
- function (type 8/7): int index, int size, `size` bytes of `string.dump` bytecode, then an upvalue table (l.172-200,296-331). Opaque bytes to pparse; never load. Type 6: the reference reader reads size/bytes with no index (l.273-284), but Netron/torchfile/OpenCV read an index first (`torch.js:728`, `torchfile.py:328-346`); the writer never emits 6 (`File.lua:43-44`), so this is a legacy quirk (open question).
- `torch.<X>Tensor` body: int nDimension, long[n] size, long[n] stride, long storageOffset (stored 1-based; subtract 1), then a value (the Storage object, or nil) (`Tensor.c:1249-1296`). Netron `torch.js:311-319`.
- `torch.<X>Storage` body: long size, then size raw elements (`Storage.c:237-260`); binary = contiguous element bytes in writer byte order; ASCII = one line of space-separated numbers (uint8 storages are special-cased in Netron as raw bytes then a line, `torch.js:916-925`; unverified against the C source).
- Memo indices are assigned in write order, one counter for tables, torch objects and functions together (`File.lua:164-171`); a Tensor and its Storage are separate objects, many Tensors can share one Storage (views).

## Tensors

- Metadata and data are inline in the stream: each Tensor object holds dims, strides, offset and a Storage reference; the Storage object holds the data (first occurrence), later occurrences are back-references by index.
- Data offset+length: element count `size` x item size is known only after reading the Storage header (`long size`); item size from the class name. In binary mode data span = `size * itemSize` bytes right after the `long size`, giving a seekable offset (E0, from source). Tensor data position in storage = `storage_offset + sum(i_k * stride_k)`; Netron ignores strides and slices `[offset, offset+prod(size))` (`torch.js:195-206`), which is wrong for non-contiguous tensors (unverified).
- dtype mapping (class name -> element type; Netron `torch.js:489-598`, torchfile): `ByteTensor/ByteStorage` uint8, `CharTensor` int8, `ShortTensor` int16, `IntTensor` int32, `LongTensor` int64, `FloatTensor` float32, `DoubleTensor` float64, `HalfTensor/HalfStorage` float16 (exists in the C sources; not handled by Netron; torchfile raises NotImplemented, l.197-200). `Cuda*` variants (`CudaTensor`, `CudaByteTensor`, ...) are the same encodings with the GPU class name; `torch.CudaTensor` = float32 (`torch.js:512`). Netron maps `torch.CudaFloatStorage` to float64/8 bytes (`torch.js:592-596`), which looks like a Netron bug (unconfirmed; nothing in the samples used it).
- No quantization, no bf16. Layout: row-major with explicit strides.

## Graph

- The "model" is a nested object tree, not an edge list: containers (`nn.Sequential`, `nn.Concat`, `nn.ConcatTable`, `nn.Parallel*`, `nn.DataParallelTable`, ...) hold child modules in a `modules` table; data flow is implied by container type (sequence / branch / merge), as Netron shows with a single nested node (`torch.js:55-76,80-143`). Layer parameters are fields (`weight`, `bias`, `running_mean`, `kW`, `kH`, `dW`, ...) with `_updateSize`/`_updateBox` helpers folding `kW`/`kH`-style pairs (`torch.js:145-171`).
- `nngraph` models (`nn.gModule`) serialise graph objects (`nngraph.Node`, `graph.Edge`, `graph.Graph`); Netron registers these names (`torch.js:448-451`) but shows them as generic nested objects, so edge recovery from `gModule` fields (`forwardnodes`, `fg`, `bg`, `inputs`, `outputs`: names from the nngraph source, not read here) is open.
- A file can hold several objects as a Lua list whose last item is not a class (`torch.js:23-31`, an unverified heuristic) or arbitrary user tables (waifu2x stores `w2nn_*` fields on the root `nn.Sequential`: `w2nn_channels`, `w2nn_scale_factor`, `w2nn_arch_name`, `w2nn_offset`, `w2nn_resize`, from the three sample heads). Training scratch (`output`, `gradInput`, `finput`, ...) is saved too and is Netron-hidden (`torch.js:86-104`).
- Control flow: none in the format; dynamic behaviour lives in the Lua class code that is NOT in the file (unknown classes need the original Lua modules; Netron reports unsupported types via a callback, `torch.js:15-20`). Custom Lua closures (`LuaFunction`) are opaque bytecode.

## Provenance metadata

Class names with a package prefix (`nn.`, `cudnn.`, `cunn`, project prefixes like `w2nn.`, `onmt.`), per-class `V <n>`, and user fields (`w2nn_arch_name`, ...). No producer/version/timestamp header. `_type` string on modules records the tensor type used when saved (`torch.CudaTensor` in all samples).

## Companion files and dependencies

None. No pparse container is needed (plain stream, no zip/HDF5/protobuf), so no pparse-cont task. Embedded blobs: Lua bytecode in `LuaFunction` objects (opaque). Sibling: PyTorch zip checkpoints are TASK-80 (FORMAT-pytorch.md is not written yet); ExecuTorch is [FORMAT-executorch.md](FORMAT-executorch.md); Julia-side BSON analogue [FORMAT-flux.md](FORMAT-flux.md) has the same "never evaluate, only walk" stance. Lua 5.1 / LuaJIT bytecode inside functions has no sibling doc and no task (named under Open questions).

## Schemas

None shipped. A class-name to category/attribute table could be derived from Netron's `torch-metadata.json` (MIT; 68 entries, categories only) or from nn sources (BSD).

## Inferences

| Claim | Evidence | Counter-evidence checked |
| --- | --- | --- |
| The three public samples are Torch7 serialization (two ASCII, one binary 64-bit little-endian, all `V 1`) | E3: framing lengths equal the following string lengths (binary: 3/13/5/9/16 in the first 0xB0 bytes and again in the tail; ASCII: 3, 13, 13, 17 etc.); sequence tag 4 / index 1 / `V 1` / `nn.Sequential` / tag 3 / index 2 / count (binary count 5, ASCII 11 and 9) is exactly the grammar of `File.lua:285-360`. Scope: the first/last 4 KiB only, and that the tails end at a value boundary (E1) | The count and index fields were not cross-checked across the whole file; not a PyTorch/pickle file (no `80 0x`, no `PK`) |
| Top-level object in all three samples is `nn.Sequential` with a table of fields (`gradInput`, `train`, `_type`, `output`, `modules`, ...) | E1 from heads | Netron `test/models.json` entries are the same kind of file |
| `.t7` ASCII mode exists in the wild as a deliverable (waifu2x ships ASCII) | E1 (two samples) | Netron's own heuristic for ASCII (`torch.js:244-246`) matches the sample first two bytes `4\n` |

## Open questions / next session

- Full-file walk on a small sample (vgg_7, 4.4 MB: download is under 5 MB, deferred): confirm index/count consistency, storage framing in ASCII (separator between elements, trailing newline per storage, whether the storage size line is `long size` text), whether any `LuaFunction` appears, and what fraction of bytes is tensor payload vs module scratch (`output`/`gradInput` are CudaTensors with 0 dims in the heads, i.e. empty).
- Byte order and `long` width detection for binary files without a header (b32 vs b64, BE): design a trial parse (first tag, first string length plausible) and check against a 32-bit-written sample (none found).
- TYPE_FUNCTION (6) index quirk between `File.lua:273-284` and Netron/torchfile/OpenCV (see Structures); `torch.CudaFloatStorage` mapping in Netron (`torch.js:592`).
- `referenced=false` files: do they exist, and do Netron/torchfile misread them?
- Which classes have custom `read`/`write` (Tensor, Storage, `tds.Vec`, `tds.Hash`, `torch.CharStorage`, user classes with `__write`/`write` metamethods) and their layouts (torchfile handles `tds.Vec`/`tds.Hash`, `torchfile.py:206-228`); `torch.HalfStorage` layout.
- nngraph `gModule` field layout for real graph edges; `nn.*` field names per class (read torch/nn, cunn, cudnn.torch, optnet, rnn sources).
- Lua bytecode in `LuaFunction`: LuaJIT vs PUC 5.1 header bytes; whether to expose as opaque only.
- Siblings with no task: Torch `.t7` embeddings in PyTorch's removed `torch.utils.serialization.load_lua` (not verified, only recalled from the ident `.t7`-under-pytorch overlap, no source read); OpenCV `readNetFromTorch` format flag shows callers cannot autodetect ASCII vs binary, pparse can by the first bytes.
- Licence of the sample repos (waifu2x, fer-cnn-sota, dcgan.torch, ...) was not checked.
- Fix `ident/extensions.py` `torch` entry notes/links (not done here, PKG edits out of scope).

## Test vectors

Not covered in breadth pass. Prefix vectors from the fingerprint check (head bytes, not full-file): inception.t7 first 16 bytes `04 00 00 00 01 00 00 00 03 00 00 00 56 20 31 0d`; waifu2x vgg_7 first 40 bytes `4\n1\n3\nV 1\n13\nnn.Sequential\n3\n2\n9\n2\n13\n` (ASCII, table of 9 fields). Expected tensor/op counts and coverage: unknown until a full walk.
