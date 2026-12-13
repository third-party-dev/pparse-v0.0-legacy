# FORMAT: numpy

Status: identified   Updated: 2026-12-04
(identified = tiny public/locally generated samples fingerprint-checked on first/last 4 KiB; nothing else confirmed on bytes)

Resolution (what the task/ident entries mean): "numpy" is **two small, official formats plus a pickle payload**, not a model format:
`.npy` = one array (magic `\x93NUMPY`, a Python-literal dict header, then raw array bytes, or a pickle for object arrays) and
`.npz` = a zip archive whose members are `<key>.npy` files. The task text and `ident/extensions.py` l.549-560 also list
`.pkl .pickle .model .model2 .mge .joblib` under numpy; those are **not NumPy file formats**: `.pkl/.pickle` are Python pickles that may
*contain* ndarrays (covered by `lazy/pickle`, see below), `.joblib` is joblib's own pickle+raw-array layout (a sibling, see below),
`.mge` is MegEngine (see [FORMAT-megengine.md](FORMAT-megengine.md)), and nothing in any source ties `.model`/`.model2` to NumPy. Also
`ident/extensions.py` l.631 lists `.npy` under `pickle`: wrong, an `.npy` starts with `\x93NUMPY`, not a pickle opcode (fingerprint check below);
only the *payload* of an object-dtype `.npy` is a pickle.

Blocked: none (zip + zip64 and pickle parsers exist; `.npy` itself is a tiny header; object arrays need pickle opcodes that `lazy/pickle` does not yet support, see Open questions)
Producer(s): NumPy `numpy.save` / `savez` / `savez_compressed` (any NumPy version), Keras 3 `model.weights.npz`, Hailo HAR members, MXNet 2.0 `npx.savez`        Extensions: .npy, .npz        Backlog: TASK-54

Priority note: Phase A: status=identified schema=official netron=yes samples=public blockers=none family=none(tiny header + raw data; zip of those; pickle payload for objects) effort=S

## What is already covered in pparse (checked 2026-12-04)

| Piece | Existing pparse support | Evidence |
| --- | --- | --- |
| `.npz` as a zip (incl. zip64 local headers with `0xFFFFFFFF` sizes, stored and deflated members) | **Yes**: `lazy/zip` (`zip64` handling from commit e1b19c8). `pparse zip view --print` on a NumPy 2.3.5 `savez` and `savez_compressed` archive and on the public `py3-objarr.npz` lists every member with `zip64=True`, `data_offset=55`, `comp_len`, and a lazy `decomp_data` child. | ran `python -I` against `src/` with the samples below; `lazy/zip/__init__.py:19-30`, `lazy/zip/meta.py:11` (`SIGNATURE = PK\x03\x04`) |
| `.npz` ident | Zip `probe`/`match_magic` claims it; the zip parser's extension list is `.zip` only (`lazy/zip/__init__.py:29`). No `.npz`/`.npy` ident entry, no `lazy/numpy`, no `view/numpy.py`. Empty-zip magic `PK\x05\x06` (which `np.load` also treats as npz, `_npyio_impl.py:467,475`) was not tested. | `ls src/thirdparty/pparse/lazy`, `view` |
| `.npy` header + raw data | **None.** No parser, no probe, no view. | same |
| Pickle opcodes in an object-array `.npy` payload | **Partial / failing today.** `lazy/pickle` is an opcode-level parser that never imports or executes (`lazy/pickle/design.md`). Running `pparse pickle view` on the payload bytes (file offset `10 + HEADER_LEN` to EOF) of four public/generated object-array `.npy` files: protocol 3/4 payloads stop with `pickle opcode SHORT_BINBYTES is not supported yet` (`lazy/pickle/state.py:415`; ndarray `_reconstruct` args contain `C\x01b`, py3-objarr.npy payload offset 66, gen-obj.npy offset 80); Python-2 payloads (protocol 2) stop with `struct.error: unpack requires a buffer of 1 bytes` (`lazy/pickle/state.py:72`). Everything before that point parses (GLOBAL, REDUCE, BUILD on REDUCE/NEWOBJ objects, FRAME, STACK_GLOBAL are handled: `state.py:191-196, 284-309, 402-412`). | repro payloads in `/tmp/claude-1000/s/807194241304/scratchpad/numpy-payloads/*.pkl` |
| ndarrays inside `.pkl` / `.joblib` / PyTorch legacy pickles | Pickle parser sees `numpy.core.multiarray._reconstruct` / `numpy.ndarray` / `numpy.dtype` as GLOBAL + REDUCE/BUILD nodes; it has no semantic ndarray node (shape, dtype, raw data). Raw-array bytes that joblib writes between opcodes (see Companion/siblings) would be misread as opcodes. | `lazy/pickle/state.py`; joblib `numpy_pickle.py:119-157` |
| dtype registry | `lib/tensor.py:46-56` `STTYPE_NP_MAP` has no complex, U16/U32/U64, datetime, string/void/object, or BF16 (`:50` commented). NumPy dtypes are a superset of the registry (decision-2 friction). | `lib/tensor.py` |

What this FORMAT doc adds: the byte layout of NPY v1/v2/v3 from the official source, the npz-as-zip conventions, the pickle-payload rule, public
tiny samples with checked sizes, the gaps above, and the ident corrections.

## Sources

Access date for every web source: 2026-12-04. Local copies are in `/tmp/claude-1000/s/807194241304/scratchpad/numpy-src/` (scratch, not shipped).

| Source | Kind (official / RE / folklore) | Covers | Notes |
| --- | --- | --- | --- |
| https://github.com/numpy/numpy/blob/main/numpy/lib/_format_impl.py (raw fetched; 1047 lines) | official (reference implementation + format spec in module docstring) | Format v1.0/2.0/3.0 layout (docstring l.90-154), constants (l.178-197), header read/write (l.398-419, 446-479, 628-706), object-array pickle rule (l.128-131, 759-769, 838-845), dtype descr round trip (l.252-366) | BSD-3-Clause. Docstring says it is "more current" than the NEP (l.158-161). |
| https://github.com/numpy/numpy/blob/main/numpy/lib/_npyio_impl.py (raw fetched) | official | `np.load` magic dispatch (l.466-487), npz reading (`NpzFile.__getitem__` l.244-266), `savez` naming `arr_<i>` and `<key>.npy` member names, compression, forced zip64 (l.776-795) | BSD-3-Clause |
| https://github.com/numpy/numpy/blob/main/doc/neps/nep-0001-npy-format.rst | official (historical NEP) | Original rationale; downloaded, not read beyond its pointer from the docstring | superseded by the docstring on details |
| https://numpy.org/doc/stable/reference/arrays.interface.html (fetch summary) | official docs | `typestr` = byte-order char (`<`,`>`,`|`) + kind char (`t b i u f c m M O S U V`) + item size in bytes | summary from fetch tool; kinds also seen in Netron `python.js:2730-2765` |
| https://github.com/numpy/numpy/tree/main/numpy/lib/tests/data | official test data | five tiny object-array samples (`py2-np0-objarr.npy`, `py2-objarr.npy`, `py2-objarr.npz`, `py3-objarr.npy`, `py3-objarr.npz`) | see Samples |
| Netron `source/numpy.js` (268 lines, header "Experimental"; local checkout dd82f5d) | RE with evidence (third-party reader) | **Netron has a reader**: magic `93 4E 55 4D 50 59` (l.12-14), npz = zip whose entries are all `.npy` (via `view.js:7027-7040`), npz keys grouped by `/` (or `.` when all names end `.weight.npy`) into layers (l.45-65); no schema file | MIT |
| Netron `source/python.js` `numpy.load` (l.5481-5513), `_read_array_header` (l.5544-5566), `numpy.ndarray.__setstate__` (l.3244-3247), `numpy.dtype` ctor/`__setstate__` (l.2713-2800), `numpy.core.multiarray._reconstruct` (l.5359) | RE with evidence | Version check `major > 3` rejected (l.5486-5489); header length 2 bytes for v1, 4 bytes for v>=2 (l.5546); header decoded ascii (<3) or utf-8 (>=3) (l.5549); dtype kind `O` => unpickle the rest (l.5496-5499); ndarray pickle state = `(version, shape, dtype, fortran_flag, rawdata)` (l.3245) | MIT |
| Netron `source/keras.js:46-51`, `source/hailo.js:15-23, 310-315` | RE | Producers/consumers of `.npz`: Keras 3 `model.weights.npz` (members match `^(__root__\|layers/.+\|_layer_checkpoint_dependencies/.+)\.npy$`), Hailo `<base>{.npz,.fpo.npz,.q.npz}` | MIT |
| https://github.com/joblib/joblib `joblib/numpy_pickle.py`, `compressor.py`, `numpy_pickle_utils.py` (raw fetched) | official (sibling format) | joblib array layout (l.64-157), compressor magics (compressor.py l.37-45), `NUMPY_ARRAY_ALIGNMENT_BYTES = 16` (numpy_pickle.py:61) | BSD-3-Clause |
| `ident/extensions.py` l.353, 549-560, 630-640 | project seed | extension lists | see corrections above |

Facts only recorded here; no code or text is copied (all licenses above permit implementing from facts).

## Versions

NPY format version is independent of the NumPy package version (`_format_impl.py:86-88`). "unconfirmed" = stated in source, not seen on a file.

| Format version | Producer versions | Differences from previous | Samples |
| --- | --- | --- | --- |
| 1.0 (`01 00`) | all NumPy; the writer always uses it unless the header does not fit (`_wrap_header_guess_version` l.422-443) | header length is `<H` (u16 LE), header text latin1/ascii (l.188-192; docstring l.102-110). Header max 65535 bytes (l.139-141) | all samples below |
| 2.0 (`02 00`) | "NumPy >= 1.9" (warning text l.436-437) | header length `<I` (u32 LE), still latin1; for structured dtypes with many fields (l.139-147) | none local (unconfirmed on bytes) |
| 3.0 (`03 00`) | "NumPy >= 1.17" (warning text l.441-442) | header decoded as UTF-8 (unicode field names) (l.149-154, 188-192) | none local (unconfirmed on bytes) |
| (reader limit) | `read_magic` accepts any major/minor; `_check_version` allows only (1,0),(2,0),(3,0) (l.200-203); Netron rejects major > 3 | | |

Alignment: current writer pads magic + length field + header so the data starts on a 64-byte boundary (`ARRAY_ALIGN = 64`, l.181, 407-419). Older files use a smaller alignment: both Python-2 era test files have data starting at offset 80 (not a multiple of 64; header length 0x46 = 70), consistent with 16-byte alignment (fingerprint check; the 16 is an inference, E1). Readers must use the length field, never assume 64. Local NumPy 2.3.5 writes a 128-byte preamble (10 + 118) for every small array tried (f4, bool, M8, U2, struct, scalar, object).

## Samples

No samples exist in the repo (`find tests -iname '*.npy' -o '*.npz' -o '*.joblib' -o '*.pkl' -o '*.pickle'` returned nothing). Public and generated tiny samples, all kept in `/tmp/claude-1000/s/807194241304/scratchpad/numpy-samples/` (not committed, not uploaded):

| File | sha256 | Size | Version | Source | License | Produced by |
| --- | --- | --- | --- | --- | --- | --- |
| py2-np0-objarr.npy | 64ba08ecade24295c392ea03175626c9ce896f0e099e06d0282f60adab9546c9 | 258 | NPY 1.0, `|O8`, shape (4,) | numpy repo `numpy/lib/tests/data/` | BSD-3-Clause | Python 2 NumPy (module path `numpy.core._internal._reconstruct`, pickle protocol 2) |
| py2-objarr.npy | 178732502fbf4c1f504852c0a3673b738e2b0ba35460882b7c6c7d3ea58f48a9 | 258 | NPY 1.0, `|O8` | same | same | Python 2 NumPy |
| py2-objarr.npz | c68d771c14f415b159daabd9cf42d61836f74ae40049269787baca7d57098f1e | 366 | zip, 1 member `x.npy`, stored | same | same | Python 2 era; no zip64 extra, ZIP version-needed 20 |
| py3-objarr.npy | ee6b6290a9475e9e2e9d984cf1e068b7c0a49e5c750687c975def7369d8f5bca | 325 | NPY 1.0, `|O`, shape (4,) | same | same | pickle protocol 3, module `numpy._core.multiarray` (NumPy 2 naming) |
| py3-objarr.npz | bd5465f7f359effabe86376e52bf185a7cd1cbc1123659af30f95a4920baf5f9 | 453 | zip, 1 member `x.npy`, stored | same | same | LFH carries a zip64 extra with real 32-bit sizes; CD has none |
| gen-f4.npy | 47d9cb788e60cfff38faf2237400d94063bde1f42a0ad39297e02642caca6b56 | 152 | NPY 1.0, `<f4`, (2,3) | generated locally | n/a (derived from nothing private) | NumPy 2.3.5 `np.save(arange(6,dtype='<f4').reshape(2,3))` |
| gen.npz | fd37d2b4b08d15c0a225971cb85d7d0b3a53f1c98660a267c501a1e53bc5de01 | 538 | zip, members `w.npy`, `b.npy`, stored | generated locally | n/a | NumPy 2.3.5 `np.savez(w=..., b=zeros(3,'i8'))` |
| gen-c.npz, gen-obj.npy, gen-struct/bool/str/dt/scalar/fortran .npy | (see dir) | 130-283 | variants | generated locally | n/a | NumPy 2.3.5 (`savez_compressed`, object, structured `[('x','<f4'),('y','u1')]`, bool, `<U2`, `<M8[D]`, 0-d, `fortran_order=True`) |

Larger real-world samples (Hugging Face `*.npz` weights, Keras 3 `model.weights.npz`) were not downloaded; none needed for Phase B layout work.

## Schema and family

- Schema: **official** (prose spec in the `_format_impl.py` docstring l.90-154; header is a Python dict literal, no machine schema file). Form: text spec + reference code, BSD-3-Clause. Shippable: nothing to ship; the three keys are tiny enough to hard-code. The `descr` value is a dtype typestr (e.g. `<f4`) or a list of `(name, typestr[, shape])` tuples for structured dtypes (l.346-366).
- Netron reader: **yes** (`source/numpy.js`, plus the npy loader in `source/python.js:5481-5566`).
- Family (§4 catalog): `none(tiny header + raw data; zip of those; pickle payload for objects)`. Closest parsers to copy: `lazy/safetensors` for the "small header then raw tensors, offset+length" pattern, `lazy/zip` (+ `lazy/pytorch`) for the member-extraction pattern (npz is a zip of tensors, the NPY header is parsed by a child parser over the member's `decomp_data` extraction), `lazy/pickle` for object arrays.

## Identification

- Magic / signature: NPY = bytes `93 4E 55 4D 50 59` ("\x93NUMPY") at offset 0 (`_format_impl.py:93, 179`; Netron `numpy.js:12`), then version major, minor at 6-7. Verified on 11 `.npy` files (3 public + 8 generated) and on the `.npy` members of 4 npz files (E3: magic, version `01 00`, and the arithmetic below hold). NPZ = zip: `PK\x03\x04` at 0 (or `PK\x05\x06` when empty) (`_npyio_impl.py:466-467, 475`), members all named `*.npy`.
- Cheap structural checks (<=4 KiB head): byte 6 in {1,2,3}; HEADER_LEN is u16 LE at 8 (v1) or u32 LE at 8 (v2/v3); `10 + HEADER_LEN` (v1) or `12 + HEADER_LEN` (v2/3) <= file size; header text starts with `{`, ends with `\n` (padded with spaces before it) and contains keys `descr`, `fortran_order`, `shape` (exactly these three; `_format_impl.py:178, 687-692`). Arithmetic that must hold for non-object dtypes: `file_size == data_offset + prod(shape) * itemsize` (docstring l.131-134; true for gen-f4.npy: 128 + 6*4 = 152, E3). Header text is capped by NumPy at 10000 characters when reading without `allow_pickle` (l.197, 645-651); pparse should apply its own cap.
- Last 4 KiB: for non-object `.npy` nothing (raw data to EOF); for object arrays the tail is the pickle STOP opcode `.` (py3-objarr.npy ends `... 62 2e`, and file size 325 = 128 + 197, E3). For `.npz` the tail is a zip EOCD `PK\x05\x06` (py3-objarr.npz EOCD at 431, CD at 380, entry count 1; gen.npz EOCD at 516, 2 entries; E3).
- Distinguish from: a pickle (starts `\x80` + protocol, no `\x93`), raw `ndarray.tofile` dumps (no header at all; unidentifiable), HDF5 (`\x89HDF`), safetensors (u64 length + `{`), other zips (PyTorch `data.pkl` members, `.keras` etc.): for a zip the discriminator is "every member name ends `.npy`" (Netron `view.js:7027-7032`, `numpy.js:16-18`); Keras 3 weights and Hailo `.npz` are specializations (names regex in Netron `keras.js:47`), so a numpy claim on npz must rank below those.
- Probe design: Rank.MAGIC for `\x93NUMPY` at 0; Rank.STRUCTURE for a zip whose central directory names all end `.npy` (needs the CD, i.e. the tail window, not just the first 4 KiB); Rank.EXTENSION for `.npy`/`.npz`; weak signals: extension `.npz`, member names `arr_0.npy`, `<layer>/<param>.npy`.
- Existing ident seed is wrong in two places (see Resolution): `.npy` under `pickle`, and `.pkl/.pickle/.model/.model2/.mge/.joblib` under `numpy`.

## File map

Source-stated (docstring + code), confirmed on the generated and public samples where noted.

NPY v1.0 / v2.0 / v3.0 (non-object dtype):

| Offset | Length | Name | Type/Encoding | Evidence | Parsed? |
| --- | --- | --- | --- | --- | --- |
| 0 | 6 | magic | `93 4E 55 4D 50 59` | E3 (11 .npy files) | no parser yet |
| 6 | 1 | major | u8 | E3 | no |
| 7 | 1 | minor | u8 | E3 | no |
| 8 | 2 (v1) / 4 (v2, v3) | header_len | u16 LE / u32 LE | E3 (v1 only, no v2/v3 sample) | no |
| 10 or 12 | header_len | header | ASCII (v1/v2) or UTF-8 (v3) Python dict literal, space padding, final `\n` | E3 (v1) | no |
| 10/12 + header_len | rest | data | raw C or Fortran-order array bytes (`prod(shape) * itemsize`), or a pickle stream when dtype contains objects | E3 | no |

Header ends such that `data_offset` is a multiple of 64 in current files (l.407-419); 16-aligned only in the Python-2 era samples (80). No trailing bytes after the data are described by the spec; any would be unaccounted (opaque; negative finding on the 11 `.npy` samples: none).

NPZ: a zip file (see `lazy/zip`) whose members are `<key>.npy`. NumPy always forces zip64 on write (`_npyio_impl.py:793`): local file headers carry a zip64 extra (id 0x0001, size 16) and `0xFFFFFFFF` in both 32-bit size fields, general flags 0 (no data descriptor), version-needed 45; central directory entries carry the real 32-bit sizes (gen.npz: LFH csize `0xffffffff`, zip64 extra 152, CD 152; E3). `savez` stores (method 0), `savez_compressed` deflates (method 8) (l.783-785; confirmed on gen.npz / gen-c.npz). Member data starts at LFH offset + 30 + name length + extra length (= 55 for a 5-char name, matching `pparse zip view`).

## Structures

NPY header dict (source-stated, E3 on the 11 .npy files):

| Key | Type | Meaning | Notes |
| --- | --- | --- | --- |
| `descr` | str typestr, or list of tuples | dtype: `<byte-order><kind><size>` e.g. `<f4`, `|b1`, `<U2`, `<M8[D]`, `|O`; structured: `[('x', '<f4'), ('y', '|u1')]` | `_format_impl.py:114-116, 346-366`; sample gen-struct.npy |
| `fortran_order` | bool | data is Fortran- (column-major) order | `fortran_order: True` seen in gen-f4-fortran.npy; data bytes there are the transpose of C order |
| `shape` | tuple of int | `()` means one element (0-d) | l.133-134; gen-scalar.npy `'shape': ()` with 8 data bytes |

Keys are written sorted alphabetically but a reader must not depend on it (l.124-126). Python-2-written files may need header filtering before the literal parses (`_filter_header`, l.593; not examined). `ast.literal_eval` on large input is unsafe (l.194-196): pparse must write its own small literal reader with a size cap.

dtype kinds: `b i u f c m M O S U V` (arrays.interface page; Netron `python.js:2730-2765` handles b1, i1-i8, u1-u8, f1(f8e5m2) f2 f4 f8, c8 c16, M8, m8, V<n>, O, S<n>, U<n> (4 bytes per char), T<n>). Item size = digits after the kind, except `U` where the size in the descr is the character count (itemsize 4*n) (Netron l.2761-2763; sample gen-str.npy `<U2` has 8-byte items: data `61 00 00 00 62 00 00 00 ...`, E3).

## Tensors

- Metadata: the NPY header only: shape, dtype (+ byte order), order. No name: names come from the npz member name (`<key>.npy`) or, for `.pkl`, from the dict keys.
- Data: starts at `data_offset` (end of header) and runs `prod(shape) * itemsize` bytes to EOF (non-object). Inside an npz the base is the *member's* extraction (a stored member is a `Slice` of the zip, a deflated one a derived extraction), so offsets must be computed from the member start (`source_window` rule, SKILL §3).
- dtype -> registry (decision-2): `<f4`=F32, `<f8`=F64, `<f2`=F16, `|i1/<i2/<i4/<i8`=I8..I64, `|u1/<u2/<u4/<u8`=U8..U64, `|b1`=BOOL map directly; NumPy-only cases the registry cannot name today: complex `c8`/`c16`, `M8`/`m8` with unit suffix, `S`/`U`/`V` fixed-width strings and void, structured dtypes (several fields), subarray dtypes, object `O`, longdouble `f16` (platform-dependent; unconfirmed), and bfloat16 (not a native NumPy dtype; third-party `ml_dtypes` produce `V2`-like or custom typestrs, unconfirmed). Big-endian (`>`) dtypes are legal (docstring l.31-39).
- Packed/quantized: none in the format itself; quantization arrives as extra arrays in an npz (e.g. Hailo `.q.npz`, see FORMAT-hailo.md).
- Object dtype: no tensor; the data section is a pickle (`dtype.hasobject`, l.128-131, 838-845); written with pickle protocol 4 by the current writer (`pickle.dump(..., protocol=4)`, l.769; confirmed: gen-obj.npy payload starts `80 04 95`). The old public sample py3-objarr.npy payload starts `80 03` (protocol 3), py2 samples `80 02` (protocol 2): readers must accept protocols 2-5.

## Graph

none: an NPY/NPZ has no graph. The only structure is the npz key namespace, which producers use as a path: Netron groups keys by `/` (`numpy.js:49-63`), Keras 3 uses `layers/<name>/vars/<n>.npy`-style paths (per the Netron regex `keras.js:47`; exact depth unconfirmed), Hailo uses `<scope>/<layer>/<param>:<n>.npy` (FORMAT-hailo.md l.118). Not a node/edge graph in the decision-3 sense.

## Provenance metadata

None in NPY or NPZ (no producer string; NumPy's header carries no version). In the zip layer: the central directory "version made by" (`0x0314` = Unix, 2.0 in py3-objarr.npz; `0x032d` = Unix, 4.5 for NumPy 2.3.5 samples: local observation 813 = `0x032d`), zip timestamps (all samples show mod_time 0, mod_date 33 = 1980-01-01, i.e. no real time stored) can hint at the producer era only. Object-array pickles name Python classes (GLOBAL `numpy.core.multiarray._reconstruct` vs `numpy._core.multiarray._reconstruct` hints NumPy < 2 vs >= 2; E1 from the three module spellings seen in the samples).

## Companion files and dependencies

- `.npz` depends on zip (exists, incl. zip64). No new `pparse-cont:` task needed (checked `lazy/` and the zip commit log: zip64 done).
- Object arrays depend on `lazy/pickle` (exists; gaps listed above).
- Related but separate formats named here and not tasked: **joblib** (`.joblib`, `.pkl`, `.pkl.z`, `.gz`): a pickle whose `NumpyArrayWrapper` objects are followed *inline* by raw array bytes, optionally preceded by a 1-byte pad count and `0xFF` padding to 16-byte alignment (joblib>=1.2: `numpy_pickle.py:61, 119-157`), and optionally compressed as a whole with zlib `78`, gzip `1f 8b`, bz2 `BZ`, xz `fd 37 7a 58 5a`, lzma `5d 00`, lz4 `04 22 4d 18`, or legacy `ZF` (`compressor.py:37-45`). The pparse pickle parser would treat those raw bytes as opcodes, so a joblib-aware step is needed before `.joblib`/sklearn pickles can be covered. Not part of TASK-54 as written. **Update 2026-12-10:** handled by TASK-101 (joblib option of `lazy/pickle`, default on); layout confirmed on joblib 1.6.0 samples, see `FORMAT-joblib.md`.
- MegEngine `.mge` and Hailo/Keras/MXNet npz usages: [FORMAT-megengine.md](FORMAT-megengine.md), [FORMAT-hailo.md](FORMAT-hailo.md), [FORMAT-mxnet.md](FORMAT-mxnet.md) (its l.115 already points to TASK-54), [FORMAT-keras.md](FORMAT-keras.md).

## Schemas

None to ship.

## Inferences

| Claim | Evidence | Counter-evidence checked |
| --- | --- | --- |
| `.npy` identification: bytes 0-5 = `93 4E 55 4D 50 59`, byte 6-7 = `01 00`, u16 LE at 8 = header length, header = dict literal ending `\n`, data follows | E3: the 3 public and 8 generated .npy files; `10 + HEADER_LEN` is a multiple of 64 for current/py3 files (128) and 16 for the two py2 files (80); non-object file size == data_offset + prod(shape)*itemsize (gen-f4: 152 = 128 + 24; gen-bool 130 = 128 + 2; gen-scalar 136 = 128 + 8; gen-str 144 = 128 + 16; gen-dt 136 = 128 + 8) | no v2/v3 samples exist locally; header_len for v2/3 is source-stated only |
| Object-array payload is a pickle starting at `10 + HEADER_LEN` and running to EOF | E3: py3-objarr.npy size 325 = 128 + 197 and final byte is pickle STOP `2e`; same for the other three | pickle protocol differs by producer (2, 3, 4) |
| NumPy `.npz` = zip of `<key>.npy`, stored by `savez`, deflated by `savez_compressed`, zip64 forced | E3 on gen.npz / gen-c.npz (method 0 / 8, LFH sizes `0xffffffff` + zip64 extra, CD real sizes, member name `w.npy`); E4 member data offset 55 matches the `NUMPY` magic position in py3-objarr.npz (0x37) | Python-2 era npz (py2-objarr.npz) has no zip64 extra and ZIP version 20: both forms exist |
| ident seed `.npy` under `pickle` is wrong | E3: `.npy` first byte `0x93`, not `0x80`; pickle `probe` requires `\x80` + protocol 2-5 (`lazy/pickle/__init__.py` probe) | only the payload of object arrays is a pickle |
| `lazy/pickle` cannot yet parse numpy object-array payloads | E3: reproduced on 4 payloads (state.py:415, :72) | not investigated why the py2 `struct.error` happens (which opcode) |

## Open questions / next session

- Phase B first step: write a throwaway oracle (`numpy.lib.format.read_magic` + header dict + `np.load(allow_pickle=False)` shape/dtype dump) into `tests/labs/numpy/` and compare against a `.npy` header reader; samples above are enough.
- No v2.0 / v3.0 sample: generate one with `numpy.lib.format.write_array(fp, arr, version=(2,0))` (and a structured dtype with a unicode field name for 3.0) to confirm the 4-byte header length and UTF-8 header.
- Pickle gaps for object arrays: `SHORT_BINBYTES` (and probably `BINBYTES`, `BINBYTES8`, `BYTEARRAY8`, protocol 5 `NEXT_BUFFER`/`READONLY_BUFFER`) unsupported in `lazy/pickle/state.py:415`; Python-2 protocol-2 payloads raise `struct.error` at `state.py:72` (opcode not identified). These are pickle-parser work, not NPY work: decide whether TASK-54 plan includes them or a pickle task does.
- Header literal: confirm how `fortran_order`, `descr` lists with 3-tuples `(name, typestr, shape)`, and Python-2 `L` suffixes (`_filter_header`, l.593) appear; pparse needs a bounded literal reader (no `ast.literal_eval` on untrusted size; numpy caps at 10000 chars, l.197).
- Hostile input: huge `shape` products (numpy uses int64 reduce, l.834) vs file size; check `data length == file_size - data_offset` for non-object dtypes and report mismatch as truncated/trailing opaque region; zero-size dims and `itemsize == 0` (`V0`, `U0`) need care (l.749-750).
- Empty npz (`PK\x05\x06` first) and npz whose members are not all `.npy`: confirm the zip claim/ranking when `lazy/zip` is probed first.
- Whether the Keras 3 `model.weights.npz` and Hailo npz layouts need a numpy "layer grouping" view or just member listing (Netron groups by `/`; `numpy.js:49-63`).
- Joblib siblings (pickle + inline raw array, 16-byte alignment pad, whole-file compression): TASK-101 (done in `lazy/pickle`, see `FORMAT-joblib.md`). `.model`/`.model2` meaning is unknown.
- bfloat16/float8/other ml_dtypes arrays in `.npy` (what `descr` they write): unconfirmed.

## Test vectors

| Sample | Key offsets | Expected | Coverage |
| --- | --- | --- | --- |
| gen-f4.npy (152 B) | magic 0-5, version 6-7 = 1.0, header_len=118 at 8, header 10-127, data 128-151 | dtype `<f4`, shape (2,3), C order, 6 elements, values 0..5 | 100% = 6 + 2 + 2 + 118 + 24 |
| gen.npz (538 B) | LFH 0 (member `w.npy`, data_offset 55, 152 B) and 207 (`b.npy`), CD 414, EOCD 516 | 2 members `w.npy`, `b.npy`, both stored, zip64 | zip layer fully mapped by `lazy/zip` (members decoded lazily) |
| py3-objarr.npy (325 B) | header 10-127, pickle 128-324 (197 B) | dtype `|O`, shape (4,), protocol-3 pickle ending `2e` | needs pickle opcodes `SHORT_BINBYTES` (state.py:415) |
| py2-objarr.npy (258 B) | header 10-79 (70 B, 16-aligned), pickle 80-257 (178 B) | dtype `|O8`, shape (4,), protocol-2 pickle | pickle parser raises (state.py:72) |
