# FORMAT: keras

Resolution: "keras" = files written by Keras `model.save()` / `model.save_weights()` (Keras 1/2/tf.keras,
Keras 3). Three on-disk artifacts, all built on two carriers (HDF5 and zip) plus JSON:
1. **Legacy HDF5 model/weights** `.h5` / `.hdf5` (JSON `model_config` stored as an HDF5 *attribute*, weights as datasets).
2. **Native `.keras`**: a zip with `config.json` + `metadata.json` + `model.weights.h5` (+ optional `assets/`).
3. **Weights-only `.weights.h5`** (same HDF5 layout as the member inside `.keras`); plus the sharded variant
   `<name>.weights.json` index + `<name>_NNNNN.weights.h5` shards (newer Keras 3).
TF SavedModel (`saved_model.pb`, `keras_metadata.pb`) belongs to the separate `tf` task TASK-63, not here.
Correction to the task text / `ident/extensions.py` (line 353): the extension list
`.h5 .hd5 .hdf5 .keras .json .cfg .model .pb .pth .weights .pkl .lite .tflite .ckpt .pb model.weights.npz` is copied
verbatim from Netron's registry line for its whole `keras.js` reader (`netron/source/view.js:7291`), which also probes
tfjs, Keras pickles and `keras_metadata.pb`. Only `.h5`, `.hdf5`, `.keras`, `.weights.h5` (and `.weights.json` shards)
are written by Keras itself (`saving_api.py:61,84,252,300`, `saving_lib.py:111,569,578`); `.hd5` and `model.weights.npz`
are not found in the Keras source read (Netron-only, see Open questions). The list also repeats `.pb`.
The comment on `extensions.py:354` is Netron's register tuple (extra: `.zip`, magic regex `^\x89HDF\r\n\x1A\n`).

Status: identified   Updated: 2026-12-04
(identified = signature and superblock fields of ONE public legacy `.h5` sample checked on its first and last 4 KiB; `.keras` zip and `.weights.h5` were not fingerprinted)
Blocked: needs pparse-cont: HDF5 (TASK-18.1). The `.keras` zip layer needs no new container (zip parser exists, `lazy/zip`).
Producer(s): Keras 1.x/2.x/tf.keras (legacy h5; sample says keras_version 2.5.0), Keras >= 2.12-era `saving_lib` (zip), Keras 3.x (master is 3.17.0.dev0, PyPI latest 3.16.0)        Extensions: .h5 .hdf5 .keras .weights.h5 (.weights.json)        Backlog: TASK-41

Priority note: Phase A: status=identified schema=none netron=yes samples=public blockers=container:HDF5 family=none(HDF5 hierarchical container; .keras = zip of JSON + HDF5 member) effort=M

## Sources
Access date for all web sources: 2026-12-04.

| Source | Kind | Covers | Notes |
| --- | --- | --- | --- |
| Netron `source/keras.js` (local checkout, commit dd82f5d) | RE, validated against real files (reader) | Detection (`keras.js:10-61`), `.keras` members, legacy h5 attrs/groups (`:286-400`), weights-only h5 (`:141-170`), `model.weights.npz` (`:45-49`, `:171-195`), pickles (`:455-488`), `keras_metadata.pb` (`:489-508`), graph build (`:522-880`) | MIT. Netron has a reader: yes. |
| Netron `source/hdf5.js` | RE ("Experimental HDF5 reader", header cites the HDF5 format spec) | Signature (`:13`), superblock v0-3 (`:31-72`), only one filter (deflate, id 1; others throw `Unsupported filter`, `:1457-1459`); base address must be 0 (`:54-56`) | MIT. Shows what a minimal HDF5 reader needs for Keras files. |
| Netron `source/keras-metadata.json`, `keras-proto.js` | RE | Layer type metadata; `SavedMetadata` proto for `keras_metadata.pb` (SavedModel side, TASK-63) | MIT. |
| keras-team/keras `keras/src/saving/saving_lib.py` (https://raw.githubusercontent.com/keras-team/keras/master/keras/src/saving/saving_lib.py) | Official (reference writer/reader) | `.keras` layout: `config.json` / `metadata.json` / `model.weights.h5` / `assets` (`:44-48`), `metadata.json` keys (`:146-150`), zip write (`:187-241`), `vars` groups (`:1373-1411`), bfloat16 attr (`:1429,1444-1446`), shard JSON (`:1516-1519`, `:1622`), zip-bomb checks (`:412-465`) | Apache-2.0. Read via raw curl, line numbers valid for master of 2026-12-04. |
| keras-team/keras `keras/src/legacy/saving/legacy_h5_format.py` | Official | Legacy h5 layout: root attrs from `model_metadata`, group `model_weights`, `optimizer_weights`, `layer_names`/`weight_names`/`backend`/`keras_version`, 64512-byte attr limit with chunked attr names `name0,name1..` (`:26,47-71,214-249,258-332,348-359`) | Apache-2.0. |
| keras-team/keras `keras/src/saving/saving_api.py` | Official | Extension dispatch (`:61,84,170-232`), `.weights.h5`/`.weights.json` rules (`:252-258`), directory form (`config.json` in dir, `:173-175`), Orbax checkpoint loader (`:377`), "Keras 3 only supports V3 `.keras`" message (`:231`) | Apache-2.0. |
| keras-team/tf-keras `tf_keras/saving/saving_lib.py` | Official (Keras 2 line) | Same member names `config.json`, `metadata.json`, `model.weights` (`:48-51`), zip write (`:162`) | Apache-2.0. |
| https://keras.io/guides/serialization_and_saving/ | Official docs | `.keras` = zip of `config.json`, `model.weights.h5`, `metadata.json`; `.weights.h5` naming | Docs; no byte-level details. |
| HDF5 File Format Specification v3.0 https://support.hdfgroup.org/documentation/hdf5/latest/_f_m_t3.html | Official | 8-byte signature `\x89HDF\r\n\x1A\n`; superblock searched at 0, 512, 1024, 2048...; superblock versions 0-3; EOF address (versions 0+) | Page only partly read (first 100k chars). HDF Group BSD-style license for spec text; facts only. |
| https://huggingface.co/osanseviero/keras-conv-mnist (file `tf_model.h5`) | Sample | Legacy h5 fingerprint | apache-2.0 per model card. |

## Versions
| Format version | Producer versions | Differences from previous | Samples |
| --- | --- | --- | --- |
| Legacy HDF5 (`.h5`/`.hdf5`) | Keras 1/2, tf.keras; sample: keras_version "2.5.0", backend "tensorflow" | Root attrs `model_config`, `training_config`, `keras_version`, `backend`; groups `model_weights`, `optimizer_weights` (`legacy_h5_format.py:47-71`). Missing `keras_version` is treated as "1" (`:353`) | HF `tf_model.h5` |
| Weights-only legacy h5 (`save_weights` to `.h5`) | same | No `model_weights` wrapper: `layer_names` attr and layer groups sit at the root (Netron handles both, `keras.js:326-380`) | none yet |
| Native `.keras` zip | Keras 3.x (`saving_lib.py`), and a same-named layout in tf-keras (`tf_keras/saving/saving_lib.py:48-51`); the Keras 2.x release that introduced it is not confirmed | `metadata.json` holds `keras_version`, `date_saved` (`saving_lib.py:146-150`) | none local |
| Keras 3 variable store naming | Older Keras 3 used top-level `_layer_checkpoint_dependencies` instead of `layers` (reader maps it, `saving_lib.py:1384-1385`; Netron `keras.js:147`) | rename only | none |
| Sharded weights `.weights.json` + `*_NNNNN.weights.h5` | newer Keras 3 (version not determined) | JSON `{"metadata": {"total_size": N}, "weight_map": {path: shard file(s)}}` (`saving_lib.py:1516-1519,1567-1573`) | none |
| Keras directory (`zipped=False`) / Orbax checkpoint | Keras 3 | Not a single file; same members unzipped (`saving_lib.py:111-119`, `saving_api.py:173-175,377`) | none |

## Samples
| File | sha256 | Size | Version | Source | License | Produced by (tool + command) |
| --- | --- | --- | --- | --- | --- | --- |
| `tf_model.h5` (HF `osanseviero/keras-conv-mnist`, repo commit 671e0cdc5040) | HF-reported LFS oid `331f95518683132a476d6f75d245b7d61a31de50d3654b1b21fa8b75f105c4be` (not recomputed; only 8 KiB downloaded) | 454472 bytes | legacy HDF5, superblock v0, keras 2.5.0, tensorflow | https://huggingface.co/osanseviero/keras-conv-mnist/resolve/main/tf_model.h5 | apache-2.0 (model card) | Keras 2.5.0 `model.save` (from the file's own attrs); Sequential Conv2D/MaxPool/Dense MNIST |
| local samples | - | - | - | `find` for `*.h5 *.hdf5 *.hd5 *.keras` under PKG/tests found none | - | - |

Small samples are easy to generate with Keras itself (a 2-layer model: `model.save("m.keras")`, `m.h5`,
`save_weights("m.weights.h5")`); not done in this pass (no framework installed, nothing downloaded beyond the 8 KiB).
Other public candidates seen on HF but not fetched: `RinKana/tinybert-financial-qa-keras-v1` (`qa_transformer.keras`, 62 MB, too big for this pass).

## Schema and family
- Schema: none for the container fields; HDF5 is covered by the official HDF Group format spec (prose, not machine schema). `config.json` / `model_config` is a recursive `{class_name, config, [name], [inbound_nodes]}` JSON convention with no JSON Schema; Netron's `keras-metadata.json` (MIT) lists layer types/attributes and could seed a layer table (shippable as facts, not copied). No shippable `.proto`/`.fbs`.
- Netron reader: yes (`source/keras.js`, `source/hdf5.js`).
- Family (§4 catalog): no row fits fully, so `none(HDF5 hierarchical container; .keras = zip of JSON + HDF5 member)`. Nearest templates: `lazy/zip` + `lazy/json` for `.keras` (children: `config.json`, `metadata.json`, `model.weights.h5`, `assets/*`), and `lazy/gguf` only as a "tensor table + data" analogy for the HDF5 side. A new `lazy/hdf5` is needed (TASK-18.1); Keras then adds a view/claim on top (names, shapes, dtypes from HDF5 datasets; graph from JSON).

## Identification
- Magic / signature: HDF5 `89 48 44 46 0D 0A 1A 0A` at offset 0 (`hdf5.js:13`; spec: may also appear at 512, 1024, 2048... after a user block). Checked on the sample (E4, see Inferences). `.keras`: zip magic `PK\x03\x04`, then members named exactly `metadata.json`, `config.json`, `model.weights.h5` (`saving_lib.py:188-203`); Keras itself decides by `.keras` extension + `zipfile.is_zipfile` (`saving_api.py:170`).
- Cheap structural checks (<=4 KiB head, optional tail), HDF5 superblock v0 as seen on the sample: byte 8 = superblock version, size-of-offsets/lengths at 0x0D/0x0E (both 8), group leaf K at 0x10 (4), internal K at 0x12 (16), base address at 0x18 (0), EOF address at 0x28 must equal the file size (sample: 0x6EF48 = 454472 = Content-Length). Keras discriminators inside the first 4 KiB of a legacy file: attribute names `model_weights`, `optimizer_weights`, `keras_version`, `backend`, `model_config`, `training_config` and a JSON string starting `{"class_name":` (found at offsets 720-2136 of the sample). For `.weights.h5` / the zip member: groups `layers`/`_layer_checkpoint_dependencies`/`optimizer`/`vars` rather than attributes; `.keras` zip needs the central directory in the last 64 KiB (zip parser exists).
- Distinguish from: other HDF5 users (pparse must not claim all HDF5 as Keras). Netron's own rule: HDF5 file whose root `CLASS` attribute is not `hickle` (`keras.js:13-14`), name `parameter.h5` goes to a different reader, `*.weights.h5` goes to the weights reader (`:15-21`). Other HDF5 model files: Caffe snapshots (TASK-18.1 note), MATLAB v7.3 `.mat`, NetCDF4, Hickle. Other zips: PyTorch zip (`data.pkl`), `.nemo`, `.npz`. `.json` configs: tfjs `model.json`, MXNet symbol JSON (`keras.js:25-27` excludes MXNet-like JSON).
- Probe design: Rank.MAGIC for the HDF5 signature only as "HDF5 container"; Keras claim at Rank.STRUCTURE after reading the root attrs/groups (needs the HDF5 parser, or a cheap byte search for `model_config`/`keras_version` strings as weak signals in the first 4 KiB); `.keras` claimed by zip member names (scanner `Claim` by name, like other companion-file sets); extension is only a weak signal (`.h5`, `.hdf5`, `.keras`, `.weights.h5`).

## File map
Not covered in breadth pass (only the sample's head was read: HDF5 superblock at 0x00-0x37, root symbol-table entry at 0x38-0x5F, root object header at 0x60 with 7 messages, B-tree `TREE` at 0x88, local heap `HEAP` at 0x2A8; the attribute strings at 0x2D0+ and model_config JSON at 0x858; evidence E3, Phase B must build the full map).

## Structures
Facts stated by sources, unconfirmed unless noted.
- `.keras` zip (writer `saving_lib.py:187-241`): members `metadata.json` (JSON, keys `keras_version`, `date_saved` formatted `%Y-%m-%d@%H:%M:%S`), `config.json` (serialized model dict), `model.weights.h5`, optional `assets/...`. Members are written with `ZipFile(fileobj, "w")` with no compression argument (so presumably stored, i.e. the HDF5 bytes are contiguous in the zip: unconfirmed); the reader guards against bombs, implying deflated members are possible (`saving_lib.py:412-465`). Zip64 may apply to large weights (zip64 already supported by pparse).
- `model.weights.h5` / `.weights.h5` (Keras 3): HDF5 file; for each saveable a group `<path>/vars` whose datasets are the variables (`saving_lib.py:1408-1411`); nested paths mirror the object tree (e.g. `layers/<snake_case_class_name[_n]>/vars`, `layers/.../layers/...` for nested models; Netron `keras.js:141-169`). Dataset names under `vars` are the variable keys (index-like; unconfirmed). bfloat16 variables are datasets with attribute `dtype="bfloat16"` (`saving_lib.py:1429,1444-1446`); the raw HDF5 datatype used for them is not stated (open question). Layers correspond to `config.json` layers by order and snake_case class name (`keras.js:121-138`), not by an explicit name field.
- Legacy `.h5` (`legacy_h5_format.py`): root attrs from `saving_utils.model_metadata` (`model_config`, `training_config`, `keras_version`, `backend` as JSON/UTF-8 bytes); group `model_weights` with attrs `layer_names`, `backend`, `keras_version`; per layer group attr `weight_names` and datasets at those names (a name may contain `/` and create subgroups); optional group `optimizer_weights` with `weight_names`. An attribute larger than 64512 bytes is split into `name0, name1, ...` chunks (`:26,295-332`; Netron `keras.js:305-320` joins them). Some Keras forks nest everything under `model/kerasmodel` (`keras.js:288-294`).
- Sharded: `<name>.weights.json` = JSON with `metadata.total_size` and `weight_map` (variable path -> shard filename or list), shards `<base>_NNNNN.weights.h5` in the same directory (`saving_lib.py:1516-1519,1567-1573,1622`).
- `model.weights.npz` (Netron only): zip of `.npy` entries named `__root__`, `layers/...`, `_layer_checkpoint_dependencies/...` (`keras.js:46-49`); origin in Keras source not found in this pass.

## Tensors
- Metadata (name, shape, dtype) lives in HDF5 object headers (dataspace + datatype messages), names in group/attribute strings (`weight_names`) or group paths. Data lives in the same HDF5 file: contiguous (`hdf5.js:220`) or chunked layout (v1 B-tree "Raw data chunk nodes", `hdf5.js:1681-1694`), optionally filtered; Keras's `saving_lib.py` has no `compression`/`chunks` arguments (grep, no hits), so Keras-written files are expected to be uncompressed contiguous datasets (unconfirmed; legacy h5 files saved by h5py defaults likewise). Netron supports only deflate (`hdf5.js:1457`).
- Offsets are absolute HDF5 addresses (base address 0 in practice; Netron rejects non-zero, `hdf5.js:54-56`). For `.keras`, they are relative to the start of the zip member's data (a stored member is a clean child window).
- dtype mapping (decision-2): HDF5 datatype classes -> F32/F16/F64/I8/I16/I32/I64/U8/BOOL come from the HDF5 datatype message (Netron `hdf5.js:~1000-1230` maps float/int classes); BF16 = dataset with attr `dtype=="bfloat16"`; string/variable-length data (vocabularies in assets or `object` arrays) exist (global heap use, `hdf5.js:23`). Quantized (int8/int4/float8) Keras 3 variables: not covered in this pass.
- Layer weights are not self-describing as "kernel"/"bias"; names come from `weight_names` (legacy) or from layer config order (Keras 3).

## Graph
- Graph lives in JSON: `config.json` (zip) or the `model_config` attribute (legacy h5). Shape: `{class_name: "Sequential"|"Functional"|"Model"|<subclass>, config: {name, layers: [...], input_layers, output_layers}}`; each layer `{class_name, config, name, inbound_nodes}`. Netron reads edges via `inbound_nodes` and Keras 3 `__keras_tensor__`/`keras_history` entries (`keras.js:726-729`) and builds a nested sub-graph for any layer that itself has `config.layers` (`keras.js:933`).
- Subgraphs: nested models/Sequential-in-Functional are layers with their own layer list (so graph nesting by recursion). Control flow: none at graph level (RNN/loops are layer internals); subclassed models give an empty/opaque config (`class_name` only, weights still present).
- Op type: layer `class_name` string (Netron `keras-metadata.json` for attributes); no numeric op ids.
- Weights attach to graph nodes by layer name (legacy) or by order/snake_case path (Keras 3). Friction for decision-3: nodes and weights are joined by naming conventions, not references.

## Provenance metadata
`keras_version`, `backend` (e.g. `tensorflow`; sample: "2.5.0", "tensorflow") as root attrs (legacy, sample offsets 840-2104) or in `metadata.json` (`keras_version`, `date_saved`) for `.keras`; `training_config` (optimizer/loss JSON). Layer config names and dtype policy strings in the JSON.

## Companion files and dependencies
- Container dependency: HDF5 parser -> **TASK-18.1** (existing; updated with the Keras need, not duplicated). Zip: exists (`lazy/zip`, zip64 done). JSON: exists (`lazy/json`).
- Companions: `.weights.json` references shard `.weights.h5` files in the same directory; `.keras` has everything inside one zip (plus `assets/` members); weights-only `.h5` may be paired with a separate JSON architecture file (Keras `to_json`; Netron `keras.config.json`, `keras.js:28-30`); `config.json`+`model.weights.h5` directory form.
- Neighbours handled elsewhere: SavedModel (`saved_model.pb`, `keras_metadata.pb`, `variables/`) = TASK-63; TF.js layers model (`model.json` + `group1-shard1of1.bin`, Netron `tfjs.Container`, `keras.js:1339+`) and Keras pickle (`keras.js:455`) are not Keras-written files of today; not planned here.

## Schemas
none shipped. (Candidate: derive a layer-name table from Netron `keras-metadata.json` facts.)

## Inferences
- I1. The sample `tf_model.h5` is an HDF5 file with superblock version 0 and 8-byte offsets/lengths; evidence E3: signature at 0; bytes 0x08-0x0F `00 00 00 00 00 08 08 00`; EOF address field at 0x28 = 0x6EF48 = 454472 equals the file size from the server's `content-length` (redundancy, not a spec read); `TREE` signature at the address 0x88 and `HEAP` at 0x2A8 given by the root symbol-table entry (0x38 onward). Counter-evidence: none seen.
- I2. It is a legacy Keras (tf.keras 2.5.0) model file; evidence E1-E3: attribute names `model_weights`, `optimizer_weights`, `keras_version`, `backend`, `model_config`, `training_config` in the head (offsets 720-1072), value strings "2.5.0", "tensorflow" (offsets 2080, 2104) and a JSON `{"class_name": "Sequential", ...}` at 2136 (E1: plausible text; the attribute-to-value binding is not parsed). Matches `legacy_h5_format.py:47-71`.
- I3. Tail 4 KiB of the sample is raw little-endian float data with no footer (E1: no ASCII strings, float-like byte pattern); consistent with weights stored at the end and no HDF5 trailer (HDF5 has none).
- Not checked: `.keras` zip, `.weights.h5`, sharded files (no local sample; would need Keras installed to generate).

## Open questions / next session
1. Generate small oracle samples with CPU-only Keras 3 + tf-keras (`.keras`, `.h5`, `.weights.h5`, sharded `.weights.json`) and record dtypes incl. bfloat16 and an int8-quantized model; confirm whether `.keras` members are ZIP_STORED and whether datasets are contiguous/uncompressed.
2. Which Keras release first wrote `.keras` (Keras 2.12/2.13?) and which added sharding; not determined from sources read.
3. Where `model.weights.npz` and the `.hd5` extension come from (Netron-only); find the writer or drop them from the ident table. The `ident/extensions.py` ext list should be trimmed to Keras-written extensions plus weak ones.
4. HDF5 minimum needed for Keras files: superblock v0 (legacy) and v2/v3 (h5py with libver latest), v1 object headers + symbol-table groups (sample uses them: v1 B-tree/local heap), v2 headers/link messages for newer files, attribute messages incl. variable-length strings (global heap), contiguous+chunked layouts, deflate/shuffle filters. Decide in TASK-18.1 whether to share work with `hdf5.js` facts.
5. Decide Claim strategy for `.keras` (zip member names) and for HDF5-but-not-Keras files; decide how `config.json` weights are joined (order/snake_case naming, see `keras.js:121-138`) without executing anything.
6. Check decision-1 coverage: HDF5 has free space, B-tree/heap alignment padding, unused superblock extension; expect opaque/padding regions between objects.

## Test vectors
Sample `tf_model.h5` (454472 bytes): signature at 0; superblock v0; EOF field 0x28 = 454472; root object header at 0x60 (v1, 7 messages); `TREE` at 0x88; `HEAP` at 0x2A8; first attr names at 0x2D0 (`model_weights`), `model_config` JSON begins at 0x858 (offset 2136). Expected tensor count / op count not determined (Sequential with 2 Conv2D, MaxPooling2D, Flatten, Dropout, Dense layers per the head of `model_config`). Coverage: not measured.
