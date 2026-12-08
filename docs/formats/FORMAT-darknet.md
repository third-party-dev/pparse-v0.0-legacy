# FORMAT: darknet

Resolution: "darknet" is the Darknet neural-network framework's native model pair: a `.cfg` text file (INI-like network description, one `[section]` per layer) and a headerless-payload binary `.weights` file (small version header, then raw little-endian float32 values in cfg layer order, with no names, shapes or offsets). The layout of the `.weights` payload can only be derived from the `.cfg`. Related Darknet text artifacts that are not model files: `.data` (dataset/names pointers) and `.names` (class labels). TASK-30 already holds a draft implementation plan (YOLOv3 cfg + weights); this doc is the research/evidence input for it and records where the sources disagree with that draft (see "What this doc adds").

Status: identified   Updated: 2026-12-04
(identified = fingerprint check on two public pjreddie sample pairs matched header rules and cfg-derived total size; per-tensor boundaries and everything else not confirmed on bytes)
Blocked: none (cfg is plain text; weights are raw floats; no container). The cfg is required to lay out the weights (companion file), but both are available together in all known distributions.
Producer(s): pjreddie/darknet (original, C), AlexeyAB/darknet (fork, YOLOv4 era), hank-ai/darknet ("Darknet/YOLO" V3+ continuation), converters that emit darknet files (unconfirmed)        Extensions: .cfg, .weights (ident also lists .model, .txt; also `.data`, `.names`, `.conv.<N>` partial weights are related)        Backlog: TASK-30

Priority note: Phase A: status=identified schema=none netron=yes samples=public blockers=none family=Companion-file sets effort=M

## Sources

Access date for all web sources and the local Netron checkout: 2026-12-04.

| Id | Source | Kind | Covers | Notes |
| --- | --- | --- | --- | --- |
| S1 | https://raw.githubusercontent.com/pjreddie/darknet/master/src/parser.c | official (reference implementation of the format) | `read_cfg` (cfg grammar), `parse_network_cfg`, `save_weights_upto`, `load_weights_upto`, per-layer `load_*_weights` / `save_*_weights` (payload order) | Fetched raw; line numbers below are of this fetch. License: see S6. |
| S2 | https://raw.githubusercontent.com/pjreddie/darknet/master/src/utils.c and `src/option_list.c` | official | `strip` (which characters are removed), `fgetl` (line reading), `read_option` / `read_data_cfg` / `get_metadata` (`.data` files with `names=`/`labels=`) | |
| S3 | https://raw.githubusercontent.com/AlexeyAB/darknet/master/src/parser.c (+ `src/version.h`) | official (maintained fork) | Fork's header write/read (`MAJOR_VERSION 0`, `MINOR_VERSION 2`, `PATCH_VERSION 5`), `load_shortcut_weights`, `load_implicit_weights`, `share_layer`, `weights_type` | Successor named in `ident/extensions.py:172`. |
| S4 | https://github.com/hank-ai/darknet (`README.md`, `LICENSE`) | official (continuation of the above) | States `.cfg`/`.weights`/`.names` usage, pre-trained weights, V3+ command line (`darknet_02_display_annotated_images cars.cfg image1.jpg` - weights not on the command line) | Header/payload format of this fork NOT read (see Open questions). License Apache-2.0 (LICENSE file text). |
| S5 | Netron `source/darknet.js` (1021 lines), `source/darknet-metadata.json`, registration `source/view.js:7303` (local checkout `/tmp/claude-1000/s/807194241304/scratchpad/netron`, commit dd82f5d) | third-party reader, validated on real files | cfg reader, weights reader, layer-type handling and shape propagation, per-layer attribute defaults | MIT, Copyright Lutz Roeder (`LICENSE` line 1-3). Facts only. |
| S6 | `LICENSE` of pjreddie/darknet and AlexeyAB/darknet (raw, identical 515-byte text) | licence | "YOLO LICENSE Version 2": "Darknet is public domain" (point 0) | The weights files on data.pjreddie.com carry no separate licence statement that I found (unconfirmed). |
| S7 | `src/thirdparty/pparse/ident/extensions.py:162-175` | project seed | exts `.cfg .model .txt .weights`, maintainer Joseph Redmon, links, "Not actively maintained since 2020", successor AlexeyAB | Same four extensions Netron registers (`view.js:7303`); no contradiction found. Where `.model` comes from is not shown by S1-S5 (open question). |
| S8 | https://data.pjreddie.com/files/yolov3-tiny.weights, `.../tiny.weights`, `.../yolov3.weights` (HTTP HEAD, plus Range reads of the first/last 4 KiB of the first, first 32 bytes of the second) | samples | file sizes and bytes used in the fingerprint check | |

Netron reader: yes, `source/darknet.js`; registered for `.cfg .model .txt .weights` (`view.js:7303`). It matches `.weights` by extension (excluding `.espresso.weights`, `darknet.js:9`) plus a size/header test (`darknet.js:976-992`), and any other file whose first non-comment, non-blank line (within 64 KiB) is `[...]` (`darknet.js:16-33`). It looks for the sibling file with the other extension by basename (`darknet.js:42-60`) and, for a lone cfg, builds the graph without weights.

pparse today: no parser; `lazy/` has no darknet dir and `view/` no darknet.py; ident knows only the extension entry (S7). No local samples: `find` by name for `*.weights`, `*.cfg`, `*darknet*`, `yolo*.cfg` under `tests/data` and `tests/labs` returned nothing.

## Versions

There is no format version byte beyond the 3-int header; the header integers are the *producer's* version.

| Header (major, minor, revision) | Producer | `seen` width | Citation |
| --- | --- | --- | --- |
| (0, 2, 0) | pjreddie `save_weights_upto` writes major=0, minor=2, revision=0, then `seen` as `size_t` (8 bytes on LP64) | 8 | S1 lines 1019-1024 |
| (0, 2, 5) at fork master | AlexeyAB writes `MAJOR/MINOR/PATCH_VERSION` as `int32_t` x3, then `seen` as `uint64_t` | 8 | S3 `parser.c:1993-2000`, `version.h:1-3` |
| (0, 1, 0) and older | earlier pjreddie files (real sample, see Samples) | 4 | S1 reader lines 1237-1241; confirmed on bytes (E3, see Inferences) |
| major > 1000 or minor > 1000 | "transposed" files; only affects `[connected]` weights (`transpose_matrix`) | 4 in pjreddie, 8 in AlexeyAB/Netron (they disagree, see below) | S1 lines 1098-1104, 1243; S3 `parser.c:2260,2274` |

Reader rules, as the sources state them:

- pjreddie: `seen` is read as `size_t` iff `(major*10 + minor) >= 2 && major < 1000 && minor < 1000`; otherwise as a 32-bit `int` (S1 lines 1236-1241).
- AlexeyAB: 8 bytes iff `(major*10 + minor) >= 2` (no `<1000` test), else 4 bytes (S3 `parser.c:2260-2271`). Netron uses the AlexeyAB rule and rejects transposed files outright (`darknet.js:985-990`, only the non-transpose branch returns a reader). The three readers therefore disagree for transposed headers; transposed files are not expected to be common.
- `revision` is read but never used by any of the three readers (S1:1235, S3:2259, S5 `darknet.js:983`).
- pjreddie's `seen` is a `size_t`, so its width is host-dependent: a 32-bit build writing "0.2.0" would emit a 4-byte `seen` while readers expect 8. Not checked on any sample; the file size modulo 4 cannot detect this (both widths are multiples of 4), only the cfg-derived total can (open question).
- Byte order: all readers use host order; known samples are little-endian (E3 below). No big-endian sample known.

AlexeyAB/hank-ai add layer types that carry weights (`[shortcut]` with `weights_type`, `[implicit]`, `share_index` convolutions, `[conv_lstm]`, etc.): S3 `parser.c:2280-2323` (reader loop), `load_shortcut_weights:2212`, `load_implicit_weights:2227`. Layers with `dontload=1` are skipped by every reader (S1:1248, S3:2276+).

## Samples

No local samples. Public, from the original author; nothing downloaded in full (Range reads only, total about 8 KiB of weights bytes plus two small cfg files).

| File | sha256 | Size | Version | Source | License | Produced by |
| --- | --- | --- | --- | --- | --- | --- |
| yolov3-tiny.weights | whole file not hashed (ETag `3bcd6b390912c18924b46b26a9e7ff53`; first-4 KiB slice sha256 `34655729c8f5b2a1107f4f6e85c4529c8d806e74359ff56cf56d1cd68cacac4e`, last-4 KiB slice `35e2a3c003d9e76b87d92db491d1af0edce80f6bb6e0d3896fe372299e061512`) | 35,434,956 B (HTTP Content-Length) | header (0,2,0), seen=32013312 | https://data.pjreddie.com/files/yolov3-tiny.weights | unconfirmed (see S6) | pjreddie/darknet `darknet`, COCO-trained |
| yolov3-tiny.cfg | 84eb7a675ef87c906019ff5a6e0effe275d175adb75100dcb47f0727917dc2c7 | 1,915 B | n/a | https://raw.githubusercontent.com/pjreddie/darknet/master/cfg/yolov3-tiny.cfg | public domain (S6) | hand-written cfg, shipped in repo |
| tiny.weights | whole file not hashed | 4,185,968 B (Content-Length) | header (0,1,0), u32 seen | https://data.pjreddie.com/files/tiny.weights | unconfirmed (see S6) | pjreddie; ImageNet "tiny" classifier |
| tiny.cfg | 54732dd230c45c22b5a6fe392274d1cbd9e6147bf6640fe76559d5f4bc3c41bf | 148 lines | n/a | https://raw.githubusercontent.com/pjreddie/darknet/master/cfg/tiny.cfg | public domain (S6) | as above |

Other public candidates, sizes from HTTP HEAD, not downloaded: yolov3.weights 248,007,048 B (matches the draft plan's number), yolov2-tiny-voc.weights 63,471,556 B, AlexeyAB release `yolov4-tiny.weights` 24,251,276 B (https://github.com/AlexeyAB/darknet/releases/download/darknet_yolo_v4_pre/yolov4-tiny.weights; expected fork header, unchecked). `tiny.weights` (4 MB) is the one public weight file under the 5 MB budget; it has no `[connected]` or `[route]` layers (cfg section counts: 16 convolutional, 4 maxpool, 1 avgpool, 1 softmax, 1 net), so synthetic cfg+weights pairs are needed for connected/route/shortcut coverage. Small test pairs can be generated by hand (cfg text + header + `arange` floats) without running Darknet, which is what the draft plan's D4 decides.

## Schema and family

- Schema: none. The cfg grammar and the weights layout are defined only by the C code (S1/S3). There is no `.proto`/`.fbs`/XSD. Netron's `darknet-metadata.json` lists layer attributes with defaults (MIT; facts only, not a shippable schema of the binary).
- Netron reader: yes (`source/darknet.js`, `source/darknet-metadata.json`).
- Family (SKILL §4): "Companion-file sets" (a text description claimed together with a headerless binary payload by name; the `.weights` payload is laid out by the companion). Parsers/patterns to copy: scanner `Claim` (`lib/identify.py`) for the pairing, and `lazy/safetensors` (`safetensors.index` shard members, nested extraction through `ctx._descendants`) for a root that depends on a second file. TASK-30's draft plan already follows these patterns. No darknet parser exists in PKG.

### What this doc adds to the TASK-30 draft plan

The draft plan's §4 states Darknet rules "exactly"; the sources disagree in four places, and one real-file check adds a new case:

1. `strip`: pjreddie removes only space, tab and `\n` (S2 `utils.c:302-313`), not `\r`. The draft says it also removes `\r`. Netron removes all `\s` including `\r` (`darknet.js:933`), so CRLF cfgs are accepted by Netron but leave a trailing `\r` in values for pjreddie. AlexeyAB's `strip` not read.
2. A cfg line without `=`: pjreddie prints "Config file error line N, could parse" and continues (S1 line 916, `read_cfg`); it is not fatal. Netron raises (`darknet.js:961-963`). The draft says "an error in Darknet". Also an option line before any `[section]` dereferences a null `current` in pjreddie (S1 `read_cfg`, default branch, `current->options`), i.e. undefined behaviour; Netron raises on it (`darknet.js:957`).
3. `seen` width rule differs between pjreddie (needs `major<1000 && minor<1000`) and AlexeyAB/Netron (only the `>=2` test): see Versions.
4. Weight dimension order: Netron labels the conv `weights` tensor `[c/groups, n, size, size]` (`darknet.js:141`), the draft says `[n, c/groups, size, size]`. The element count is identical in both; which axis order matches memory is unconfirmed here (the C loader just freads `c/groups*n*size*size` floats, S1:1170-1171, 1204). Phase B should settle it with one conv layer and a known-output check.
5. New real-file evidence: the Darknet `tiny.weights` sample has header (0,1,0) and a 4-byte `seen` (total size 16 + 4x1,046,488), confirming the `u32` branch on bytes; draft plan §4.2 already lists it, now with evidence.

## Identification

- Magic / signature: none for either file. `.weights` starts with three little-endian int32 (E3 on two samples: `00 00 00 00 | 02 00 00 00 | 00 00 00 00` and `00 00 00 00 | 01 00 00 00 | 00 00 00 00`), then 4 or 8 bytes of `seen`, then float32 payload. The cfg is text whose first non-blank non-comment line is `[net]` or `[network]` (S1 `parse_network_cfg` line 753, `is_network` lines 736-739; Netron only requires any `[...]` first line, `darknet.js:22-27`).
- Cheap structural checks (head <= 4 KiB): weights: `major, minor, revision` are small non-negative ints (samples: 0,2,0 and 0,1,0; sources imply < 1000 or the transposed >1000 form); after the header, `(file_size - header_size) % 4 == 0` (E3: both samples; yolov3-tiny: 35,434,956 - 20 = 35,434,936 = 4 x 8,858,734). With the cfg: file size must equal `header_size + 4 x sum(layer tensors)` exactly (Netron enforces this, `darknet.js:775` and `1005-1009`; E3 on both samples, see Inferences). First tail 4 KiB check adds nothing beyond "ends in float data" (the last tensor is plain float32, no footer, E1).
- cfg: head is text; stripped lines start with `[`, `#`, `;` or `key=value`. A `.cfg` is far too common to claim on extension: Netron explicitly rejects Python `setup*.cfg` content (`darknet.js:930-946`), and any INI file starts with `[`.
- Distinguish from: HDF5 `.weights.h5` (Keras; magic `\x89HDF\r\n\x1a\n`, unconfirmed here), Apple Espresso `*.espresso.weights` (Netron skips it by name, `darknet.js:9`; its header was not read), other `.weights` files by unrelated tools, any INI/`setup.cfg`. `.txt` and `.model` in ident are the generic text names Netron lets through only if the content starts with `[...]`.
- Probe design: cfg: Rank.STRUCTURE only if the first section is `[net]`/`[network]` and a known layer section follows within the head; Rank.EXTENSION is too weak. weights: Rank.EXTENSION on `.weights` alone, upgrade to STRUCTURE only through the claim (cfg present and size equal), because the header carries no signature (mostly zeros). Weak signals: ext `.weights`, size%4 after a 12 + {4,8} header, header ints < 1000, float values finite and of normal magnitude. Pairing signal: same stem (`yolov3.cfg` + `yolov3.weights`), as Netron does (`darknet.js:42-60`).

Fingerprint check (2026-12-04): see "Inferences".

## File map

Not covered in breadth pass beyond the shape the sources state (all marked unconfirmed except where the Inferences cite a check).

Weights file:

| Offset | Length | Name | Type/Encoding | Evidence | Parsed? |
| --- | --- | --- | --- | --- | --- |
| 0 | 12 | major, minor, revision | 3 x int32 LE | E3 (two samples) | no |
| 12 | 4 or 8 | seen (images seen in training) | u32 if `(major*10+minor) < 2`, else u64 | E3 (two samples, both widths) | no |
| 16 or 20 | 4 x N | payload: per-layer float32 tensors in cfg order, no padding, no footer | float32 LE | E3 for the total (two samples); per-tensor boundaries unchecked | no |

cfg file: single text region; sections `[net]` then layers in order; layer index `i` is the i-th section after `[net]` (S1 `parse_network_cfg`; Netron numbers layers the same way, `darknet.js:204-212`, unconfirmed on bytes).

## Structures

Unconfirmed, source-stated only.

Payload per layer (order within a layer, all float32), S1 lines 967-976 (save) and 1164-1210 (load), S3 `parser.c:2160+`:

| Layer type | Tensors in file order | Notes |
| --- | --- | --- |
| `convolutional` (also `deconvolutional`) | biases[n]; if `batch_normalize` and not `dontloadscales`: scales[n], rolling_mean[n], rolling_variance[n]; weights[n*(c/groups)*size*size] | `numload` can reduce n on load (S1:1170). Netron adds `[c/groups, n, size, size]` ordering (see above). |
| `connected` | biases[outputs]; weights[outputs*inputs]; if batch_normalize: scales, mean, variance | Order differs from convolutional: weights before BN stats (S1:1098-1111, `save_connected_weights` S1:998-1003). `transpose` flag (header major/minor > 1000) transposes weights on load. |
| `batchnorm` | scales[c], mean[c], variance[c] | S1:1122-1126. |
| `local` | biases[outputs]; weights[size*size*c*n*locations] | S3 `parser.c:2340-2346`. |
| `rnn`, `gru`, `lstm`, `crnn`, `conv_lstm` | nested `connected`/`convolutional` blocks in a fixed order | S1:1259-1290, S3:2295-2330; order not transcribed here. |
| `shortcut`, `route`, `upsample`, `maxpool`, `yolo`, `region`, `softmax`, ... | none (AlexeyAB: shortcut has weights iff `weights_type` set, `nweights > 0`) | S3 `parser.c:2283`. |
| any layer with `dontload=1` | none | S1:1248. |

Shape propagation (needed for byte counts): Netron's implementation `darknet.js:274-300` (convolutional: `pad ? size>>1 : padding`, `stride_x/stride_y` overriding `stride`, `groups`), route/shortcut/upsample/maxpool at `darknet.js:375-412, 604-612, 686-747`. Netron's reader raises on any layer it cannot size (its `infer` flag), so it is a usable reference for which layer types change channel counts. Unconfirmed by byte-level work beyond the total checks below.

cfg grammar (S1 `read_cfg` 891-923, S2 `strip` 302-313, `fgetl` 335+): lines read with arbitrary length; `strip` removes space/tab/`\n` anywhere in the line; first character then decides: `[` starts a section (the whole stripped line is the type, e.g. `[convolutional]`), `\0`/`#`/`;` ignored, else `key=value` split at the first `=` (S2 `read_option`, `option_list.c:52+`). Key lookup (`option_find`) walks the list; which duplicate wins was not read (the draft plan says first-wins: unconfirmed here).

## Tensors

- Metadata: none in the weights file; names/shapes/dtypes come entirely from the cfg plus the layer-type rules above. Tensor naming is a convention to choose (`<layer>.<biases|scales|rolling_mean|rolling_variance|weights>`, as in the draft plan, Netron uses `biases`, `scale`, `mean`, `variance`, `weights`, `darknet.js:121-123`).
- Data: in the `.weights` file, immediately after the header, contiguous; offset of each tensor = header size + 4 x (sum of the float counts of all earlier tensors). No alignment, no padding.
- dtype: always float32 (`fread(..., sizeof(float), ...)`, S1; Netron `TensorType('float32')`, `darknet.js:116`). Registry name `F32`. No quantized or packed layouts found in S1/S3 for the weights file (the `binary`/`xnor` convolution paths in S1:934-957 and 1134-1160 are commented out of the active save/load, S1:960-962 and 1165-1167; the extra `mean` float and bit-packed branch there is dead code in the reference loader). Conversion tools (`fuse_conv_batchnorm`, S3 `load_network_custom`) act in memory, not in the file.
- Streaming: the AlexeyAB loader breaks out of the layer loop on `feof` and warns "Unexpected end of wights-file" (S3 `parser.c:2277-2279, 2351`), so truncated weight files are tolerated by the reference fork; Netron's `validate()` instead rejects any size mismatch (`darknet.js:1005`).

## Graph

Not covered in breadth pass beyond the following source-stated facts.

- Nodes are cfg sections in file order after `[net]`; the layer type is the section name (`conv`/`convolutional`, `max`/`maxpool`, `conn`/`connected`, `soft`/`softmax`, `deconv`/`deconvolutional`, ... S1 `string_to_layer_type`, lines containing the names listed there; Netron `darknet.js:274-780`, 45 `case` labels). Attributes are the cfg `key=value` strings.
- Edges: implicit sequential (layer i takes layer i-1's output, input of layer 0 is the `[net]` input `width x height x channels`, or `inputs`), except `route layers=a,b,...` (concatenate outputs of listed layers; negative = relative to current), `shortcut from=k` (add output of layer k; `from` can be negative), `[yolo]`/`[region]`/`[detection]` as outputs (Netron `darknet.js:219-272, 686-780`). No explicit tensor names, no subgraphs, no control flow. A single feed-forward DAG with skip connections; plain `[net]` options (`batch`, `learning_rate`, `max_batches`, `policy`, ...) are training state and are not graph data.
- Graph I/O: input from `[net]`, outputs are the last layer(s) and `[yolo]`/`[region]` heads (Netron makes the output the last layer, unverified).
- The cfg can also carry `$name` variable references to `[net]` keys (Netron substitutes them, `darknet.js:87-93` and `188`); pjreddie's parser support for this was not checked.

## Provenance metadata

None in the cfg except what the author writes in comments (the sample cfgs have `# Testing` / `# Training` batch comments). The weights header's (major, minor, revision) identifies the producer build family (0.2.0 = pjreddie writer; 0.2.5 = AlexeyAB master, unconfirmed against a real fork sample); `seen` is the training image counter (E1: 32,013,312 in yolov3-tiny, 204,472,320 in tiny, plausible magnitudes). hank-ai V3+ header not checked.

## Companion files and dependencies

- Required companion: the `.cfg` for a `.weights` file (and vice versa for the interesting data). Linking convention: same stem (Netron `darknet.js:42-60`); Darknet itself takes both on the command line (S4 README: `... yolov4-tiny.cfg yolov4-tiny.weights ...`; hank-ai V3+ takes only the cfg in the example shown, so its weights lookup is unknown).
- Optional: `.names` (class names; `names=`/`labels=` in a `.data` file, S2 `get_metadata`, `option_list.c:35-50`), `.data` (dataset config in the same `key=value` syntax).
- Containers: none, no `pparse-cont` task needed. Partial weights written by the `partial` command (`save_weights_upto(net, outfile, max)`, `examples/darknet.c:184-188`, `:488`), often named `*.conv.<N>`, have the same layout truncated after the first N layers (extension pattern not confirmed in a source here).
- Extension pairing for ident: `.cfg` is the only extension with a real false-positive risk (see Identification).

## Schemas

None to ship; no schema exists.

## Inferences

| Claim | Evidence | Counter-evidence checked |
| --- | --- | --- |
| `.weights` header is `<iii` then `seen` of 8 bytes for (0,2,0) and 4 bytes for (0,1,0), payload float32 LE | E3: for yolov3-tiny.weights (0,2,0; bytes `00000000 02000000 00000000` then `007ce801 00000000` = seen 32,013,312) the cfg-derived float count 8,858,734 gives 20 + 4x8,858,734 = 35,434,956 = HTTP Content-Length exactly; for tiny.weights (0,1,0; bytes `00000000 01000000 00000000 0000350c` = u32 seen 204,472,320 LE) the cfg-derived count 1,046,488 gives 16 + 4x1,046,488 = 4,185,968 = Content-Length exactly. A wrong seen width (+/-4) would have broken one equality | The cfg-derived layout was computed by my own script from S1/S5 rules (scratchpad `darknet_layout_check.py`, not part of PKG); only the totals were checked, not per-tensor boundaries. Both samples are little-endian only. The totals also agree with the draft plan's numbers |
| Tensor order within a conv layer is biases, scales, rolling_mean, rolling_variance, weights | S1 source (reference writer/reader); E1 on bytes: in the first 4 KiB of yolov3-tiny.weights the 16-float slots after the header read as biases (-9.77..1.32), scales (1.18..6.57, all positive), mean (-1.06..0.41), variance (0.013..0.82, all strictly positive), as BN statistics should | Only layer 0 of one file, positivity of variance/scales is plausibility, not proof; tensor boundaries elsewhere unchecked |
| First 12 bytes read as `<iii` and `revision` is ignored by readers | S1, S3, S5 all discard it | none |
| `.cfg`: `[net]` first, layers = following sections in order | S1:753; Netron `darknet.js:181-184` | Netron accepts any first section type when matching but raises in `Graph` if not `net`/`network` |

Negative findings: none (no mismatch). The pjreddie `size_t` host-dependence of `seen` was not tested (needs a 32-bit-build sample).

## Open questions / next session

- Which axis order does the conv `weights` tensor have in memory: `[n, c/groups, size, size]` (draft plan) or Netron's label `[c/groups, n, size, size]`? Check with one conv layer (generated cfg/weights, known `arange` input, framework-free numpy conv, or the layout code in `convolutional_layer.c`/`gemm`, which was not read).
- Duplicate-key resolution in `option_find` (draft plan says first wins) and the `$var` substitution in cfg: read `option_list.c` fully.
- hank-ai/darknet V3+: does it write the same header (and what revision), and does a weights file still need the cfg by name? Not read.
- Real 32-bit-build or `.conv.N` (partial) samples; AlexeyAB-fork weights with `[shortcut] weights_type` or `share_index`.
- Which AlexeyAB `.cfg` options change weights layout beyond those listed (compare the S3 layer-parsing functions systematically).
- Where `.model` as a Darknet extension (S7) comes from; no source shown.
- Per-tensor boundary verification: needs a model with a known per-layer reference (e.g., ONNX conversion of tiny.weights/yolov3-tiny.weights) or a synthetic pair; the 4 MB `tiny.weights` is the only public sample within the 5 MB budget.
- Transposed (`major > 1000`) files: any real sample, and resolution of the pjreddie/AlexeyAB `seen`-width disagreement.

## Test vectors

Per sample (all unconfirmed beyond the two size equalities):

| Sample | Header | seen | data_start | layers | Expected payload floats | Expected total size |
| --- | --- | --- | --- | --- | --- | --- |
| yolov3-tiny.weights + yolov3-tiny.cfg | (0, 2, 0) | 32,013,312 (u64) | 20 | 24 sections after `[net]` | 8,858,734 | 35,434,956 (matches Content-Length) |
| tiny.weights + tiny.cfg | (0, 1, 0) | 204,472,320 (u32) | 16 | 22 sections after `[net]` | 1,046,488 | 4,185,968 (matches Content-Length) |

First conv of yolov3-tiny (BN, 16 filters, 3x3 on 3 input channels): payload floats 16 + 3x16 + 16x3x3x3 = 496 (derived, E3 only for the sum); coverage target 100 % of the weights file by tensor spans, 0 opaque bytes.
