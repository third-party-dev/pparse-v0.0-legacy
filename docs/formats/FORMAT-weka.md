# FORMAT: weka

Status: researched   Updated: 2026-12-04
(researched = from sources only, nothing confirmed on bytes)
Blocked: needs pparse-cont: Java serialization (TASK-18.9)
Producer(s): Weka 3.x (`weka.gui.explorer.ClassifierPanel` save, `weka.core.SerializationHelper.write/writeAll`, CLI `-d`)   Extensions: `.model` (also `.model.gz`), related `.bsi`, `.koml`, `.xstream`, `.xml`; datasets `.arff` / `.arff.gz`   Backlog: TASK-70

Resolution of the task name: "weka" is the Weka machine-learning toolkit (University of
Waikato, Java, GPL-3). The *model* artifact is a Java Object Serialization stream (`AC ED 00 05`):
the Explorer and `SerializationHelper` write the Java object of the trained scheme with
`ObjectOutputStream`, and the Explorer appends a second object, the training header
(`Instances`, string-free), in the same stream. It can be gzip-wrapped (`GZIPInputStream`
is applied when the file name ends in `.gz`). `ident/extensions.py` has one statement that
the sources contradict: its note "Serialization format: Java serialized .model / .arff
files" is wrong for `.arff`. ARFF is a plain-text dataset format (`@relation`, `@data`
tokens, `Instances.java:92,95`; loader `ArffLoader.java`), not a serialization, so it is
not a model file and not Java serialization; it needs no model parser. Serialized
datasets are a separate extension, `.bsi` ("binary serialized instances",
`Instances.java:89`), which is again a Java stream. The ident link
`https://github.com/Waikato/weka-3-8` returns 404; the mirrors are `Waikato/weka-3.8` and
`Waikato/weka-trunk` (both "no longer updated", last push 2022-08-10, GitHub API) and
`Waikato/weka` (default branch `main`). `.model` is a very common extension (shared with 15
other ident entries: bigdl, cntk, darknet, keras, lasagne, lightgbm, numpy, onnx, pickle,
pytorch, sentencepiece, sklearn, tensorrt, tflite, xgboost), so identification must be by
magic, not extension.

Does pparse need a Java-serialization container parser? Yes. A Weka `.model` is nothing
but a Java serialization stream (optionally behind gzip, which pparse already parses), and
pparse has no Java-serialization parser (`lazy/` has bzip2, flatbuffers, gguf, gzip, json,
om, onnx, pickle, protobuf, pytorch, safetensors, sevenzip, tar, xml, xz, zip; no `java`).
The same parser would also serve `.bsi`, Weka's other `.model`-like artifacts (clusterers,
filters), the legacy BigDL `.model` (FORMAT-bigdl.md:39,128) and DL4J `preprocessor.bin` /
`objects/*` members (FORMAT-dl4j.md:144). A Weka-specific layer on top is optional.

Priority note: Phase A: status=researched schema=official netron=yes samples=none blockers=container:Java serialization family=none(Java object serialization stream) effort=M

## Sources
Access date for all: 2026-12-04. Upstream Weka source = `https://raw.githubusercontent.com/Waikato/weka-3.8/master/weka/src/main/java/weka/...` (mirror, frozen 2022-08-10). Weka license: GPL-3 or later (header at `SerializationHelper.java:3-4`); facts only used here.

| Source | Kind | Covers | Notes |
| --- | --- | --- | --- |
| Netron `source/weka.js` (local checkout dd82f5d, 252 lines) | RE reader, marked "Experimental" (line 2) | Match: file >= 5 bytes and first two bytes `AC ED` (weka.js:9-20), then `java.io.InputObjectStream` constructor requires length >= 5, signature `AC ED`, version `0x0005` (weka.js:46-63). Reads only `TC_OBJECT` (0x73) / `TC_STRING` (0x74) at top level (weka.js:69-86), class descriptors `TC_CLASSDESC` / `TC_REFERENCE` (handle base `0x7e0000`, line 95) / `TC_NULL` / `TC_PROXYCLASSDESC` (returned as null, line 130) (weka.js:88-135). `_classData` (the object field data) is entirely commented out (weka.js:137-181), and `open()` always throws `Unsupported type '<class>'` (weka.js:28-31). Registered for `.model` only (`view.js:7341`). | MIT. It only recognises the stream and the root class name. It does not read gzip, fields, arrays, block data, `TC_ARRAY`, `TC_ENUM`, long strings or a second root object. Not a usable parser. |
| Java Object Serialization Specification, "Object Serialization Stream Protocol" `https://docs.oracle.com/en/java/javase/21/docs/specs/serialization/protocol.html` | Official spec | Grammar and constants: `STREAM_MAGIC = 0xaced`, `STREAM_VERSION = 5`, `TC_NULL 0x70`, `TC_REFERENCE 0x71`, `TC_CLASSDESC 0x72`, `TC_OBJECT 0x73`, `TC_STRING 0x74`, `TC_ARRAY 0x75`, `TC_CLASS 0x76`, `TC_BLOCKDATA 0x77`, `TC_ENDBLOCKDATA 0x78`, `TC_RESET 0x79`, `TC_BLOCKDATALONG 0x7A`, `TC_EXCEPTION 0x7B`, `TC_LONGSTRING 0x7C`, `TC_PROXYCLASSDESC 0x7D`, `TC_ENUM 0x7E`, `baseWireHandle = 0x7E0000`, flags `SC_WRITE_METHOD 0x01`, `SC_BLOCK_DATA 0x08`, `SC_SERIALIZABLE 0x02`, `SC_EXTERNALIZABLE 0x04`, `SC_ENUM 0x10` (fetched and grepped locally; Oracle docs, copyright Oracle, facts only). | The authoritative schema for the container. Prior versions of the spec are identical for the constants used here (unconfirmed). |
| Weka `core/SerializationHelper.java` | Official source | `write(stream, o)`: `BufferedOutputStream` -> `new ObjectOutputStream` -> `writeObject(o)` (lines 207-219), no gzip. `writeAll(stream, Object[])`: same stream, `writeObject` per element (239-252). `readAll` loops `readObject` (390-399). `getObjectInputStream` wraps `BufferedInputStream` in an `ObjectInputStream` subclass with Weka package class-loader awareness (322-345). | `SerializationHelper` itself never applies gzip. |
| Weka `gui/explorer/ClassifierPanel.java` | Official source | `MODEL_FILE_EXTENSION = ".model"` (153); save: append `.model` if absent, wrap in `GZIPOutputStream` if the name ends in `.gz`, `writeObject(classifier)` then `writeObject(trainHeader.stringFreeStructure())` if non-null (2802-2820); load: `GZIPInputStream` if the name ends in `.gz`, `readObject()` as `Classifier`, then try a second `readObject()` as `Instances` header, ignoring failure (2865-2875). | Observation: because save appends `.model` when the name does not end in `.model`, the gzip branch on save is reachable only for names ending in `.gz` AND `.model`, which cannot both be the final suffix; gzip is thus practically a load/CLI/API matter (`x.model.gz`), unconfirmed on real files. |
| Weka `core/Instances.java`, `converters/ArffLoader.java` | Official source | `FILE_EXTENSION = ".arff"` (83), `SERIALIZED_OBJ_FILE_EXTENSION = ".bsi"` (89), `@relation` / `@data` (92, 95); `ArffLoader` extensions `.arff` and `.arff.gz` (`FILE_EXTENSION_COMPRESSED`, lines 64-65, 1120). `Instances.serialVersionUID = -19412345060742748L` (80). | ARFF is text, with optional gzip. |
| Weka `core/xml/XMLSerialization.java`, `KOML.java`, `XStream.java` | Official source | Alternative serializations: XML with root element `object` and DTD attributes `name`, `class`, `primitive`, `array`, `null`, `version` (XMLSerialization.java:114,117,123,144,167-180); KOML (`FILE_EXTENSION = ".koml"`, KOML.java:50, loaded via reflection of `fr.dyade.koala.xml.koml` classes, 62,125) and XStream (`".xstream"`, XStream.java:54), both needing third-party jars. | Optional formats; not what the Explorer produces by default. No sample seen. |
| Weka wiki "Serialization" `https://waikato.github.io/weka-wiki/serialization/` | Official docs | Explorer serializes classifier and training header together; `SerializationHelper.write/read` and `writeAll/readAll`; `-d` CLI option stores header (developer version). | Does not mention gzip, `.model` as required, XML, KOML or `.bsi`. |
| `tcalmant/python-javaobj` (GitHub) | Third-party reader (reference/oracle) | Python reader of Java serialization streams. Apache-2.0 (GitHub API). | Out-of-tree oracle only; do not vendor. |
| `NickstaDB/SerializationDumper` (GitHub) | Third-party dumper (reference/oracle) | Human-readable dump of a stream. MIT (GitHub API). | Out-of-tree oracle only. |

## Versions
| Format version | Producer versions | Differences from previous | Samples |
| --- | --- | --- | --- |
| Java stream protocol version 5 (`STREAM_VERSION = 5`, `AC ED 00 05`) | All JDK 1.2+ (spec text) | Only one stream version is defined by the spec. The Weka model is version-sensitive through `serialVersionUID` of each class: e.g. `Instances` -19412345060742748L (`Instances.java:80`), `AbstractClassifier` 6502780192411755341L (`AbstractClassifier.java:57`); class descriptors in a sample carry the UID of the producing Weka version. | none local |
| Weka version | `weka/core/version.txt`, `Version.java:42,86` (MAJOR.MINOR.REVISION) | Not recorded in the binary stream except indirectly via class UIDs (unconfirmed); XML serialization records it in the `version` attribute of `object` (XMLSerialization.java:180). | none local |

## Samples
No local samples: `find` by name for `*.model`, `*.arff` and `*weka*` under `tests/` found nothing. Public samples were not downloaded in this pass.
| File | sha256 | Size | Version | Source | License | Produced by (tool + command) |
| --- | --- | --- | --- | --- | --- | --- |
| (none) | - | - | - | A tiny sample can be produced locally with Weka (`java -cp weka.jar weka.classifiers.trees.J48 -t iris.arff -d j48.model`) or the Explorer "Save model"; the `-d` option and the Explorer are stated in the wiki page and ClassifierPanel.java:2802-2820. The command line itself is unconfirmed. | Weka GPL-3; iris.arff ships with Weka (unconfirmed license of the data) | Weka Explorer / CLI |

## Schema and family
- Schema: official (the Java serialization stream grammar, a spec, not a `.proto`); form: BNF in the Oracle spec; shippable: no file to ship (hand-written reader from a published spec). Class-specific layout (which fields a `J48` object has) comes from the Weka Java classes (GPL-3, facts only), or from the class descriptors inside the stream itself (every `TC_CLASSDESC` carries field names and types), so no external schema is needed to walk the stream.
- Netron reader: yes (`source/weka.js`), but only matching plus class-name detection; `open()` throws for everything (weka.js:28-31).
- Family (§4 catalog): none fits cleanly. Closest: "Zip of pickles + `data/<n>` blobs" through `lazy/pickle` (self-describing object stream with class names and references, `lazy/pickle/node.py`, `calls.py`) for the object-graph walking idea, and "Compressed/archived wrapper" for the optional gzip layer (`lazy/gzip`). The container, however, is a new "serialized object graph" type.

## Identification
- Magic / signature: `AC ED 00 05` at offset 0 (Oracle spec, plus weka.js:13-15,53-60). Evidence: E5 for the rule (published spec), not seen on a sample here.
- Gzip wrapper: `1F 8B` at offset 0 (standard gzip, pparse already identifies it); after decompression the first four bytes are `AC ED 00 05` (unconfirmed on a real Weka file). Explorer load/save decides gzip by the file name ending in `.gz`, not by magic (ClassifierPanel.java:2810,2865), so magic-based sniffing is better than extension logic.
- Cheap structural checks (<=4 KiB head): after the 4-byte header, the next byte should be `TC_OBJECT 0x73` (weka.js:72); then `TC_CLASSDESC 0x72`, a u16 name length and a UTF class name beginning `weka.` (e.g. `weka.classifiers.trees.J48`; the `weka.` prefix is the Weka package convention, class names unconfirmed on a sample), then an 8-byte serialVersionUID, a flag byte, a u16 field count. These give a Weka-specific signal over generic Java.
- Tail: a Weka Explorer model ends with the end of the second root object (the header `weka.core.Instances`), a `TC_ENDBLOCKDATA 0x78` is common for custom `writeObject` classes (spec); no fixed trailer (unconfirmed).
- Distinguish from: generic Java serialization (same magic; Weka only by `weka.` class names, e.g. KNIME/Spark/DL4J/BigDL streams); other `.model` formats (xgboost, sentencepiece protobuf, pickle `80 04` / `80 05` (pickle protocol markers, unconfirmed), cntk, darknet text); `.arff` (text, starts with `%` comment or `@relation`, E1 by Instances.java:92); Weka XML (`<?xml` then `<!DOCTYPE object`, unconfirmed beyond XMLSerialization.java:167-180).
- Probe design: Rank.MAGIC on `AC ED 00 05` for the container (claimed by a future `java` serialization parser), with a Weka-specific view on top (Rank.STRUCTURE on the first class name `weka.*`); gzip handled by the existing wrapper. `.model` as a weak signal only.

## File map
not covered in breadth pass (no sample). From the Explorer save path the expected order is: stream header (`AC ED 00 05`), root object 1 = classifier (`TC_OBJECT`...), root object 2 = training header `Instances` (optional), end of file (ClassifierPanel.java:2813-2818). Unconfirmed on bytes. Everything beyond the object grammar is per-class: custom `writeObject` implementations emit `TC_BLOCKDATA` chunks terminated by `TC_ENDBLOCKDATA` (spec), which a generic walker can skip but cannot interpret.

## Structures
not covered in breadth pass. Structure of the container is the Oracle spec grammar (see Sources); Weka class structure is given by class descriptors in the stream.

## Tensors
not covered in breadth pass. Weka is a classical-ML toolkit; most models are decision trees, rule sets, Bayes networks, SVMs etc. (Java object graphs). Numeric content lives in Java arrays (`TC_ARRAY` of `double[]` / `float[]` / `int[]` etc., prefixed by element count, spec) inside the object graph, e.g. coefficients of a `Logistic` or the weights of a `MultilayerPerceptron` (which classes hold which arrays: unconfirmed). Dtype registry (decision-2): Java primitive type codes `B C D F I J S Z` and `[`/`L` (class descriptor field type chars, weka.js:117-121) map to I8, UTF-16, F64, F32, I32, I64, I16, bool; no quantization.

## Graph
not covered in breadth pass. Model "graph" is an object graph with back-references (`TC_REFERENCE` handles from `0x7E0000`), possibly cyclic. A tree classifier (J48) has a tree-shaped node graph; there is no op/edge IR. For decision-3: not a dataflow graph; trees and rule sets would need a model-specific view, not the common Graph interface.

## Provenance metadata
Weka version is not stored as a field; per-class `serialVersionUID`s identify the producing class versions (Instances.java:80). The class name of the root object identifies the learner (e.g. `weka.classifiers.*`; ClassifierPanel.java:2900-2906 strips the `weka.classifiers.` prefix for display). The header `Instances` carries relation name and attribute names (ClassifierPanel.java:2889-2898).

## Companion files and dependencies
- Container without a pparse parser: Java serialization (`AC ED 00 05` stream). pparse-cont task: TASK-18.9 "pparse-cont: Java serialization" (created 2026-12-04).
- Embedded format: optional gzip layer (pparse has `lazy/gzip`).
- Training header is a second root object in the same file, not a companion file (ClassifierPanel.java:2813-2818).
- Datasets (`.arff`, `.arff.gz`) are separate text files, not required to read a model.

## Schemas
none.

## Inferences
- None on bytes (no sample in this pass; Status stays researched).

## Open questions / next session
- Obtain a tiny public `.model` (e.g. a J48 on iris, < 5 MB) or generate one with Weka; fingerprint the first and last 4 KiB; confirm `AC ED 00 05 73 72 00 1A "weka.classifiers.trees.J48"` or similar and whether files in the wild are gzipped (`.model.gz`).
- Confirm the second object (header `Instances`) in real files and what `stringFreeStructure()` leaves behind.
- Decide the scope of the Java-serialization container parser: class descriptors, object graph with handle table, `TC_BLOCKDATA` skipping, `TC_ARRAY` of primitives as tensor-like regions, `TC_RESET`, `TC_LONGSTRING`, `TC_ENUM`, proxy classes, externalizable classes (no field data, needs class knowledge).
- Decision-1 (opaque regions/coverage): `SC_WRITE_METHOD` classes (ArrayList, HashMap, Hashtable, others) put their data in block-data chunks whose meaning depends on the class's `writeObject`; mark as `opaque` or known-class decoded.
- Which Weka learners hold numeric arrays worth exposing as tensors (Logistic, SMO, MultilayerPerceptron, SimpleLinearRegression) - read the Weka classes for `double[]` fields.
- Weka XML / KOML / XStream serializations: any real samples? `.xml` is not enforced (XMLSerialization.java:1811-1832 is a test main); KOML/XStream need third-party jars. Treat as out of scope unless samples appear.
- Siblings with no task and not created here: none. (BigDL legacy Java serialization and DL4J `objects/*` would reuse the same Java-serialization parser: FORMAT-bigdl.md:128, FORMAT-dl4j.md:144.)
- Netron: could extend `weka.js` only for `TC_ARRAY` etc.; not needed.

## Test vectors
none (no sample).
