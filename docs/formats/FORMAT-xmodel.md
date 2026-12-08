# FORMAT: xmodel

Status: identified   Updated: 2026-12-04
(identified = schema from official source; head/tail 4 KiB of one public sample checked; no full Phase B)
Blocked: none (plain binary protobuf, no header; DPU machine code and register-bank parameters inside compiled files are opaque `bytes` attributes)
Producer(s): Xilinx/AMD Vitis AI XIR library (`xir::Graph::serialize`, `Serialize::write`), used by the Vitis AI quantizers (`*_int.xmodel` / quantized xmodel) and by the compiler `vai_c_*` / XCompiler (DPU-compiled `.xmodel`)        Extensions: .xmodel        Backlog: TASK-72

Resolution: `.xmodel` is a serialized XIR (Xilinx Intermediate Representation) graph:
one binary protobuf message `serial_v2.Graph` written with `SerializeToOstream`, no
magic, no header, no trailer (Vitis-AI `src/vai_runtime/xir/src/xir/graph/serialize_v2.cpp`
l.700-728). The quantized graph and the DPU-compiled graph use the same message; the
compiled one carries a subgraph tree (`subg_root`) whose DPU leaf/parent subgraphs hold
the compiled instruction stream and the parameter blobs as attributes.
`ident/extensions.py:884-896` ("Neural network model format for Xilinx FPGA/AI
acceleration", ".xmodel binary files") is correct but says nothing about protobuf; this
doc adds that.

## Sources
| Source | Kind (official / RE / folklore) | Covers | Notes |
| --- | --- | --- | --- |
| https://raw.githubusercontent.com/Xilinx/Vitis-AI/master/src/vai_runtime/xir/src/xir/proto/graph_proto_v2.proto (accessed 2026-12-04) | official schema | `syntax = "proto3"; package serial_v2;` (l.17-18); Graph {graph_name=1, op_node=5, subg_root=10, graph_attr=11 (map<string,AttrValue>), op_defs=101} (l.19-25); OPNode {op_name=1, op_type=2, op_attr=3 map, args=4, output_tensor=5} (l.26-32); OpArg {arg_name=1, arg_ops=2 repeated string} (l.33-36); Tensor {tensor_name=1, tensor_dim=2 repeated uint32, data_type=5, tensor_bit_width=6, tensor_attr=10 map} (l.37-45); SubGraph {subgraph_name=1, op_name=3, subg_attr=5 map, subg_child=10} (l.46-51); OpDef (l.52-57), AttrDef (l.58-68), OpArgDef (l.69-80); AttrValue oneof fields 4-32 (bool .. map<string,vector<string>>) (l.81-114); vector/map wrapper messages (l.116-183) | Apache-2.0 (file header l.1-15). Same file also at tags v2.5 (`src/Vitis-AI-Runtime/VART/xir/...`) and v3.5 |
| https://raw.githubusercontent.com/Xilinx/Vitis-AI/master/src/vai_runtime/xir/src/xir/proto/graph_proto_v1.proto (accessed 2026-12-04) | official schema (older) | `package serial_v1` (l.19): different OPNode (op_attr repeated AttrValue =3, expand_op_attr=8, input_op=4 `OneKindOP`) (l.166-174), Tensor without bit width (l.157-164), Graph without graph_attr (l.184-193) | Apache-2.0. No `serialize_v1.cpp` in the master tree (tree listing), so whether any shipped tool still reads/writes v1 is open |
| https://raw.githubusercontent.com/Xilinx/Vitis-AI/master/src/vai_runtime/xir/src/xir/graph/serialize_v2.cpp (accessed 2026-12-04) | official writer/reader | write order: graph_name, op_node = `graph->topological_sort()`, subg_root, op_defs, graph_attr (l.245-256); Tensor written with dims, `data_type` = `DataType::Type` index, `tensor_bit_width`, attrs (l.350-376); leaf subgraphs list op names, non-leaf list children (l.381-396); file read with `ParseFromIstream`, written with `SerializeToOstream` (l.700-728) | Apache-2.0 |
| https://raw.githubusercontent.com/Xilinx/Vitis-AI/master/src/vai_runtime/xir/include/xir/util/data_type.hpp (accessed 2026-12-04) | official | `enum Type { INT, UINT, XINT, XUINT, FLOAT, BFLOAT, UNKNOWN }` (l.27), i.e. 0..6 | Apache-2.0 |
| https://raw.githubusercontent.com/Xilinx/Vitis-AI/master/src/vai_runtime/vart/dpu-runner/src/dpu_kernel.cpp (accessed 2026-12-04) | official consumer | DPU subgraph attributes: `reg_id_to_parameter_value` map<string, bytes> (l.99-102), `reg_id_to_context_type` map<string,string> (l.105-108, 225), `mc_code` bytes (l.147-150, 211-213), `children_topological_sort`, `tiling` (l.156-164), `reg_id_to_size` (l.226-228), `dpu_fingerprint` u64 (l.265-266) | Apache-2.0 |
| Netron `source/xmodel.js` (local checkout dd82f5d, accessed 2026-12-04), registered at `source/view.js:7318` for `.xmodel` | RE with samples (third-party reader) | detection: protobuf tag 5 has wire type 2 (l.5-11); decode as `serial_v2.Graph` (l.15-20); producer = `graph_attr["origin"].string_value` (l.34); inputs = `data`/`data-fix` ops without args (l.61-66); single-use `const`/`const-fix` ops become initializers (l.68-72); edges from `args[].arg_ops` op names (l.45-50); dtype names int/uint/xint/xuint/float/bfloat + bit width (l.164-173); `tensor_attr` `fix_point`/`round_mode` shown, `quant_*` skipped (l.177-195); constant data = `op_attr["data"].bytes_value` (l.223-229) | MIT (Lutz Roeder). Ignores `subg_root` entirely |
| Netron `source/xmodel-proto.js` (same checkout) | generated from the official `.proto` | same field numbers as graph_proto_v2.proto (Graph l.18-31, OPNode l.87-100, Tensor l.206-219, SubGraph l.277-287) | MIT |
| Netron `test/models.json` l.9123-9141 (local checkout) | RE | public sample URLs: `face-quality_pt.xmodel` (vck190, r1.4.0), `mobilenet_1_0_224_tf2` (zcu102/zcu104, r1.3.1), `PointsQuality_int.xmodel` (quantized) | |

## Versions
| Format version | Producer versions | Differences from previous | Samples |
| --- | --- | --- | --- |
| `serial_v1` | unknown (pre-v2 XIR; see Open questions) | per graph_proto_v1.proto: attrs as repeated `AttrValue`/`ExpandAttrValue`, inputs as `OneKindOP`, no `graph_attr`, no `tensor_bit_width` | none found |
| `serial_v2` | Vitis AI at least 1.3.1 (Netron sample r1.3.1) through 3.5/master (proto in tree at v2.5, v3.5, master) | current | tf2_custom_op.xmodel (Vitis AI 3.x example, V70 DPU) |
There is no version field in the file. Version must be inferred by schema fit
(e.g. v2 `op_attr` entries are map entries {1: key string, 2: AttrValue}, v1 are
`AttrValue` messages directly). Also no DPU-architecture field at file level beyond
attributes (`dpu_fingerprint`, target names in attrs; unconfirmed which keys).

## Samples
| File | sha256 | Size | Version | Source | License | Produced by (tool + command) |
| --- | --- | --- | --- | --- | --- | --- |
| tf2_custom_op.xmodel (v70) | not computed (only head/tail read) | 210726 | serial_v2 | https://github.com/Xilinx/Vitis-AI/blob/master/examples/custom_operator/tensorflow2_example/model/compiled/v70/tf2_custom_op.xmodel | Vitis-AI repo license (Apache-2.0 per file headers; repo LICENSE not checked) | vai_c_tensorflow2 for V70 (unconfirmed) |
| tf2_custom_op.xmodel (vek280) | - | 210756 | serial_v2 | same dir, `compiled/vek280/` | same | same, VEK280 |
| pointpillars_custom_op.xmodel, pt_custom_op.xmodel | - | ~1.63 MB each | serial_v2 | `examples/custom_operator/pytorch_example/model/compiled/{v70,vek280}/` in Vitis-AI | same | vai_c_xir (unconfirmed) |
| resnet50.xmodel | - | 25865205 (too big for this pass) | serial_v2 | `dpucvdx8g-trd/app/model/resnet50.xmodel` in Vitis-AI | same | |
| Netron test samples (3) | - | not checked | serial_v2 | Netron `test/models.json` l.9123-9141 | Xilinx model zoo terms | quantizer (`_int`) and compiler outputs |
No local samples (`find PKG/tests -iname '*.xmodel'`: none). Small samples can be made
with the Vitis AI docker: quantize a 2-layer model (`*_int.xmodel`), then `vai_c_xir -x
<int.xmodel> -a arch.json` for a compiled one; also `xir` Python bindings can build a
graph and call `graph.serialize(path)` without any DPU (unconfirmed command names).

## Schema and family
- Schema: official, `graph_proto_v2.proto` (proto3, Apache-2.0, ~183 lines) -> shippable
  under `data/proto/` like `onnx.proto3`/`om.proto`; v1 proto also available.
- Netron reader: yes (`source/xmodel.js`, `source/xmodel-proto.js`).
- Family (§4 catalog): "Protobuf graph (+ weights inside or beside)"; copy `lazy/onnx`
  (schema-driven `lazy/protobuf` walk). Weights are inside (`const`/`const-fix` op
  `data` attribute as bytes, Netron l.223-229; DPU `reg_id_to_parameter_value` blobs).

## Identification
- Magic / signature: none (protobuf). Confirmed head of the sample: `0A 0C "functional_1"`
  (Graph.graph_name) then `2A F4 03` (Graph.op_node field 5, LEN 500) then OPNode
  `0A 07 "input_1" 12 08 "data-fix" 1A ...` (op_name, op_type, op_attr map entry). (E4, see Inferences)
- Cheap structural checks (<=4 KiB head): parse protobuf tags from 0: optional field 1
  (wt 2, UTF-8 name), then field 5 (wt 2) whose payload starts with field 1 string and
  field 2 string where op_type is a known XIR op name (`data`, `data-fix`, `const`,
  `const-fix`, `conv2d-fix`, ...). op_attr map entries hold keys like `shape`, `device`,
  `data_type` (string values `XINT8` etc.) - seen in the sample head.
- Tail (last 4 KiB): in the sample, the file ends inside Graph.op_defs (field 101)
  with OpDef annotations (Markdown-like text "`Datatype`: `float`" etc.). Note:
  serialize_v2.cpp sets op_defs before graph_attr (l.253-255), but C++ protobuf emits
  in field-number order, so op_defs (101) are last on disk; consistent with the sample.
  A tail check: printable op-def annotation strings and the substring `` `Datatype`: ``.
- Distinguish from: ONNX (ModelProto `ir_version = 1`, field 5 is `model_version` int64,
  i.e. varint, not LEN: PKG `data/proto/onnx.proto3` l.445, l.476), Caffe NetParameter
  (field 1 name, but field 5 is `force_backward` bool and layers are field 100: Netron
  `caffe-proto.js` l.377-400), TF GraphDef (field 1 `node` NodeDef, NodeDef 1 name / 2 op:
  Netron `tf-proto.js` l.1003-1004, l.2443-2447).
  TF GraphDef is the main confusable for a weak check: GraphDef also begins `0A len`
  followed by name/op strings. Discriminator: in xmodel, field 1 at top level is a plain
  string followed by top-level tag `2A`; in GraphDef the top-level `0A` payload is itself
  a NodeDef message.
- Probe design: Rank.EXTENSION for `.xmodel` plus Rank.STRUCTURE when top-level tags
  are in {1,5,10,11,101} with expected wire types and the first OPNode parses
  (op_name + op_type strings). Netron's own check is only "tag 5 is LEN" (weak).

## File map
Whole file = one `serial_v2.Graph` message (serialize_v2.cpp l.721-726). On-disk top-level
field order (protobuf field-number order; E3 for 1/5 and 101 from the sample, others unconfirmed):
| Offset | Length | Name | Type/Encoding | Evidence | Parsed? |
| --- | --- | --- | --- | --- | --- |
| 0 | var | graph_name (1) | string | sample head | no |
| var | var | op_node (5) x N | OPNode, topological order (serialize_v2.cpp l.249-250) | sample head | no |
| var | var | subg_root (10) | SubGraph tree | schema only, unconfirmed | no |
| var | var | graph_attr (11) | map<string, AttrValue> | schema only, unconfirmed | no |
| var | to EOF | op_defs (101) x M | OpDef | sample tail | no |

## Structures
See graph_proto_v2.proto line refs in Sources; no hand-written layouts needed.

## Tensors
- Metadata: `OPNode.output_tensor` (Tensor: name, dims uint32[], data_type enum
  INT=0, UINT=1, XINT=2, XUINT=3, FLOAT=4, BFLOAT=5, UNKNOWN=6 (data_type.hpp l.27),
  `tensor_bit_width`), quantization in `tensor_attr` (`fix_point`, `round_mode`,
  `quant_*` keys; Netron l.177-195). Every op has exactly one output tensor.
- Data: `const`/`const-fix` ops, `op_attr["data"]` AttrValue.bytes_value (field 12,
  Bytes.value field 1); Netron treats it as little-endian (l.227). Offset+length = the
  bytes field's payload inside the protobuf.
- Compiled DPU subgraphs: weights also (or only?) as `reg_id_to_parameter_value`
  map<string, bytes> per register id - opaque packed DPU layout.
- dtype mapping: XINT8 -> I8 (fixed-point with `fix_point` scale 2^-fp), XUINT8 -> U8,
  FLOAT32 -> F32, BFLOAT16 -> BF16, INT32/INT64 etc. Need registry entries for
  "fixed-point int with power-of-two scale" (decision-2).

## Graph
- Node: OPNode {op_name, op_type (string op name, no id table), op_attr map, args}.
- Edges: `OpArg {arg_name, arg_ops: [producer op_name ...]}`; each op has one output
  tensor, so op name == value name. Ordered by arg (input slot name, e.g. `input`,
  `weights`, `bias`) per `OpDef.input_args` order.
- Graph I/O: inputs = `data`/`data-fix` ops; outputs = ops with no consumers (Netron
  does not mark outputs).
- Subgraphs: `subg_root` tree, children topologically sorted; leaves list op names;
  attrs mark `device` (`USER`/`CPU`/`DPU`, the sample head shows `device` = `USER` as an op attr),
  DPU subgraphs hold `mc_code`, `reg_id_to_*` (dpu_kernel.cpp). No control flow.
- Op schema embedded: `op_defs` describe each op type's args and attrs with defaults
  and annotations (self-describing).

## Provenance metadata
`graph_attr["origin"]` string (Netron l.34; source framework). Other graph/subgraph attrs
(target DPU name, `dpu_fingerprint`, compiler version) not enumerated in this pass.

## Companion files and dependencies
None required. Often shipped with `.prototxt`/`meta.json` in model-zoo tarballs (not
needed for parsing). No `pparse-cont:` task: binary protobuf is covered by `lazy/protobuf`.

## Schemas
To ship: `data/proto/xir_graph_v2.proto` (from graph_proto_v2.proto, Apache-2.0) + compiled
`.pb` descriptor, like `onnx.pb`. Optionally v1.

## Inferences
- Sample tf2_custom_op.xmodel (v70) head bytes 0x00-0xAF parse as serial_v2.Graph:
  graph_name "functional_1", op_node LEN 500 with op_name "input_1", op_type "data-fix",
  op_attr entries `shape`, `device`="USER" (AttrValue field 11 string, tag 0x5A),
  `data_type`="XINT8", `quant_out_signed` (field 4 bool, tag 0x20). Evidence E4 (official
  schema + bytes match). Tail 4 KiB is OpDef annotation text (op defs for `leaky_relu`,
  `reduction_max`, `pixel-shuffle`, `l2_normalize`), consistent with field 101 being last. E3.

## Open questions / next session
- Which Vitis AI releases wrote `serial_v1`, and whether any v1 files exist in the wild
  (xmodel replaced DNNC `.elf` around Vitis AI 1.3: unconfirmed).
- Enumerate standard graph/subgraph attribute keys (`device`, target/arch name,
  `dpu_fingerprint`, `mc_code`, `reg_id_to_*`) on a compiled sample; confirm `subg_root`
  and `graph_attr` placement in the byte stream.
- Whether compiled xmodels keep `const` op `data` bytes or only DPU parameter blobs
  (affects tensor coverage).
- Files > 2 GiB impossible for protobuf; large models (25 MB resnet50) fine.
- Sample license: confirm Vitis-AI repo LICENSE for the example xmodels.

## Test vectors
not covered in breadth pass

Priority note: Phase A: status=identified schema=official netron=yes samples=public blockers=none family=Protobuf graph (+ weights inside or beside) effort=S
