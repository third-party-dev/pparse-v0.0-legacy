//! The parser for models of Tengine (`.tmfile`, version 2): tables that point to each other with offsets, the root table last.
//! Format notes: `packages/thirdparty_pparse/docs/formats/FORMAT-tengine.md`.
//!
//! The root is `{version, model_name, source_format, sub_format}`. Each graph is a `subgraph` child `{id, name, graph_layout, model_layout, inputs, outputs, sub_info}`, where
//! `inputs` and `outputs` are nodes. After it comes a `node` child for each operator, `{subgraph, id, name, op, type, op_version, inputs, outputs, params, attributes}`, and a `tensor` child for
//! each tensor, `{subgraph, id, name, dtype, data_type, shape, layout, kind, quantization, buffer, nbytes}`, whose span is its data if the file has it.
#![cfg_attr(target_arch = "wasm32", no_std)]
#![deny(unsafe_code)]

extern crate alloc;

use alloc::vec;
use alloc::vec::Vec;
use pparse_sdk::cbor::Value;
use pparse_sdk::live::State;
use pparse_sdk::msg::*;
use pparse_sdk::pool::*;
use pparse_sdk::walk::*;
use pparse_sdk::{Plugin, Probe, export_plugin};

const MAX_SUBGRAPHS: u64 = 64;
/// Nodes, tensors or buffers of a graph.
const MAX_ITEMS: u64 = 1 << 18;
/// Numbers of a list in one item.
const MAX_LIST: u64 = 4096;
const MAX_STRING: u64 = 1 << 16;
const NO_BUFFER: u64 = 0xFFFF_FFFF;
const TYPES: [&str; 6] = ["F32", "F16", "I8", "U8", "I32", "I16"];
/// By number: the name, and the parameters: `i` a number, `f` a float, `b` a byte that is a bool, `s` a text, `vi` and `vf` lists, `va` a list of four floats each.
const OPS: [(u64, &str, &str); 107] = [
    (0, "Accuracy", ""),
    (1, "BatchNormalization", ""),
    (2, "Resize", "scale_x:f scale_y:f type:i"),
    (3, "Concat", "axis:i"),
    (4, "Const", ""),
    (5, "Convolution", "kernel_h:i kernel_w:i stride_h:i stride_w:i dilation_h:i dilation_w:i input_channel:i output_channel:i group:i activation:i pad_h0:i pad_w0:i pad_h1:i pad_w1:i"),
    (6, "Deconvolution", "num_output:i kernel_h:i kernel_w:i stride_h:i stride_w:i pad_w0:i pad_h0:i pad_w1:i pad_h1:i dilation_h:i dilation_w:i group:i activation:i output_pad_h0:i output_pad_w0:i"),
    (7, "DetectionOutput", "num_classes:i keep_top_k:i nms_top_k:i confidence_threshold:f nms_threshold:f"),
    (8, "Dropout", ""),
    (9, "Eltwise", "type:i caffe_flavor:i shift:f power:f scale:f"),
    (10, "Flatten", "axis:i end_axis:i"),
    (11, "FullyConnected", "num_output:i"),
    (12, "InputOp", ""),
    (13, "LRN", "local_size:i alpha:f beta:f norm_region:i k:f bias:f is_onnx:b"),
    (14, "Normalize", "across_spatial:i channel_shared:i"),
    (15, "Permute", "flag:i order0:i order1:i order2:i order3:i"),
    (16, "Pooling", "alg:i kernel_h:i kernel_w:i stride_h:i stride_w:i global:i caffe_flavor:i pad_h0:i pad_w0:i pad_h1:i pad_w1:i"),
    (17, "PReLU", ""),
    (18, "PriorBox", "min_size:vf max_size:vf variance:vf aspect_ratio:vf flip:i clip:i img_size:i img_h:i img_w:i step_w:f step_h:f offset:f num_priors:i out_dim:i"),
    (19, "Region", "num_classes:i side:i num_box:i coords:i confidence_threshold:f nms_threshold:f biases:vf"),
    (20, "ReLu", "negative_slope:f"),
    (21, "ReLu6", ""),
    (22, "Reorg", "stride:i"),
    (23, "Reshape", "is_mxnet:i reverse:i re_shape:vi is_onnx:i"),
    (24, "ROIPooling", "pooled_h:i pooled_w:i spatial_scale:f"),
    (25, "RPN", "ratios:vf anchor_scales:vf feat_stride:i basesize:i min_size:i per_nms_topn:i post_nms_topn:i nms_thresh:f anchors:va"),
    (26, "Scale", "axis:i num_axes:i bias_term:i"),
    (27, "Slice", "axis:i slice_points:vi begins:vi sizes:vi iscaffe:i ismxnet:i isonnx:i begin:i end:i step:i"),
    (28, "Softmax", "axis:i"),
    (29, "Split", "axis:i split_dim:i is_caffe:b is_onnx:b split_sizes:vi"),
    (30, "DetectionPostProcess", "max_detections:i max_classes_per_detection:i nms_score_threshold:f nms_iou_threshold:f num_classes:i scales:vf"),
    (31, "Gemm", "alpha:f beta:f transA:i transB:i"),
    (32, "Generic", "max_input_num:i max_output_num:i opname:s"),
    (33, "Logistic", ""),
    (34, "LSTM", "forget_bias:f clip:f output_len:i sequence_len:i input_size:i hidden_size:i cell_size:i has_peephole:i has_projection:i has_clip:i has_bias:i has_init_state:i forget_act:i input_act:i output_act:i cellin_act:i cellout_act:i mxnet_flag:i"),
    (35, "RNN", "clip:f output_len:i sequence_len:i input_size:i hidden_size:i has_clip:i has_bias:i has_init_state:i activation:i"),
    (36, "Tanh", ""),
    (37, "Sigmoid", ""),
    (38, "Squeeze", "dim_0:i dim_1:i dim_2:i dim_3:i"),
    (39, "Fused.BNScaleReLu", ""),
    (40, "Pad", "pad_n_0:i pad_n_1:i pad_c_0:i pad_c_1:i pad_h_0:i pad_h_1:i pad_w_0:i pad_w_1:i mode:i value:f"),
    (41, "StridedSlice", "begin_n:i end_n:i stride_n:i begin_c:i end_c:i stride_c:i begin_h:i end_h:i stride_h:i begin_w:i end_w:i stride_w:i"),
    (42, "ArgMax", "axis:i keepdims:i"),
    (43, "ArgMin", "axis:i keepdims:i"),
    (44, "TopKV2", "k:i sorted:i"),
    (45, "Reduction", "dim_0:i dim_1:i dim_2:i dim_3:i type:i keepdim:i"),
    (46, "Maximum", ""),
    (47, "Minimum", ""),
    (48, "GRU", "clip:f output_len:i sequence_len:i input_size:i hidden_size:i has_clip:i has_gate_bias:i has_candidate_bias:i has_init_state:i mxnet_flag:i"),
    (49, "Addn", "axis:i"),
    (50, "SwapAxis", "dim_0:i dim_1:i"),
    (51, "Upsample", "scale:f"),
    (52, "SpaceToBatchND", "dilation_x:i dilation_y:i pad_top:i pad_bottom:i pad_left:i pad_right:i"),
    (53, "BatchToSpaceND", "dilation_x:i dilation_y:i crop_top:i crop_bottom:i crop_left:i crop_right:i"),
    (54, "Resize", ""),
    (55, "ShuffleChannel", "group:i"),
    (56, "Crop", "num_args:i offset_c:i offset_h:i offset_w:i crop_h:i crop_w:i center_crop:b axis:i flag:i"),
    (57, "Roialign", "pooled_width:i pooled_height:i spatial_scale:f"),
    (58, "Psroipooling", "pooled_w:i pooled_h:i spatial_scale:f output_dim:i"),
    (59, "Unary", "type:i"),
    (60, "Expanddims", "axis:i"),
    (61, "Bias", "bias_size:i"),
    (62, "Noop", ""),
    (63, "Threshold", "threshold:f"),
    (64, "Hardsigmoid", "alpha:f beta:f"),
    (65, "Embedding", "num_output:i input_dim:i bias_term:i weight_data_size:i"),
    (66, "InstanceNorm", "eps:f"),
    (67, "MVN", "across_channels:i normalize_variance:i eps:f"),
    (68, "Absval", ""),
    (69, "Cast", "type_from:i type_to:i"),
    (70, "HardSwish", "alpha:f beta:f"),
    (71, "Interp", "resize_type:i width_scale:f height_scale:f output_width:i output_height:i"),
    (72, "Selu", "alpha:f lambda:f"),
    (73, "Elu", "alpha:f"),
    (74, "BroadMul", ""),
    (75, "Logical", "type:i"),
    (76, "Gather", "axis:i indices_num:i is_onnx:b"),
    (77, "Transpose", "tr_shape:vi"),
    (78, "Comparison", "type:i"),
    (79, "SpaceToDepth", "block_size:i"),
    (80, "DepthToSpace", "block_size:i"),
    (81, "Reverse", ""),
    (82, "SparseToDense", "output_shape_size0:i output_shape_size1:i default_value:i"),
    (83, "Ceil", ""),
    (84, "SquaredDifference", ""),
    (85, "Round", ""),
    (86, "ZerosLike", ""),
    (87, "Clip", "max:f min:f"),
    (88, "Unsqueeze", "axises:vi"),
    (89, "ReduceL2", "axis:i keepdim:i"),
    (90, "Mean", ""),
    (91, "MatMul", ""),
    (92, "Expand", "ex_shape:vi dim_num:i"),
    (93, "Scatter", "axis:i is_onnx:b"),
    (94, "Shape", ""),
    (95, "Where", ""),
    (96, "Tile", "frame_flag:i reps_size:i reps:vi"),
    (97, "Mish", ""),
    (98, "L2Pool", "paddingType:i kernel_h:i kernel_w:i stride_h:i stride_w:i"),
    (99, "LogSoftmax", "axis:i"),
    (100, "ReLU1", ""),
    (101, "L2Normalization", ""),
    (102, "Softplus", ""),
    (103, "Reciprocal", ""),
    (105, "SpatialTransformer", "sampler_type:i transformer_type:i shape_size:i ta_shape:vi"),
    (106, "Gelu", ""),
    (107, "LayerNorm", "eps:f"),
];

/// Which graph, which list of it (0 none yet, 1 nodes, 2 tensors) and which item. `lists`: where the nodes, tensors and buffers of the graph are, and how many.
#[derive(Default)]
struct St {
    root: u64,
    graphs: Vec<u64>,
    graph: u64,
    list: u64,
    item: u64,
    lists: Vec<u64>,
}

impl State for St {
    fn decode(v: &Value, _: Span) -> Option<St> {
        if *v == Value::Null {
            return Some(St::default());
        }
        let mut r = StateReader::new(v, "t")?;
        let (root, graph, list, item) = (r.u64()?, r.u64()?, r.u64()?, r.u64()?);
        let mut numbers = || r.list()?.iter().map(|v| if let Value::Int(n) = v { u64::try_from(*n).ok() } else { None }).collect::<Option<Vec<u64>>>();
        let (graphs, lists) = (numbers()?, numbers()?);
        ((lists.len() == 6 || list == 0) && root > 0).then_some(St { root, graphs, graph, list, item, lists })
    }
    fn encode(&self, _: &mut Pool) -> PV {
        if self.root == 0 {
            return PV::Null;
        }
        let numbers = |v: &[u64]| PV::List(v.iter().map(|n| PV::int(*n)).collect());
        PV::List(vec![PV::Str("t"), PV::int(self.root), PV::int(self.graph), PV::int(self.list), PV::int(self.item), numbers(&self.graphs), numbers(&self.lists)])
    }
}

/// Where the items of a list are, and how many; offset 0 is no list.
fn list(f: &File, at: u64, most: u64) -> Result<(u64, u64), Stop> {
    if at == 0 {
        return Ok((0, 0));
    }
    let n = f.u32(at)?;
    if n > most {
        return bad("a list is too long");
    }
    Ok((at + 4, n))
}

fn words(f: &File, at: u64, most: u64, width: u64) -> Result<Vec<u32>, Stop> {
    let (at, n) = list(f, at, most)?;
    if n == 0 {
        return Ok(Vec::new());
    }
    Ok(f.get(at, 4 * width * n)?.as_chunks::<4>().0.iter().map(|c| u32::from_le_bytes(*c)).collect())
}

fn int(n: u32) -> PV {
    PV::Int((n as i32).into())
}

fn ints(words: &[u32]) -> PV {
    PV::List(words.iter().map(|n| int(*n)).collect())
}

fn floats(words: &[u32]) -> PV {
    PV::List(words.iter().map(|n| PV::Float32(*n)).collect())
}

fn text(f: &File, out: &mut Out, at: u64) -> Result<PV, Stop> {
    if at == 0 {
        return Ok(PV::Str(""));
    }
    let (size, data) = (f.u32(at)?, f.u32(at + 4)?);
    if size == 0 {
        return Ok(PV::Str(""));
    }
    if size > MAX_STRING {
        return bad("a text is too long");
    }
    let b = f.get(data, size)?;
    Ok(out.text(b.split(|c| *c == 0).next().unwrap_or(b)))
}

/// How large a struct with these fields is.
fn size(fields: &str) -> u64 {
    fields.split(' ').fold(0u64, |at, f| if f.ends_with(":b") { at + 1 } else { at.next_multiple_of(4) + 4 }).next_multiple_of(4)
}

/// The parameters of an operator. The writer puts the table of the operator, at `end`, right after them: a shorter struct is an older one, without the last fields, and of a longer
/// one only the numbers are known.
fn params(f: &File, out: &mut Out, fields: &'static str, at: u64, end: u64) -> Result<PV, Stop> {
    if at == 0 || fields.is_empty() {
        return Ok(PV::Map(Vec::new()));
    }
    let block = end.checked_sub(at).filter(|n| (1..=128).contains(n));
    if let Some(n) = block.filter(|n| *n > size(fields)) {
        let b = f.get(at, n - n % 4)?;
        return Ok(PV::map(vec![("raw_words", PV::List(b.as_chunks::<4>().0.iter().map(|c| int(u32::from_le_bytes(*c))).collect()))]));
    }
    let (mut found, mut next) = (Vec::new(), 0u64);
    for field in fields.split(' ') {
        let Some((name, kind)) = field.split_once(':') else { continue };
        let width = if kind == "b" { 1 } else { 4 };
        let start = next.next_multiple_of(width);
        if block.is_some_and(|n| start + width > n) {
            break;
        }
        let word = f.uint(at + start, width)?;
        next = start + width;
        let value = match kind {
            "b" => PV::Bool(word != 0),
            "i" => int(word as u32),
            "f" => PV::Float32(word as u32),
            "s" => text(f, out, word)?,
            "vi" => ints(&words(f, word, MAX_LIST, 1)?),
            "vf" => floats(&words(f, word, MAX_LIST, 1)?),
            _ => floats(&words(f, word, MAX_LIST, 4)?),
        };
        found.push((PV::Str(name), value));
    }
    Ok(PV::Map(found))
}

impl St {
    fn header(&mut self, f: &File, out: &mut Out) -> Result<(), Stop> {
        let version = [f.uint(0, 2)?, f.uint(2, 2)?, f.uint(4, 2)?];
        let (major, root) = (f.uint(0, 2)?, f.u32(8)?);
        if major != 2 || root < 12 {
            return unsupported("the version of the file is not 2");
        }
        let (source, sub, graphs, name) = (f.u32(root)?, f.u32(root + 4)?, f.u32(root + 8)?, f.u32(root + 12)?);
        let graphs = words(f, graphs, MAX_SUBGRAPHS, 1)?.into_iter().map(u64::from).collect();
        let name = text(f, out, name)?;
        let version = version.map(digits).join(&b'.');
        let version = out.text(&version);
        out.root(PV::map(vec![("version", version), ("model_name", name), ("source_format", int(source as u32)), ("sub_format", int(sub as u32))]));
        *self = St { root, graphs, ..St::default() };
        Ok(())
    }

    fn subgraph(&mut self, f: &File, out: &mut Out, at: u64) -> Result<(), Stop> {
        let mut w = [0; 10];
        for (i, w) in w.iter_mut().enumerate() {
            *w = f.u32(at + 4 * i as u64)?;
        }
        let [id, graph_layout, model_layout, inputs, outputs, nodes, tensors, buffers, name, info] = w;
        let mut lists = Vec::new();
        for at in [nodes, tensors, buffers] {
            let (at, n) = list(f, at, MAX_ITEMS)?;
            f.has(at, 4 * n)?;
            lists.extend([at, n]);
        }
        let (inputs, outputs, info) = (words(f, inputs, MAX_LIST, 1)?, words(f, outputs, MAX_LIST, 1)?, list(f, info, MAX_LIST)?.1);
        let name = text(f, out, name)?;
        let value = PV::map(vec![
            ("id", int(id as u32)),
            ("name", name),
            ("graph_layout", int(graph_layout as u32)),
            ("model_layout", int(model_layout as u32)),
            ("inputs", ints(&inputs)),
            ("outputs", ints(&outputs)),
            ("sub_info", PV::int(info)),
        ]);
        out.add(NodeTarget::SelfNode, "subgraph", Some((at, 40)), value);
        (self.lists, self.list, self.item) = (lists, 1, 0);
        Ok(())
    }

    fn node(&self, f: &File, out: &mut Out, at: u64) -> Result<(), Stop> {
        f.near(at, 24, 4096)?;
        let (id, inputs, outputs, operator, name, attributes) = (f.u32(at)?, f.u32(at + 4)?, f.u32(at + 8)?, f.u32(at + 12)?, f.u32(at + 16)?, f.u32(at + 20)?);
        let (version, op, param) = (f.u32(operator)?, f.u32(operator + 4)?, f.u32(operator + 8)?);
        let (inputs, outputs, name) = (words(f, inputs, MAX_LIST, 1)?, words(f, outputs, MAX_LIST, 1)?, text(f, out, name)?);
        let known = OPS.iter().find(|o| o.0 == op);
        let kind = match known {
            Some(o) => PV::Str(o.1),
            None => out.text(&[&b"op_"[..], &digits(op)].concat()),
        };
        let params = params(f, out, known.map_or("", |o| o.2), param, operator)?;
        let mut more = Vec::new();
        for at in words(f, attributes, 256, 1)? {
            let at = u64::from(at);
            let (key, value, kind) = (f.u32(at)?, f.u32(at + 4)?, f.u32(at + 8)?);
            more.push(PV::map(vec![("name", text(f, out, key)?), ("value", text(f, out, value)?), ("type", int(kind as u32))]));
        }
        let value = PV::map(vec![
            ("subgraph", PV::int(self.graph)),
            ("id", PV::int(id)),
            ("name", name),
            ("op", PV::int(op)),
            ("type", kind),
            ("op_version", PV::int(version)),
            ("inputs", ints(&inputs)),
            ("outputs", ints(&outputs)),
            ("params", params),
            ("attributes", PV::List(more)),
        ]);
        out.add(NodeTarget::SelfNode, "node", Some((at, 24)), value);
        Ok(())
    }

    fn tensor(&self, f: &File, out: &mut Out, at: u64) -> Result<(), Stop> {
        f.near(at, 32, 4096)?;
        let (id, buffer, dims, name) = (f.u32(at)?, f.u32(at + 4)?, f.u32(at + 8)?, f.u32(at + 12)?);
        let (quant, layout, kind, data_type) = (f.u32(at + 16)?, f.u32(at + 20)?, f.u32(at + 24)?, f.u32(at + 28)?);
        let (shape, name) = (words(f, dims, 32, 1)?, text(f, out, name)?);
        let mut scales = Vec::new();
        for at in words(f, quant, 1 << 15, 1)? {
            let at = u64::from(at);
            let (zero, scale, width) = (f.u32(at)?, f.u32(at + 4)?, f.u32(at + 8)?);
            scales.push(PV::List(vec![int(zero as u32), PV::Float32(scale as u32), int(width as u32)]));
        }
        let mut value = vec![("subgraph", PV::int(self.graph)), ("id", PV::int(id)), ("name", name)];
        if let Some(name) = TYPES.get(data_type as usize) {
            value.push(("dtype", PV::Str(name)));
        }
        value.extend([("data_type", int(data_type as u32)), ("shape", ints(&shape)), ("layout", int(layout as u32)), ("kind", int(kind as u32)), ("quantization", PV::List(scales))]);
        let mut place = None;
        if buffer != NO_BUFFER {
            value.push(("buffer", PV::int(buffer)));
            if buffer >= self.lists[5] {
                return bad("a tensor has a buffer that is not there");
            }
            let entry = f.u32(self.lists[4] + 4 * buffer)?;
            let (size, data) = (f.u32(entry)?, f.u32(entry + 4)?);
            if size > 0 && data > 0 {
                f.has(data, size)?;
                value.push(("nbytes", PV::int(size)));
                place = Some((data, size));
            }
        }
        out.add(NodeTarget::SelfNode, "tensor", place, PV::map(value));
        Ok(())
    }
}

impl Walk for St {
    const CUT: &'static str = "the file ends before something that a table points to";

    fn next(&mut self, f: &File, out: &mut Out) -> Result<bool, Stop> {
        if self.root == 0 {
            return self.header(f, out).map(|()| false);
        }
        let Some(at) = self.graphs.get(self.graph as usize).copied() else {
            return Ok(true);
        };
        if self.list == 0 {
            return self.subgraph(f, out, at).map(|()| false);
        }
        let which = 2 * (self.list as usize - 1);
        if self.item < self.lists[which + 1] {
            f.near(self.lists[which] + 4 * self.item, 4, (4 * (self.lists[which + 1] - self.item)).min(4096))?;
            let at = f.u32(self.lists[which] + 4 * self.item)?;
            if self.list == 1 { self.node(f, out, at) } else { self.tensor(f, out, at) }?;
            self.item += 1;
        } else if self.list == 1 {
            (self.list, self.item) = (2, 0);
        } else {
            (self.graph, self.list) = (self.graph + 1, 0);
        }
        Ok(false)
    }
}

#[derive(Default)]
pub struct Tengine(Walker<St>);

impl Plugin for Tengine {
    fn manifest() -> Manifest<'static> {
        Manifest {
            id: "tengine",
            version: "0.1.0",
            kind: Kind::Native,
            abi_version: 1,
            architecture: None,
            roles: vec![Role::Parser],
            identification: Identification {
                extensions: vec![".tmfile"],
                magic: vec![],
                rank: Rank::Structure,
                supersedes: vec![],
                load_policy: LoadPolicy::Full,
                claims: vec![],
                container: Some(Container { enumerates: true, random_access: false }),
            },
            profiles: vec![],
            unipath_drivers: vec!["ns+tengine"],
            value_layout_cddl: None,
            runtime_requirements: vec![],
            inputs: 1,
            takes: vec![],
        }
    }

    fn new() -> Self {
        Tengine::default()
    }

    fn probe(&mut self, name: &str, input: &Input) -> Probe {
        // The version, zeros and an even offset say little, so the name has to agree.
        let named = name.ends_with(".tmfile");
        probe_head(input, 12, |b| Probe::Is(named && b.len() == 12 && b[..2] == [2, 0] && u32::from_le_bytes([b[8], b[9], b[10], b[11]]) >= 12))
    }

    fn step<'a>(&'a mut self, input: &'a Input<'a>) -> Output<'a> {
        self.0.step(input)
    }
}

export_plugin!(pparse_plugin_v1_tengine, Tengine);
