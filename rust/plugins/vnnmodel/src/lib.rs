//! The parser for the models of JOYY's VNN SDK (`.vnnmodel`): several small networks with half float weights, and the kernels that run them on
//! each target. Format notes: `packages/thirdparty_pparse/docs/formats/FORMAT-vnnmodel.md`. There is no specification; the layout was read
//! off public models.
//!
//! The root is `{module, versions, network_names}`, with a `header` first. Each `network` `{index, name, outputs, version, id, part, input_size,
//! macs, created, device, description, layer_count}` has a `header` and its `layer`s `{index, type, code, name, inputs, uses, attributes}`; the
//! weights of a layer are its `tensor`s `{name, dtype, shape}` (`weight`, `bias` or `slope`). Then come `names`, the names of the networks
//! again, and eight `target`s per network `{network, slot, name, layer_count}`, each a `header` and a `kernel` `{summary, before, kernel, quant,
//! after}` per layer.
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

const MAGIC: &[u8] = b"/N\0\0";
const SLOTS: u64 = 8;
const MAX_NETWORKS: u64 = 1024;
const MAX_NAMES: u64 = 1 << 20;
const MAX_TEXT: u64 = 1 << 16;
const MAX_ELEMENTS: u64 = 1 << 32;
const MAX_CONVERSIONS: u64 = 1 << 12;
const MAX_RESHAPE: u64 = 16;

const START: u64 = 0;
const NETWORK: u64 = 1;
const LAYER: u64 = 2;
const NAMES: u64 = 3;
const TARGET: u64 = 4;
const KERNEL: u64 = 5;
const DONE: u64 = 6;

fn le(b: &[u8]) -> u64 {
    b.iter().rev().fold(0, |n, x| n << 8 | u64::from(*x))
}

/// The bits of a 16-bit float as a 32-bit one.
fn half(h: u32) -> u32 {
    let (sign, e, m) = ((h & 0x8000) << 16, h >> 10 & 31, h & 0x3ff);
    sign | match (e, m) {
        (0, 0) => 0,
        (0, _) => {
            let shift = m.leading_zeros() - 21;
            (113 - shift) << 23 | (m << shift & 0x3ff) << 13
        }
        (31, _) => 0x7f80_0000 | m << 13,
        _ => (e + 112) << 23 | m << 13,
    }
}

/// Reads one after the other.
struct R<'a, 'r> {
    f: &'a File<'r>,
    at: u64,
}

impl R<'_, '_> {
    fn take(&mut self, n: u64) -> Result<&[u8], Stop> {
        let b = self.f.around(self.at, n)?;
        self.at += n;
        Ok(b)
    }
    fn uint(&mut self, n: u64) -> Result<u64, Stop> {
        let v = self.f.number(self.at, n, false)?;
        self.at += n;
        Ok(v)
    }
    fn count(&mut self, most: u64) -> Result<u64, Stop> {
        let n = self.uint(8)?;
        if n > most {
            return bad("a list is longer than it can be");
        }
        Ok(n)
    }
    fn text(&mut self) -> Result<Vec<u8>, Stop> {
        let n = self.count(MAX_TEXT)?;
        Ok(self.take(n)?.to_vec())
    }
    fn texts(&mut self, most: u64) -> Result<Vec<Vec<u8>>, Stop> {
        let n = self.count(most)?;
        (0..n).map(|_| self.text()).collect()
    }
    fn expect(&mut self, tag: &[u8]) -> Result<(), Stop> {
        if self.text()? != tag {
            return bad("a part of the model is not where it should be");
        }
        Ok(())
    }
    fn f32(&mut self) -> Result<PV, Stop> {
        Ok(PV::Float32(self.uint(4)? as u32))
    }
    fn f16(&mut self) -> Result<PV, Stop> {
        Ok(PV::Float32(half(self.uint(2)? as u32)))
    }
}

#[derive(Default, Clone)]
struct St {
    stage: u64,
    at: u64,
    /// The networks, and the place of the next of their names in the header.
    count: u64,
    name_at: u64,
    net: u64,
    /// Of the network: its layers, the place of the name of the next one and of the codes.
    layers: u64,
    layer: u64,
    layer_names: u64,
    codes: u64,
    /// Where each network has the names of its layers.
    lists: Vec<u64>,
    target: u64,
    kernels: u64,
    kernel: u64,
    here: Option<NodeTarget>,
}

impl State for St {
    fn decode(v: &Value, _: Span) -> Option<St> {
        if *v == Value::Null {
            return Some(St::default());
        }
        let mut r = StateReader::new(v, "v")?;
        let mut st = St::default();
        for f in [&mut st.stage, &mut st.at, &mut st.count, &mut st.name_at, &mut st.net, &mut st.layers, &mut st.layer, &mut st.layer_names, &mut st.codes, &mut st.target, &mut st.kernels, &mut st.kernel] {
            *f = r.u64()?;
        }
        st.lists = r.chunks()?.chunks_exact(8).map(le).collect();
        Some(st)
    }
    fn encode(&self, pool: &mut Pool) -> PV {
        let mut v = vec![PV::Str("v")];
        for n in [self.stage, self.at, self.count, self.name_at, self.net, self.layers, self.layer, self.layer_names, self.codes, self.target, self.kernels, self.kernel] {
            v.push(PV::int(n));
        }
        let lists: Vec<u8> = self.lists.iter().flat_map(|n| n.to_le_bytes()).collect();
        v.push(pool.chunks(&lists));
        PV::List(v)
    }
}

fn names(out: &mut Out, list: &[Vec<u8>]) -> PV {
    PV::List(list.iter().map(|n| out.text(n)).collect())
}

fn ints(list: &[u64]) -> PV {
    PV::List(list.iter().map(|n| PV::int(*n)).collect())
}

/// The fields of a layer after its use count, and the sizes of the arrays after them (None: as many as there are).
fn attributes(r: &mut R, kind: &[u8]) -> Result<Option<(Vec<(&'static str, PV)>, Vec<(&'static str, Option<Vec<u64>>)>)>, Stop> {
    let mut v: Vec<(&'static str, PV)> = Vec::new();
    let mut arrays = Vec::new();
    let u16s = |r: &mut R, n: usize| -> Result<Vec<u64>, Stop> { (0..n).map(|_| r.uint(2)).collect() };
    let pair = |w: &[u64], i: usize| ints(&[w[i + 1], w[i]]);
    let pads = |w: &[u64], i: usize| ints(&[w[i + 1], w[i], w[i + 3], w[i + 2]]);
    match kind {
        b"InputInfo" => v.push(("u16_0", PV::int(r.uint(2)?))),
        b"ActivationInfo" => {
            let function = r.uint(2)?;
            let (alpha, beta) = (r.f16()?, r.f16()?);
            v.extend([("activation", PV::int(function)), ("alpha", alpha), ("beta", beta), ("u16_0", PV::int(r.uint(2)?))]);
            let name = match function {
                2 => PV::Str("Relu"),
                3 => PV::Str("Relu6"),
                4 => PV::Str("LeakyRelu"),
                6 => PV::Str("Sigmoid"),
                _ => PV::Null,
            };
            v.push(("activation_name", name));
            arrays.push(("slope", None));
        }
        b"Conv2dInfo" | b"ConvTranspose2dInfo" => {
            let w = u16s(r, 13)?;
            let bias = r.uint(1)?;
            let (inputs, outputs, groups) = (w[0], w[1], w[12].max(1));
            v.extend([("in_channels", PV::int(inputs)), ("out_channels", PV::int(outputs)), ("kernel", pair(&w, 2)), ("pads", pads(&w, 4))]);
            v.extend([("stride", pair(&w, 8)), ("dilation", pair(&w, 10)), ("groups", PV::int(w[12])), ("has_bias", PV::int(bias))]);
            let (first, second) = if kind == b"Conv2dInfo" { (outputs, inputs) } else { (inputs, outputs) };
            arrays.push(("weight", Some(vec![first, second / groups, w[3], w[2]])));
            arrays.push(("bias", Some(vec![if bias != 0 { outputs } else { 0 }])));
        }
        b"AvgPool2dInfo" | b"MaxPool2dInfo" => {
            let max = kind == b"MaxPool2dInfo";
            let w = u16s(r, if max { 10 } else { 8 })?;
            v.extend([("kernel", pair(&w, 0)), ("pads", pads(&w, 2)), ("stride", pair(&w, 6))]);
            if max {
                v.push(("dilation", pair(&w, 8)));
            }
            v.push(("u8_0", PV::int(r.uint(1)?)));
            if !max {
                v.push(("u8_1", PV::int(r.uint(1)?)));
            }
        }
        b"Upsample2dInfo" => {
            let (a, b) = (r.f32()?, r.f32()?);
            v.extend([("scale_a", a), ("scale_b", b), ("u8_0", PV::int(r.uint(1)?)), ("u16_0", PV::int(r.uint(2)?))]);
        }
        b"ElementWiseOperatorInfo" => v.push(("operation", PV::int(r.uint(2)?))),
        b"ConcatenateInfo" => v.push(("axis", PV::int(r.uint(2)?))),
        b"TensorReshapeInfo" => {
            let n = r.count(MAX_RESHAPE)?;
            let w = u16s(r, n as usize)?;
            v.push(("shape", ints(&w)));
        }
        b"FullConnectionInfo" => {
            let w = u16s(r, 2)?;
            let bias = r.uint(1)?;
            v.extend([("in_features", PV::int(w[0])), ("out_features", PV::int(w[1])), ("has_bias", PV::int(bias))]);
            arrays.push(("weight", Some(vec![w[1], w[0]])));
            arrays.push(("bias", Some(vec![if bias != 0 { w[1] } else { 0 }])));
        }
        b"PixelShuffleInfo" => v.push(("scale", r.f32()?)),
        _ => return Ok(None),
    }
    Ok(Some((v, arrays)))
}

/// The parameter of a kernel: its type and its numbers, or null.
fn quant(r: &mut R, out: &mut Out) -> Result<PV, Stop> {
    let kind = r.text()?;
    let n = match kind.as_slice() {
        b"" => return Ok(PV::Null),
        b"InferenceParamActQuant" | b"InferenceParamUpsampling2DQuant" => 1,
        b"InferenceParamConv2DQuant" => 2,
        _ => return unsupported("a kernel has a parameter of a type that is not known"),
    };
    let values: Vec<u64> = (0..n).map(|_| r.uint(2)).collect::<Result<_, _>>()?;
    Ok(PV::map(vec![("type", out.text(&kind)), ("values", ints(&values))]))
}

fn conversions(r: &mut R, out: &mut Out) -> Result<PV, Stop> {
    let inputs = r.texts(MAX_CONVERSIONS)?;
    let mut list = Vec::new();
    for input in inputs {
        let kernel = r.text()?;
        let q = quant(r, out)?;
        list.push(PV::map(vec![("input", out.text(&input)), ("kernel", out.text(&kernel)), ("quant", q)]));
    }
    Ok(PV::List(list))
}

impl St {
    fn parent(&mut self, out: &mut Out, ordinal: u64) -> NodeTarget {
        *self.here.get_or_insert_with(|| out.child(NodeTarget::SelfNode, ordinal))
    }

    fn start(&mut self, f: &File, out: &mut Out) -> Result<(), Stop> {
        let head = f.up_to(0, 4)?;
        if !MAGIC.starts_with(head) {
            return bad("it does not begin as a VNN model");
        }
        let mut r = R { f, at: 0 };
        r.take(4)?;
        let module = r.text()?;
        let versions = [r.uint(4)?, r.uint(4)?];
        r.expect(b"VNModelInfoArr")?;
        let name_at = r.at;
        let list = r.texts(MAX_NETWORKS)?;
        let v = vec![("module", out.text(&module)), ("versions", ints(&versions)), ("network_names", names(out, &list))];
        out.root(PV::map(v));
        out.add(NodeTarget::SelfNode, "header", Some((0, r.at)), PV::map(vec![]));
        (self.count, self.name_at, self.at) = (list.len() as u64, name_at + 8, r.at);
        self.stage = NETWORK;
        Ok(())
    }

    fn network(&mut self, f: &File, out: &mut Out) -> Result<(), Stop> {
        if self.net == self.count {
            self.stage = NAMES;
            return Ok(());
        }
        let mut r = R { f, at: self.at };
        r.expect(b"VNModelInfo")?;
        let outputs = r.texts(MAX_NAMES)?;
        r.expect(b"NetExtraInfo")?;
        let numbers: Vec<u64> = (0..5).map(|_| r.uint(4)).collect::<Result<_, _>>()?;
        let macs = r.uint(8)?;
        r.expect(b"TimeInfo")?;
        let created: Vec<u64> = (0..6).map(|_| r.uint(4)).collect::<Result<_, _>>()?;
        let (device, description) = (r.text()?, r.text()?);
        let layer_names = r.at;
        let layers = r.count(MAX_NAMES)?;
        for _ in 0..layers {
            r.text()?;
        }
        if r.uint(8)? != layers {
            return bad("a network does not have a code for each of its layers");
        }
        let codes = r.at;
        r.take(2 * layers)?;
        let mut n = R { f, at: self.name_at };
        let name = n.text()?;
        let v = vec![
            ("index", PV::int(self.net)),
            ("name", out.text(&name)),
            ("outputs", names(out, &outputs)),
            ("version", PV::int(numbers[0])),
            ("id", PV::int(numbers[1])),
            ("part", PV::int(numbers[2])),
            ("input_size", ints(&numbers[3..5])),
            ("macs", PV::int(macs)),
            ("created", ints(&created)),
            ("device", out.text(&device)),
            ("description", out.text(&description)),
            ("layer_count", PV::int(layers)),
        ];
        let node = out.add(NodeTarget::SelfNode, "network", None, PV::map(v));
        out.add(node, "header", Some((self.at, r.at - self.at)), PV::map(vec![]));
        self.here = Some(node);
        self.lists.push(layer_names);
        (self.name_at, self.at, self.layers, self.layer, self.layer_names, self.codes) = (n.at, r.at, layers, 0, layer_names + 8, codes);
        self.stage = LAYER;
        Ok(())
    }

    fn layer(&mut self, f: &File, out: &mut Out) -> Result<(), Stop> {
        if self.layer == self.layers {
            (self.stage, self.here) = (NETWORK, None);
            self.net += 1;
            return Ok(());
        }
        let mut r = R { f, at: self.at };
        let kind = r.text()?;
        let code = r.uint(2)?;
        let name = r.text()?;
        let mut listed = R { f, at: self.layer_names };
        if name != listed.text()? || code != f.number(self.codes + 2 * self.layer, 2, false)? {
            return bad("a layer is not the one that the network lists");
        }
        let inputs = r.texts(MAX_NAMES)?;
        let uses = r.uint(2)?;
        let Some((fields, arrays)) = attributes(&mut r, &kind)? else { return unsupported("a layer is of a type that is not known") };
        let mut tensors = Vec::new();
        for (part, shape) in arrays {
            let count = r.count(MAX_ELEMENTS)?;
            if shape.as_ref().is_some_and(|s| s.iter().try_fold(1u64, |n, d| n.checked_mul(*d)) != Some(count)) {
                return bad("a layer does not have as many weights as its sizes say");
            }
            f.has(r.at, 2 * count)?;
            if count > 0 {
                tensors.push((part, shape.unwrap_or(vec![count]), r.at, 2 * count));
            }
            r.at += 2 * count;
        }
        let parent = self.parent(out, 1 + self.net);
        let mut v = vec![("index", PV::int(self.layer)), ("type", out.text(&kind)), ("code", PV::int(code)), ("name", out.text(&name)), ("inputs", names(out, &inputs)), ("uses", PV::int(uses))];
        let fields = fields.into_iter().map(|(k, x)| (PV::Str(k), x)).collect();
        v.push(("attributes", PV::Map(fields)));
        let node = out.add(parent, "layer", Some((self.at, r.at - self.at)), PV::map(v));
        for (part, shape, at, bytes) in tensors {
            out.add(node, "tensor", Some((at, bytes)), PV::map(vec![("name", PV::Str(part)), ("dtype", PV::Str("float16")), ("shape", ints(&shape))]));
        }
        (self.at, self.layer_names) = (r.at, listed.at);
        self.layer += 1;
        Ok(())
    }

    fn names(&mut self, f: &File, out: &mut Out) -> Result<(), Stop> {
        let mut r = R { f, at: self.at };
        let list = r.texts(MAX_NETWORKS)?;
        // The list of the header again.
        let mut first = R { f, at: 0 };
        first.take(4)?;
        first.text()?;
        first.take(8)?;
        first.text()?;
        if first.texts(MAX_NETWORKS)? != list {
            return bad("the kernels are of other networks than the model has");
        }
        out.add(NodeTarget::SelfNode, "names", Some((self.at, r.at - self.at)), PV::map(vec![]));
        (self.at, self.stage, self.target) = (r.at, TARGET, 0);
        Ok(())
    }

    fn target(&mut self, f: &File, out: &mut Out) -> Result<(), Stop> {
        if self.target == self.count * SLOTS {
            self.stage = DONE;
            return Ok(());
        }
        let network = self.target / SLOTS;
        let mut r = R { f, at: self.at };
        let name = r.text()?;
        let layers = r.texts(MAX_NAMES)?;
        if !layers.is_empty() {
            let mut listed = R { f, at: self.lists[network as usize] };
            if listed.texts(MAX_NAMES)? != layers {
                return bad("a target lists other layers than its network has");
            }
        }
        let v = vec![("network", PV::int(network)), ("slot", PV::int(self.target % SLOTS)), ("name", out.text(&name)), ("layer_count", PV::int(layers.len() as u64))];
        let node = out.add(NodeTarget::SelfNode, "target", None, PV::map(v));
        out.add(node, "header", Some((self.at, r.at - self.at)), PV::map(vec![]));
        self.here = Some(node);
        (self.at, self.kernels, self.kernel, self.stage) = (r.at, layers.len() as u64, 0, KERNEL);
        Ok(())
    }

    fn kernel(&mut self, f: &File, out: &mut Out) -> Result<(), Stop> {
        if self.kernel == self.kernels {
            (self.stage, self.here) = (TARGET, None);
            self.target += 1;
            return Ok(());
        }
        let mut r = R { f, at: self.at };
        let summary = r.text()?;
        let before = conversions(&mut r, out)?;
        let name = r.text()?;
        let q = quant(&mut r, out)?;
        let after = conversions(&mut r, out)?;
        let v = vec![("summary", out.text(&summary)), ("before", before), ("kernel", out.text(&name)), ("quant", q), ("after", after)];
        let parent = self.parent(out, 2 + self.count + self.target);
        out.add(parent, "kernel", Some((self.at, r.at - self.at)), PV::map(v));
        self.at = r.at;
        self.kernel += 1;
        Ok(())
    }
}

impl Walk for St {
    const CUT: &'static str = "the file ends before what the model says";

    fn begin(&mut self) {
        self.here = None;
    }

    fn next(&mut self, f: &File, out: &mut Out) -> Result<bool, Stop> {
        let saved = self.clone();
        let done = match self.stage {
            START => self.start(f, out),
            NETWORK => self.network(f, out),
            LAYER => self.layer(f, out),
            NAMES => self.names(f, out),
            TARGET => self.target(f, out),
            KERNEL => self.kernel(f, out),
            _ => return Ok(true),
        };
        if let Err(Stop::Miss(m)) = done {
            *self = saved;
            return Err(Stop::Miss(m));
        }
        done.map(|_| self.stage == DONE)
    }

    fn length(&self, whole: u64) -> u64 {
        if self.stage == DONE { self.at.min(whole) } else { whole }
    }
}

#[derive(Default)]
pub struct VnnModel(Walker<St>);

impl Plugin for VnnModel {
    fn manifest() -> Manifest<'static> {
        Manifest {
            id: "vnnmodel",
            version: "0.1.0",
            kind: Kind::Native,
            abi_version: 1,
            architecture: None,
            roles: vec![Role::Parser],
            identification: Identification {
                extensions: vec![".vnnmodel"],
                magic: vec![(0, MAGIC)],
                rank: Rank::Structure,
                supersedes: vec![],
                load_policy: LoadPolicy::Full,
                claims: vec![],
                container: None,
            },
            profiles: vec![],
            unipath_drivers: vec!["ns+vnnmodel"],
            value_layout_cddl: None,
            runtime_requirements: vec![],
            inputs: 1,
            takes: vec![],
        }
    }

    fn new() -> Self {
        VnnModel::default()
    }

    /// The magic is two letters and zeros: the name of the module and `VNModelInfoArr` have to follow.
    fn probe(&mut self, _name: &str, input: &Input) -> Probe {
        probe_head(input, 64, |b| {
            let n = b.get(4..12).map_or(u64::MAX, le);
            let at = 12 + n as usize + 8;
            Probe::Is(b.starts_with(MAGIC) && n <= 32 && b.get(at..at + 8).is_some_and(|c| le(c) == 14) && b.get(at + 8..at + 22) == Some(b"VNModelInfoArr"))
        })
    }

    fn step<'a>(&'a mut self, input: &'a Input<'a>) -> Output<'a> {
        self.0.step(input)
    }
}

export_plugin!(pparse_plugin_v1_vnnmodel, VnnModel);
