//! The parser for the two files of a TNN model: the graph, `.tnnproto`, which is text, and the weights, `.tnnmodel`.
//! Format notes: `packages/thirdparty_pparse/docs/formats/FORMAT-tnn.md`.
//!
//! The root of a graph is `{form: "graph", version, blob_count, inputs, blobs, outputs, layer_count}` with a `layer` child for each layer, `{type, name, inputs, outputs, params}`;
//! `params` are words without names. The root of the weights is `{form: "weights", version, resource_count}` with a `resource` child for each layer that has some,
//! `{type, type_id, name, fields}`, and after it a `tensor` child for each of its tensors, whose span is the data and whose value is `{name, layer, part, dtype, nbytes, shape}`,
//! with the name `layer.part`. Files of version 1 have no shapes. Constants are `tensor` children without `layer` and `part`. The weights have no table: a layer type that is not known here ends the reading, and what is left is a `rest` child.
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

const V1: u32 = 0xFABC_0002;
const V2: u32 = 0xFABC_0004;
/// The loader refuses more.
const MAX_LAYERS: u64 = 10000;
const MAX_RECORD: u64 = 1 << 20;
const MAX_STRING: u64 = 1 << 16;
const MAX_RANK: u64 = 32;
/// The types and how many bytes they have.
const TYPES: [(&str, u64); 7] = [("F32", 4), ("F16", 2), ("I8", 1), ("I32", 4), ("BF16", 2), ("I64", 8), ("U32", 4)];
/// What the weights of a layer are, in order: `s` a text, `i` a number, `b` a byte that is a bool, `r` a tensor, `q` the scale of 8 bit data (in newer files after its zero point).
/// `?name`: only if that number is not 0, or that tensor has the type.
const RESOURCES: [(&str, &str); 44] = [
    ("Convolution", "s:stored_name i:has_bias r:filter r:bias?has_bias q:?filter=I8"),
    ("Convolution_nhwc", "s:stored_name i:has_bias r:filter r:bias?has_bias q:?filter=I8"),
    ("QuantizedConvolution", "s:stored_name i:has_bias r:filter r:bias?has_bias q:?filter=I8"),
    ("QuantizedConvolution_nhwc", "s:stored_name i:has_bias r:filter r:bias?has_bias q:?filter=I8"),
    ("DynamicRangeQuantizedConvolution", "s:stored_name i:has_bias r:filter r:bias?has_bias q:?filter=I8"),
    ("Convolution1D", "s:stored_name i:has_bias r:filter r:bias?has_bias"),
    ("Convolution3D", "s:stored_name i:has_bias r:filter r:bias?has_bias"),
    ("Deconvolution", "s:stored_name i:has_bias r:filter r:bias?has_bias q:?filter=I8"),
    ("InnerProduct", "s:stored_name r:weight r:bias q:?weight=I8"),
    ("InnerProduct_nhwc", "s:stored_name r:weight r:bias q:?weight=I8"),
    ("QuantizedInnerProduct", "s:stored_name r:weight r:bias q:?weight=I8"),
    ("DynamicRangeQuantizedInnerProduct", "s:stored_name r:weight r:bias q:?weight=I8"),
    ("BatchNormalization", "r:scale r:bias"),
    ("BatchNormCxx", "r:scale r:bias"),
    ("BatchNormCxx_nhwc", "r:scale r:bias"),
    ("InstBatchNormCxx", "r:scale r:bias"),
    ("BiasAdd", "r:bias"),
    ("QuantizedBiasAdd", "r:bias"),
    ("QuantizedSum", "r:bias"),
    ("BlobScale", "q: r:bias"),
    ("Const", "r:weight"),
    ("ConstantOfShape", "r:value"),
    ("DetectionPostProcess", "s:stored_name r:anchors"),
    ("Gather", "i:data_in_resource r:data?data_in_resource i:indices_in_resource r:indices?indices_in_resource r:scale_data?data=I8"),
    ("DynamicRangeQuantizedGather", "i:data_in_resource r:data?data_in_resource i:indices_in_resource r:indices?indices_in_resource r:scale_data?data=I8"),
    ("HDRGuide", "r:ccm_weight r:ccm_bias r:shifts r:slopes r:projection_weight r:projection_bias"),
    ("MatMul", "r:weight r:scale?weight=I8"),
    ("DynamicRangeQuantizedMatMul", "r:weight r:scale?weight=I8"),
    ("PReLU", "s:stored_name r:slope"),
    ("PReLU_nhwc", "s:stored_name r:slope"),
    ("Scale", "s:stored_name i:has_bias r:scale r:bias?has_bias"),
    ("Scatter", "b:has_indices r:indices?has_indices b:has_updates r:updates?has_updates"),
    ("ScatterND", "b:has_indices r:indices?has_indices b:has_updates r:updates?has_updates"),
    ("Add", "r:element"),
    ("QuantizedAdd", "r:element"),
    ("And", "r:element"),
    ("Div", "r:element"),
    ("Greater", "r:element"),
    ("Less", "r:element"),
    ("Maximum", "r:element"),
    ("Minimum", "r:element"),
    ("Mul", "r:element"),
    ("SquaredDifference", "r:element"),
    ("Sub", "r:element"),
];

/// `form`: 0 not known yet, 1 graph, 2 weights, 3 the constants after the weights.
struct St {
    at: u64,
    form: u64,
    version: u64,
    count: u64,
    done: u64,
}

impl State for St {
    fn decode(v: &Value, _: Span) -> Option<St> {
        if *v == Value::Null {
            return Some(St { at: 0, form: 0, version: 0, count: 0, done: 0 });
        }
        let mut r = StateReader::new(v, "t")?;
        Some(St { at: r.u64()?, form: r.u64()?, version: r.u64()?, count: r.u64()?, done: r.u64()? })
    }
    fn encode(&self, _: &mut Pool) -> PV {
        PV::List(vec![PV::Str("t"), PV::int(self.at), PV::int(self.form), PV::int(self.version), PV::int(self.count), PV::int(self.done)])
    }
}

fn version(magic: u64) -> Option<u64> {
    [V1, V2].iter().position(|m| u64::from(*m) == magic).map(|n| n as u64 + 1)
}

/// The words up to the next comma, and where it ends. The loader drops quotes and line ends before it looks for words.
struct Words(Vec<u8>, u64);

impl Words {
    fn read(f: &File, at: u64, most: u64) -> Result<Words, Stop> {
        match f.until(at, b',', most)? {
            Some(b) => Ok(Words(b.iter().copied().filter(|c| !matches!(c, b'"' | b'\n')).collect(), at + b.len() as u64 + 1)),
            None => bad("a record is too long"),
        }
    }
    fn all(&self) -> Vec<&[u8]> {
        self.0.split(u8::is_ascii_whitespace).filter(|w| !w.is_empty()).collect()
    }
}

fn number(word: &[u8]) -> Result<i64, Stop> {
    match core::str::from_utf8(word).ok().and_then(|s| s.parse().ok()) {
        Some(n) => Ok(n),
        None => bad("a word is not a number"),
    }
}

fn count(word: &[u8]) -> Result<u64, Stop> {
    u64::try_from(number(word)?).or_else(|_| bad("a count is negative"))
}

fn texts(out: &mut Out, words: &[&[u8]]) -> PV {
    PV::List(words.iter().map(|w| out.text(w)).collect())
}

/// `1 <blobs> 1 <magic>`; the first files have no magic.
fn header(words: &[&[u8]]) -> Option<(u64, u64)> {
    let (blobs, version) = match words {
        [b"1", blobs, b"1"] => (blobs, 0),
        [b"1", blobs, b"1", magic] => (blobs, version(count(magic).ok()?)?),
        _ => return None,
    };
    Some((count(blobs).ok()?, version))
}

/// A text of the weights, and where it ends.
fn string<'f>(f: &'f File, at: u64) -> Result<(&'f [u8], u64), Stop> {
    let n = f.u32(at)?;
    if n > MAX_STRING {
        return bad("a text is too long");
    }
    Ok((f.get(at + 4, n)?, at + 4 + n))
}

struct Tensor {
    name: Vec<u8>,
    dtype: (&'static str, u64),
    shape: Option<Vec<i32>>,
    data: (u64, u64),
}

impl Tensor {
    /// `magic, type, bytes`, in version 2 the shape, and the data.
    fn read(f: &File, at: u64, name: &[u8]) -> Result<Tensor, Stop> {
        let (magic, kind, size) = (f.u32(at)?, f.u32(at + 4)?, f.i32(at + 8)?);
        let (Some(version), Some(dtype)) = (version(magic), TYPES.get(kind as usize)) else {
            return bad("a tensor does not begin as one");
        };
        let size = size.max(0) as u64;
        let (mut data, mut shape) = (at + 12, None);
        if size > 0 && version == 2 {
            let rank = f.u32(data)?;
            if rank > MAX_RANK {
                return bad("a tensor has too many dimensions");
            }
            shape = Some(f.get(data + 4, 4 * rank)?.as_chunks::<4>().0.iter().map(|c| i32::from_le_bytes(*c)).collect());
            data += 4 + 4 * rank;
        }
        f.has(data, size)?;
        Ok(Tensor { name: name.to_vec(), dtype: *dtype, shape, data: (data, size) })
    }
    fn end(&self) -> u64 {
        self.data.0 + self.data.1
    }
    fn add(self, out: &mut Out, layer: Option<&[u8]>) {
        let name = match layer {
            Some(layer) => out.text(&[layer, b".", &self.name].concat()),
            None => out.text(&self.name),
        };
        let mut value = vec![("name", name)];
        if let Some(layer) = layer {
            value.extend([("layer", out.text(layer)), ("part", out.text(&self.name))]);
        }
        value.extend([("dtype", PV::Str(self.dtype.0)), ("nbytes", PV::int(self.data.1))]);
        if let Some(shape) = self.shape {
            value.push(("shape", PV::List(shape.into_iter().map(|n| PV::Int(n.into())).collect())));
        }
        out.add(NodeTarget::SelfNode, "tensor", Some(self.data), PV::map(value));
    }
}

impl St {
    fn graph(&mut self, f: &File, out: &mut Out) -> Result<(), Stop> {
        let first = Words::read(f, 0, MAX_RECORD)?;
        let Some((blobs, version)) = header(&first.all()) else {
            return bad("it does not begin as a graph of TNN");
        };
        let mut records = Vec::new();
        let mut at = first.1;
        for _ in 0..4 {
            let w = Words::read(f, at, MAX_RECORD.saturating_sub(at).max(1))?;
            at = w.1;
            records.push(w);
        }
        let mut inputs = Vec::new();
        for words in records[0].all().split(|w| *w == b":").filter(|w| !w.is_empty()) {
            let numbers = words[1..].iter().map(|w| number(w)).collect::<Result<Vec<_>, _>>()?;
            let (shape, dtype) = match &numbers[..] {
                all if version < 2 => (all, "F32"),
                [rank, shape @ .., dtype] if *rank == shape.len() as i64 => (shape, usize::try_from(*dtype).ok().and_then(|n| TYPES.get(n)).map_or("", |t| t.0)),
                _ => return bad("the rank of an input is not the number of its dimensions"),
            };
            let mut value = vec![("name", out.text(words[0])), ("shape", PV::List(shape.iter().map(|n| PV::Int((*n).into())).collect()))];
            if !dtype.is_empty() {
                value.push(("dtype", PV::Str(dtype)));
            }
            inputs.push(PV::map(value));
        }
        let layers = match records[3].all()[..] {
            [n] => count(n)?,
            _ => return bad("the number of layers is not there"),
        };
        let (all, outputs) = (texts(out, &records[1].all()), texts(out, &records[2].all()));
        out.root(PV::map(vec![
            ("form", PV::Str("graph")),
            ("version", PV::int(version)),
            ("blob_count", PV::int(blobs)),
            ("inputs", PV::List(inputs)),
            ("blobs", all),
            ("outputs", outputs),
            ("layer_count", PV::int(layers)),
        ]));
        *self = St { at, form: 1, version, count: layers, done: 0 };
        Ok(())
    }

    /// The loader does not mind the number of layers and reads to the end.
    fn layer(&mut self, f: &File, out: &mut Out) -> Result<bool, Stop> {
        if self.done >= self.count {
            let left = f.up_to(self.at, 4096)?;
            if left.len() < 4096 && left.iter().all(|c| matches!(c, b'"' | b' ' | b'\r' | b'\n' | b'\t' | 0)) {
                return Ok(true);
            }
        }
        let record = Words::read(f, self.at, MAX_RECORD)?;
        let words = record.all();
        if !words.is_empty() {
            let [kind, name, inputs, outputs, rest @ ..] = &words[..] else {
                return bad("a layer is not a type, a name and two numbers");
            };
            let (inputs, outputs) = (count(inputs)?, count(outputs)?);
            if inputs > MAX_RECORD || outputs > MAX_RECORD || inputs + outputs > rest.len() as u64 {
                return bad("the blobs of a layer do not fit its record");
            }
            let (inputs, rest) = rest.split_at(inputs as usize);
            let (outputs, params) = rest.split_at(outputs as usize);
            let value = vec![("type", out.text(kind)), ("name", out.text(name)), ("inputs", texts(out, inputs)), ("outputs", texts(out, outputs)), ("params", texts(out, params))];
            out.add(NodeTarget::SelfNode, "layer", Some((self.at, record.1 - self.at)), PV::map(value));
            self.done += 1;
        }
        self.at = record.1;
        Ok(false)
    }

    fn weights(&mut self, f: &File, out: &mut Out) -> Result<(), Stop> {
        let first = f.u32(0)?;
        let (version, word, at) = match version(first) {
            Some(v) => (v, f.u32(4)?, 8),
            None => (0, first, 4),
        };
        // Nothing says what the first three bits are.
        let count = word & 0x1FFF_FFFF;
        if count >= MAX_LAYERS {
            return bad("the number of layers with weights cannot be right");
        }
        out.root(PV::map(vec![("form", PV::Str("weights")), ("version", PV::int(version)), ("resource_count", PV::int(count))]));
        *self = St { at, form: 2, version, count, done: 0 };
        Ok(())
    }

    /// `type, name of the type, name of the layer`; the type says what follows.
    fn resource(&mut self, f: &File, out: &mut Out) -> Result<(), Stop> {
        f.near(self.at, 4, 4096)?;
        let id = f.i32(self.at)?;
        let (kind, at) = string(f, self.at + 4)?;
        let Some((_, steps)) = RESOURCES.iter().find(|r| r.0.as_bytes() == kind) else {
            return unsupported("nothing says how long the weights of this type of layer are");
        };
        let (name, mut at) = string(f, at)?;
        let (mut fields, mut numbers, mut tensors): (_, Vec<(&str, u64)>, Vec<Tensor>) = (Vec::new(), Vec::new(), Vec::new());
        for step in steps.split(' ') {
            let (how, rest) = step.split_once(':').unwrap_or((step, ""));
            let (name, when) = rest.split_once('?').unwrap_or((rest, ""));
            let holds = match when.split_once('=') {
                Some((tensor, dtype)) => tensors.iter().any(|t| t.name == tensor.as_bytes() && t.dtype.0 == dtype && t.data.1 > 0),
                None => when.is_empty() || numbers.iter().any(|n| n.0 == when && n.1 != 0),
            };
            if !holds {
                continue;
            }
            match how {
                "s" => {
                    let (b, end) = string(f, at)?;
                    fields.push((name, out.text(b)));
                    at = end;
                }
                "i" | "b" => {
                    let width = if how == "i" { 4 } else { 1 };
                    let n = f.uint(at, width)?;
                    fields.push((name, PV::Int((n as u32 as i32).into())));
                    numbers.push((name, n));
                    at += width;
                }
                "r" => {
                    let t = Tensor::read(f, at, name.as_bytes())?;
                    at = t.end();
                    tensors.push(t);
                }
                _ => {
                    let mut t = Tensor::read(f, at, b"scale")?;
                    at = t.end();
                    if t.dtype.0 == "I8" && t.data.1 > 0 {
                        t.name = b"zero_point".to_vec();
                        tensors.push(t);
                        t = Tensor::read(f, at, b"scale")?;
                        at = t.end();
                    }
                    tensors.push(t);
                }
            }
        }
        let value = PV::map(vec![("type", out.text(kind)), ("type_id", PV::Int(id.into())), ("name", out.text(name)), ("fields", PV::map(fields))]);
        out.add(NodeTarget::SelfNode, "resource", Some((self.at, at - self.at)), value);
        for t in tensors {
            t.add(out, Some(name));
        }
        (self.at, self.done) = (at, self.done + 1);
        Ok(())
    }

    fn constant(&mut self, f: &File, out: &mut Out) -> Result<(), Stop> {
        let (name, at) = string(f, self.at)?;
        let t = Tensor::read(f, at, name)?;
        (self.at, self.done) = (t.end(), self.done + 1);
        t.add(out, None);
        Ok(())
    }

    /// What is left stays one node.
    fn rest(&self, f: &File, out: &mut Out) {
        let left = f.end().saturating_sub(self.at);
        if left > 0 {
            out.add(NodeTarget::SelfNode, "rest", Some((self.at, left)), PV::Null);
        }
    }
}

impl Walk for St {
    const CUT: &'static str = "the file ends inside a layer or its weights";

    fn next(&mut self, f: &File, out: &mut Out) -> Result<bool, Stop> {
        match self.form {
            0 if f.get(0, 1)? == b"\"" => self.graph(f, out)?,
            0 => self.weights(f, out)?,
            1 => return self.layer(f, out),
            _ if self.done < self.count => {
                let found = if self.form == 2 { self.resource(f, out) } else { self.constant(f, out) };
                if let Err(Stop::Bad(..)) = found {
                    self.rest(f, out);
                }
                found?;
            }
            2 if self.at < f.end() => {
                let (magic, count) = (f.u32(self.at)?, f.u32(self.at + 4)?);
                if version(magic).is_none() || count > 1 << 20 {
                    self.rest(f, out);
                    return bad("what comes after the weights is not a list of constants");
                }
                (self.at, self.form, self.count, self.done) = (self.at + 8, 3, count, 0);
            }
            _ => {
                self.rest(f, out);
                return Ok(true);
            }
        }
        Ok(false)
    }
}

fn is(b: &[u8]) -> bool {
    if b.first() == Some(&b'"') {
        let first = b.split(|c| *c == b',').next().unwrap_or(b);
        let clean: Vec<u8> = first.iter().copied().filter(|c| !matches!(c, b'"' | b'\n')).collect();
        return first.len() < b.len() && header(&Words(clean, 0).all()).is_some();
    }
    let Some(magic) = b.first_chunk::<4>().map(|c| u32::from_le_bytes(*c)) else {
        return false;
    };
    // The first files have no magic, but a count, a number and the name of a layer type.
    let named = || RESOURCES.iter().any(|r| b.get(8..).is_some_and(|b| b.starts_with(&(r.0.len() as u32).to_le_bytes()) && b[4..].starts_with(r.0.as_bytes())));
    magic == V1 || magic == V2 || (u64::from(magic) < MAX_LAYERS && named())
}

#[derive(Default)]
pub struct Tnn(Walker<St>);

impl Plugin for Tnn {
    fn manifest() -> Manifest<'static> {
        Manifest {
            id: "tnn",
            version: "0.1.0",
            kind: Kind::Native,
            abi_version: 1,
            architecture: None,
            roles: vec![Role::Parser],
            identification: Identification {
                extensions: vec![".tnnproto", ".tnnmodel"],
                magic: vec![],
                rank: Rank::Structure,
                supersedes: vec![],
                load_policy: LoadPolicy::Full,
                claims: vec![],
                container: Some(Container { enumerates: true, random_access: false }),
            },
            profiles: vec![],
            unipath_drivers: vec!["ns+tnn"],
            value_layout_cddl: None,
            runtime_requirements: vec![],
            inputs: 1,
            takes: vec![],
        }
    }

    fn new() -> Self {
        Tnn::default()
    }

    fn probe(&mut self, _name: &str, input: &Input) -> Probe {
        probe_head(input, 256, |b| Probe::Is(is(b)))
    }

    fn step<'a>(&'a mut self, input: &'a Input<'a>) -> Output<'a> {
        self.0.step(input)
    }
}

export_plugin!(pparse_plugin_v1_tnn, Tnn);
