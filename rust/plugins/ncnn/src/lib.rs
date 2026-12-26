//! The parser for graphs of ncnn: `.param` (text) and `.param.bin` (binary), and for those of PNNX, which have the same form.
//! Format notes: `packages/thirdparty_pparse/docs/formats/FORMAT-ncnn.md`.
//!
//! The root is `{encoding, layer_count, blob_count}`. Each layer is a `layer` child, `{type, name, inputs, outputs, params}`. A binary graph has no names: blobs are
//! numbers there, and `type_index` is the number of the type. `params` has the numbers of the parameters as keys (PNNX: names). A binary graph does not say which of its 32 bits
//! are floats: they are integers here. What comes after the last layer is a `rest` child.
//!
//! The weights are in a `.bin` that says nothing by itself (`#ns+bytes:`). A part of it is `tiny.bin#dat+slice:/?offset=N&length=N`.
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

const MAGIC: u64 = 7_767_517;
const MAX_COUNT: u64 = 1_000_000;
const MAX_LINE: u64 = 1 << 20;
const MAX_PARAMS: i64 = 32;
/// Of a layer in a binary graph.
const MAX_LAYER: u64 = 1 << 20;
const CUSTOM: usize = 1 << 8;
/// The types by their number in a binary graph.
const TYPES: [&str; 111] = [
    "AbsVal", "ArgMax", "BatchNorm", "Bias", "BNLL", "Concat", "Convolution", "Crop", "Deconvolution", "Dropout", "Eltwise", "ELU", "Embed", "Exp",
    "Flatten", "InnerProduct", "Input", "Log", "LRN", "MemoryData", "MVN", "Pooling", "Power", "PReLU", "Proposal", "Reduction", "ReLU", "Reshape",
    "ROIPooling", "Scale", "Sigmoid", "Slice", "Softmax", "Split", "SPP", "TanH", "Threshold", "Tile", "RNN", "LSTM", "BinaryOp", "UnaryOp",
    "ConvolutionDepthWise", "Padding", "Squeeze", "ExpandDims", "Normalize", "Permute", "PriorBox", "DetectionOutput", "Interp",
    "DeconvolutionDepthWise", "ShuffleChannel", "InstanceNorm", "Clip", "Reorg", "YoloDetectionOutput", "Quantize", "Dequantize",
    "Yolov3DetectionOutput", "PSROIPooling", "ROIAlign", "Packing", "Requantize", "Cast", "HardSigmoid", "SELU", "HardSwish", "Noop", "PixelShuffle",
    "DeepCopy", "Mish", "StatisticsPooling", "Swish", "Gemm", "GroupNorm", "LayerNorm", "Softplus", "GRU", "MultiHeadAttention", "GELU",
    "Convolution1D", "Pooling1D", "ConvolutionDepthWise1D", "Convolution3D", "ConvolutionDepthWise3D", "Pooling3D", "MatMul", "Deconvolution1D",
    "DeconvolutionDepthWise1D", "Deconvolution3D", "DeconvolutionDepthWise3D", "Einsum", "DeformableConv2D", "GLU", "Fold", "Unfold", "GridSample",
    "CumulativeSum", "CopyTo", "Erf", "Diag", "CELU", "Shrink", "RMSNorm", "Spectrogram", "InverseSpectrogram", "Flip", "SDPA", "RotaryEmbed",
    "SwiGLU",
];

/// Where it is, how many layers there are and were read. `form`: 0 text, 1 text of the first releases, 2 binary.
struct St {
    at: u64,
    form: u64,
    layers: u64,
    blobs: u64,
    done: u64,
}

impl State for St {
    fn decode(v: &Value, _: Span) -> Option<St> {
        if *v == Value::Null {
            return Some(St { at: 0, form: 0, layers: 0, blobs: 0, done: 0 });
        }
        let mut r = StateReader::new(v, "n")?;
        Some(St { at: r.u64()?, form: r.u64()?, layers: r.u64()?, blobs: r.u64()?, done: r.u64()? })
    }
    fn encode(&self, _: &mut Pool) -> PV {
        PV::List(vec![PV::Str("n"), PV::int(self.at), PV::int(self.form), PV::int(self.layers), PV::int(self.blobs), PV::int(self.done)])
    }
}

/// The words of a line. One like `6="a b"` goes to the second quote.
fn words(line: &[u8]) -> Vec<&[u8]> {
    let (mut out, mut i) = (Vec::new(), 0);
    while i < line.len() {
        if line[i].is_ascii_whitespace() {
            i += 1;
            continue;
        }
        let start = i;
        while i < line.len() && !line[i].is_ascii_whitespace() {
            if line[i..].starts_with(b"=\"") {
                if let Some(n) = line[i + 2..].iter().position(|c| *c == b'"') {
                    i += n + 2;
                }
            }
            i += 1;
        }
        out.push(&line[start..i]);
    }
    out
}

fn count(word: &[u8]) -> Option<u64> {
    if word.is_empty() || word.len() > 9 || !word.iter().all(u8::is_ascii_digit) {
        return None;
    }
    Some(word.iter().fold(0, |n, c| n * 10 + u64::from(c - b'0')))
}

fn integer(word: &[u8]) -> Option<i64> {
    core::str::from_utf8(word).ok()?.parse().ok()
}

/// A number as ncnn writes it, or a text.
fn number(out: &mut Out, word: &[u8]) -> PV {
    if let Some(n) = integer(word) {
        return PV::Int(n.into());
    }
    if word.iter().any(u8::is_ascii_digit) && word.iter().all(|c| matches!(c, b'0'..=b'9' | b'+' | b'-' | b'.' | b'e' | b'E')) {
        if let Some(x) = core::str::from_utf8(word).ok().and_then(|s| s.parse::<f64>().ok()).filter(|x| x.is_finite()) {
            return PV::Float64(x.to_bits());
        }
    }
    out.text(word)
}

fn numbers(out: &mut Out, words: &[u8]) -> Vec<PV> {
    words.split(|c| *c == b',').filter(|w| !w.is_empty()).map(|w| number(out, w)).collect()
}

/// `key=value`, or none if there is no key or an array has another length than it says.
fn param(out: &mut Out, word: &[u8]) -> Option<(Vec<u8>, PV)> {
    let at = word.iter().position(|c| *c == b'=').filter(|n| *n > 0)?;
    let (key, value) = (&word[..at], &word[at + 1..]);
    let Some(index) = integer(key) else {
        return Some((key.to_vec(), out.text(value)));
    };
    if index <= -23300 {
        let (n, items) = value.split_at(value.iter().position(|c| *c == b',').unwrap_or(value.len()));
        let items = numbers(out, items);
        return (count(n) == Some(items.len() as u64)).then(|| (digits((-23300 - index) as u64), PV::List(items)));
    }
    let value = match value {
        [b'"', text @ .., b'"'] => out.text(text),
        [first, ..] if value.contains(&b',') && !first.is_ascii_alphabetic() => PV::List(numbers(out, value)),
        _ => number(out, value),
    };
    Some((key.to_vec(), value))
}

/// A map cannot have a key twice: the last one stays, as in ncnn.
#[derive(Default)]
struct Params(Vec<(Vec<u8>, PV)>);

impl Params {
    fn set(&mut self, key: Vec<u8>, value: PV) {
        match self.0.iter_mut().find(|(k, _)| *k == key) {
            Some(old) => old.1 = value,
            None => self.0.push((key, value)),
        }
    }
    fn value(self, out: &mut Out) -> PV {
        PV::Map(self.0.into_iter().map(|(k, v)| (out.text(&k), v)).collect())
    }
}

impl St {
    fn header(&mut self, f: &File, out: &mut Out) -> Result<(), Stop> {
        if f.u32(0)? == MAGIC {
            let (layers, blobs) = (f.u32(4)?, f.u32(8)?);
            return self.begin(out, 2, 12, layers, blobs);
        }
        let mut at = 0;
        for form in [1, 0] {
            let Some(line) = f.until(at, b'\n', MAX_LINE)? else {
                return bad("a line is too long");
            };
            let (found, next) = (words(line), at + line.len() as u64 + 1);
            match found[..] {
                [layers, blobs] => {
                    let (Some(layers), Some(blobs)) = (count(layers), count(blobs)) else {
                        return bad("the numbers of layers and blobs are not there");
                    };
                    return self.begin(out, form, next, layers, blobs);
                }
                [magic] if form == 1 && count(magic) == Some(MAGIC) => at = next,
                _ => break,
            }
        }
        bad("it does not begin as a graph of ncnn")
    }

    fn begin(&mut self, out: &mut Out, form: u64, at: u64, layers: u64, blobs: u64) -> Result<(), Stop> {
        if layers == 0 || layers > MAX_COUNT || blobs > MAX_COUNT {
            return bad("the numbers of layers and blobs cannot be right");
        }
        *self = St { at, form, layers, blobs, done: 0 };
        let encoding = PV::Str(if form == 2 { "binary" } else { "text" });
        out.root(PV::map(vec![("encoding", encoding), ("layer_count", PV::int(layers)), ("blob_count", PV::int(blobs))]));
        Ok(())
    }

    fn text(&mut self, f: &File, out: &mut Out) -> Result<(), Stop> {
        let Some(line) = f.until(self.at, b'\n', MAX_LINE)? else {
            return bad("a line is too long");
        };
        let (found, size) = (words(line), line.len() as u64);
        if !found.is_empty() {
            let (Some(inputs), Some(outputs)) = (found.get(2).and_then(|w| count(w)), found.get(3).and_then(|w| count(w))) else {
                return bad("a layer is not a type, a name and two numbers");
            };
            let (inputs, rest) = (inputs as usize, &found[4..]);
            let all = inputs + outputs as usize;
            if all > rest.len() {
                return bad("the blobs of a layer do not fit its line");
            }
            let (mut params, mut wrong) = (Params::default(), false);
            for (i, word) in rest[all..].iter().enumerate() {
                match param(out, word) {
                    Some((k, v)) => params.set(k, v),
                    None if self.form == 1 && !word.contains(&b'=') => {
                        let v = number(out, word);
                        params.set(digits(i as u64), v);
                    }
                    None => wrong = true,
                }
            }
            let (kind, name) = (out.text(found[0]), out.text(found[1]));
            let mut texts = |words: &[&[u8]]| PV::List(words.iter().map(|w| out.text(w)).collect());
            let (inputs, outputs) = (texts(&rest[..inputs]), texts(&rest[inputs..all]));
            let params = params.value(out);
            let value = PV::map(vec![("type", kind), ("name", name), ("inputs", inputs), ("outputs", outputs), ("params", params)]);
            let node = out.add(NodeTarget::SelfNode, "layer", Some((self.at, size)), value);
            if wrong {
                out.error(node, ErrorCode::Malformed, "a parameter is not key=value, or an array has another length than it says");
            }
            self.done += 1;
        }
        self.at += size + 1;
        Ok(())
    }

    fn binary(&mut self, f: &File, out: &mut Out) -> Result<(), Stop> {
        let mut at = self.at;
        f.near(at, 12, 4096)?;
        let (kind, inputs, outputs) = (f.i32(at)?, f.u32(at + 4)?, f.u32(at + 8)?);
        if kind < 0 || inputs > MAX_LAYER / 4 || outputs > MAX_LAYER / 4 {
            return bad("the type of a layer or its numbers of blobs cannot be right");
        }
        at += 12;
        let blobs: Vec<u64> = words32(f.get(at, 4 * (inputs + outputs))?).map(|n| n as u32 as u64).collect();
        if blobs.iter().any(|n| *n >= self.blobs) {
            return bad("a layer has a blob that is not there");
        }
        at += 4 * (inputs + outputs);
        let mut params = Params::default();
        loop {
            let key = i64::from(f.i32(at)?);
            at += 4;
            if key == -233 {
                break;
            }
            let (base, text) = if key <= -23400 { (-23400, true) } else if key <= -23300 { (-23300, false) } else { (0, false) };
            let id = if base < 0 { base - key } else { key };
            if !(0..MAX_PARAMS).contains(&id) {
                return bad("the number of a parameter cannot be right");
            }
            let value = if base == 0 {
                at += 4;
                PV::Int(f.i32(at - 4)?.into())
            } else {
                let n = f.u32(at)?;
                if n > if text { 255 } else { MAX_LAYER / 4 } || at - self.at > MAX_LAYER {
                    return bad("the length of a parameter cannot be right");
                }
                let size = if text { n.next_multiple_of(4) } else { 4 * n };
                let b = f.get(at + 4, size)?;
                at += 4 + size;
                if text { out.text(&b[..n as usize]) } else { PV::List(words32(b).map(|n| PV::Int(n.into())).collect()) }
            };
            params.set(digits(id as u64), value);
        }
        let kind = kind as usize;
        let name = match TYPES.get(kind) {
            Some(name) => PV::Str(name),
            None => {
                let (word, n) = if kind & CUSTOM != 0 { (&b"custom"[..], kind & !CUSTOM) } else { (&b"type"[..], kind) };
                out.text(&[word, &digits(n as u64)].concat())
            }
        };
        let list = |b: &[u64]| PV::List(b.iter().map(|n| PV::int(*n)).collect());
        let (inputs, outputs) = blobs.split_at(inputs as usize);
        let (inputs, outputs, params) = (list(inputs), list(outputs), params.value(out));
        let value = PV::map(vec![("type", name), ("type_index", PV::int(kind as u64)), ("inputs", inputs), ("outputs", outputs), ("params", params)]);
        out.add(NodeTarget::SelfNode, "layer", Some((self.at, at - self.at)), value);
        (self.at, self.done) = (at, self.done + 1);
        Ok(())
    }
}

fn words32(b: &[u8]) -> impl Iterator<Item = i32> {
    b.as_chunks::<4>().0.iter().map(|c| i32::from_le_bytes(*c))
}

impl Walk for St {
    const CUT: &'static str = "the file ends inside a layer";

    fn next(&mut self, f: &File, out: &mut Out) -> Result<bool, Stop> {
        if self.layers == 0 {
            return self.header(f, out).map(|()| false);
        }
        if self.done < self.layers {
            return if self.form == 2 { self.binary(f, out) } else { self.text(f, out) }.map(|()| false);
        }
        let left = f.end().saturating_sub(self.at);
        if left > 0 && !(left <= 4096 && f.get(self.at, left)?.iter().all(u8::is_ascii_whitespace)) {
            out.add(NodeTarget::SelfNode, "rest", Some((self.at, left)), PV::Null);
        }
        Ok(true)
    }
}

/// `7767517` alone on the first line; or two numbers there, and a layer on the second line.
fn text(b: &[u8]) -> bool {
    let mut lines = b.split(|c| *c == b'\n');
    let (Some(first), Some(second)) = (lines.next().map(words), lines.next().map(words)) else {
        return false;
    };
    match first[..] {
        [magic] => count(magic) == Some(MAGIC) && (second.is_empty() || count(second[0]).is_some()),
        [layers, blobs] => count(layers).is_some() && count(blobs).is_some() && second.len() > 4 && count(second[0]).is_none() && count(second[2]).is_some() && count(second[3]).is_some(),
        _ => false,
    }
}

#[derive(Default)]
pub struct Ncnn(Walker<St>);

impl Plugin for Ncnn {
    fn manifest() -> Manifest<'static> {
        Manifest {
            id: "ncnn",
            version: "0.1.0",
            kind: Kind::Native,
            abi_version: 1,
            architecture: None,
            roles: vec![Role::Parser],
            identification: Identification {
                extensions: vec![".param", ".param.bin", ".cfg.ncnn", ".ncnnmodel"],
                magic: vec![],
                rank: Rank::Structure,
                supersedes: vec![],
                load_policy: LoadPolicy::Full,
                claims: vec![],
                container: None,
            },
            profiles: vec![],
            unipath_drivers: vec!["ns+ncnn"],
            value_layout_cddl: None,
            runtime_requirements: vec![],
            inputs: 1,
            takes: vec![],
        }
    }

    fn new() -> Self {
        Ncnn::default()
    }

    fn probe(&mut self, _name: &str, input: &Input) -> Probe {
        probe_head(input, 512, |b| Probe::Is(b.get(..4) == Some(&(MAGIC as u32).to_le_bytes()) || text(b)))
    }

    fn step<'a>(&'a mut self, input: &'a Input<'a>) -> Output<'a> {
        self.0.step(input)
    }
}

export_plugin!(pparse_plugin_v1_ncnn, Ncnn);
