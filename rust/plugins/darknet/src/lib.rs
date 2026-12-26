//! The parser for the two files of a Darknet model: the network, `.cfg`, which is text, and the numbers, `.weights`.
//! Format notes: `packages/thirdparty_pparse/docs/formats/FORMAT-darknet.md`.
//!
//! The root of a network is `{form: "network"}` with a `section` child for each part of it, `{name, type, index, line, options}`; the first is `net` and has no index, and the name of the others is their index. Options are texts, and null if there is no `=`.
//! Of an option that is there twice the first counts, as in Darknet, and the others are in `again`; `dropped` are the options without a value.
//! The root of the numbers is `{form: "weights", version, seen, transpose}` with one `data` child: only the network says which tensors are in it.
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

const MAX_LINE: u64 = 1 << 16;
/// Of a section.
const MAX_SECTION: u64 = 1 << 20;
const MAX_VERSION: i32 = 1 << 20;
const ALIASES: [(&[u8], &str); 8] = [
    (b"conv", "convolutional"),
    (b"deconv", "deconvolutional"),
    (b"conn", "connected"),
    (b"max", "maxpool"),
    (b"avg", "avgpool"),
    (b"soft", "softmax"),
    (b"network", "net"),
    (b"lrn", "normalization"),
];
const LAYERS: [&[u8]; 26] = [
    b"convolutional", b"connected", b"maxpool", b"avgpool", b"route", b"shortcut", b"upsample", b"yolo", b"region", b"detection", b"reorg", b"softmax", b"dropout", b"cost",
    b"batchnorm", b"local", b"rnn", b"gru", b"lstm", b"crnn", b"conv_lstm", b"deconvolutional", b"normalization", b"crop", b"activation", b"implicit",
];

/// `sections` and `line` are how many there were.
struct St {
    at: u64,
    network: bool,
    sections: u64,
    line: u64,
}

impl State for St {
    fn decode(v: &Value, _: Span) -> Option<St> {
        if *v == Value::Null {
            return Some(St { at: 0, network: false, sections: 0, line: 0 });
        }
        let mut r = StateReader::new(v, "d")?;
        Some(St { at: r.u64()?, network: r.u64()? != 0, sections: r.u64()?, line: r.u64()? })
    }
    fn encode(&self, _: &mut Pool) -> PV {
        PV::List(vec![PV::Str("d"), PV::int(self.at), PV::int(self.network.into()), PV::int(self.sections), PV::int(self.line)])
    }
}

/// Without any space, as Darknet reads it.
fn strip(line: &[u8]) -> Vec<u8> {
    line.iter().copied().filter(|c| !matches!(c, b' ' | b'\t' | b'\r' | b'\n')).collect()
}

fn ignored(line: &[u8]) -> bool {
    matches!(line.first(), None | Some(b'#' | b';'))
}

/// The next line and where the one after it is; none at the end.
fn line(f: &File, at: u64) -> Result<Option<(Vec<u8>, u64)>, Stop> {
    let mut n = 256;
    loop {
        let b = f.up_to(at, n)?;
        if b.is_empty() {
            return Ok(None);
        }
        if let Some(i) = b.iter().position(|c| *c == b'\n') {
            return Ok(Some((strip(&b[..i]), at + i as u64 + 1)));
        }
        if (b.len() as u64) < n {
            return Ok(Some((strip(b), at + b.len() as u64)));
        }
        if n >= MAX_LINE {
            return bad("a line is too long");
        }
        n *= 4;
    }
}

/// `[conv]` is `convolutional`.
fn kind(header: &[u8]) -> Vec<u8> {
    let inner = header.iter().position(|c| !matches!(c, b'[' | b']')).unwrap_or(header.len());
    let end = header.iter().rposition(|c| !matches!(c, b'[' | b']')).map_or(inner, |n| n + 1);
    let name = header[inner..end].to_ascii_lowercase();
    ALIASES.iter().find(|a| a.0 == name).map_or(name, |a| a.1.as_bytes().to_vec())
}

/// `[net]` first, and a layer after it.
fn network(b: &[u8]) -> bool {
    let mut lines = b.split(|c| *c == b'\n').map(strip).filter(|l| !ignored(l));
    lines.next().is_some_and(|l| l.starts_with(b"[") && kind(&l) == b"net") && lines.any(|l| l.starts_with(b"[") && l.ends_with(b"]") && LAYERS.contains(&&kind(&l)[..]))
}

/// The bytes of `seen`, and whether the weights of `connected` layers are turned.
fn layout(major: i32, minor: i32) -> (u64, bool) {
    (if major * 10 + minor >= 2 && major < 1000 && minor < 1000 { 8 } else { 4 }, major > 1000 || minor > 1000)
}

impl St {
    fn weights(&mut self, f: &File, out: &mut Out) -> Result<(), Stop> {
        let v = [f.i32(0)?, f.i32(4)?, f.i32(8)?];
        if v.iter().any(|n| !(0..=MAX_VERSION).contains(n)) {
            return bad("it is neither a network nor the weights of Darknet");
        }
        let (width, transpose) = layout(v[0], v[1]);
        let seen = f.uint(12, width)?;
        let version = v.map(|n| digits(n as u64)).join(&b'.');
        let version = out.text(&version);
        out.root(PV::map(vec![("form", PV::Str("weights")), ("version", version), ("seen", PV::int(seen)), ("transpose", PV::Bool(transpose))]));
        let left = f.end() - 12 - width;
        out.add(NodeTarget::SelfNode, "data", Some((12 + width, left)), PV::map(vec![("name", PV::Str("data")), ("count", PV::int(left / 4))]));
        Ok(())
    }

    /// Up to the next `[`.
    fn section(&mut self, f: &File, out: &mut Out) -> Result<bool, Stop> {
        let (start, mut at, mut lines) = (self.at, self.at, self.line);
        let Some((header, next)) = line(f, at)? else {
            return if self.sections > 0 { Ok(true) } else { bad("a network has no section [net]") };
        };
        (at, lines) = (next, lines + 1);
        if self.sections == 0 {
            if ignored(&header) {
                (self.at, self.line) = (at, lines);
                return Ok(false);
            }
            if !header.starts_with(b"[") || kind(&header) != b"net" {
                return bad("a network does not begin with the section [net]");
            }
            out.root(PV::map(vec![("form", PV::Str("network"))]));
        }
        let (mut options, mut again, mut dropped): (Vec<(Vec<u8>, PV)>, _, _) = (Vec::new(), Vec::new(), Vec::new());
        while let Some((text, next)) = line(f, at)? {
            if text.starts_with(b"[") {
                break;
            }
            if next - start > MAX_SECTION {
                return bad("a section is too long");
            }
            (at, lines) = (next, lines + 1);
            if ignored(&text) {
                continue;
            }
            let (key, value) = match text.iter().position(|c| *c == b'=') {
                Some(i) if i + 1 == text.len() => {
                    dropped.push(out.text(&text[..i]));
                    continue;
                }
                Some(i) => (&text[..i], out.text(&text[i + 1..])),
                None => (&text[..], PV::Null),
            };
            if options.iter().any(|(k, _)| k == key) {
                again.push(PV::List(vec![out.text(key), value]));
            } else {
                options.push((key.to_vec(), value));
            }
        }
        let name = if self.sections > 0 { out.text(&digits(self.sections - 1)) } else { PV::Str("net") };
        let mut value = vec![("name", name), ("type", out.text(&kind(&header)))];
        if self.sections > 0 {
            value.push(("index", PV::int(self.sections - 1)));
        }
        value.extend([("line", PV::int(self.line + 1)), ("options", PV::Map(options.into_iter().map(|(k, v)| (out.text(&k), v)).collect()))]);
        for (name, list) in [("again", again), ("dropped", dropped)] {
            if !list.is_empty() {
                value.push((name, PV::List(list)));
            }
        }
        out.add(NodeTarget::SelfNode, "section", Some((start, at - start)), PV::map(value));
        *self = St { at, network: true, sections: self.sections + 1, line: lines };
        Ok(false)
    }
}

impl Walk for St {
    const CUT: &'static str = "the file ends inside the header";

    fn next(&mut self, f: &File, out: &mut Out) -> Result<bool, Stop> {
        // The number of the version begins with a byte that no text has, but for versions that there are not.
        if !self.network && self.at == 0 {
            if f.get(0, 4)?.contains(&0) {
                return self.weights(f, out).map(|()| true);
            }
            self.network = true;
        }
        self.section(f, out)
    }
}

/// The header of the weights says little: a small version, and the name has to agree.
fn weights(b: &[u8]) -> bool {
    let Some(b) = b.first_chunk::<16>() else { return false };
    let v = |i: usize| i32::from_le_bytes([b[i], b[i + 1], b[i + 2], b[i + 3]]);
    (0..=1).contains(&v(0)) && (0..1000).contains(&v(4)) && (0..1000).contains(&v(8))
}

#[derive(Default)]
pub struct Darknet(Walker<St>);

impl Plugin for Darknet {
    fn manifest() -> Manifest<'static> {
        Manifest {
            id: "darknet",
            version: "0.1.0",
            kind: Kind::Native,
            abi_version: 1,
            architecture: None,
            roles: vec![Role::Parser],
            identification: Identification {
                extensions: vec![".cfg", ".weights"],
                magic: vec![],
                rank: Rank::Structure,
                supersedes: vec![],
                load_policy: LoadPolicy::Full,
                claims: vec![],
                container: Some(Container { enumerates: true, random_access: false }),
            },
            profiles: vec![],
            unipath_drivers: vec!["ns+darknet"],
            value_layout_cddl: None,
            runtime_requirements: vec![],
            inputs: 1,
            takes: vec![],
        }
    }

    fn new() -> Self {
        Darknet::default()
    }

    fn probe(&mut self, name: &str, input: &Input) -> Probe {
        probe_head(input, 4096, |b| Probe::Is(network(b) || (name.ends_with(".weights") && weights(b))))
    }

    fn step<'a>(&'a mut self, input: &'a Input<'a>) -> Output<'a> {
        self.0.step(input)
    }
}

export_plugin!(pparse_plugin_v1_darknet, Darknet);
