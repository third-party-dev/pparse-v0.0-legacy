//! The parser for what is around the flatbuffers of ESP-DL (`.espdl`): one model, or a package of them.
//! Format notes: `packages/thirdparty_pparse/docs/formats/FORMAT-espdl.md`.
//!
//! The root is `{format}`, for the newest packages with `{package_version, package_size, sha256}` too. Each `model` is `{name, format, encrypted}`, with the name `model` if it is alone; its span is the flatbuffer, which is opened with the
//! profile `espdl-model`. An encrypted model is only a place in the file.
#![cfg_attr(target_arch = "wasm32", no_std)]
#![deny(unsafe_code)]

extern crate alloc;

use alloc::vec;
use pparse_sdk::cbor::Value;
use pparse_sdk::live::State;
use pparse_sdk::msg::*;
use pparse_sdk::pool::*;
use pparse_sdk::walk::*;
use pparse_sdk::{Plugin, Probe, export_plugin};

#[derive(Default)]
struct St {
    /// Where the table of a package is; 0 before the start.
    at: u64,
    count: u64,
    index: u64,
    end: u64,
}

impl State for St {
    fn decode(v: &Value, _: Span) -> Option<St> {
        if *v == Value::Null {
            return Some(St::default());
        }
        let mut r = StateReader::new(v, "e")?;
        Some(St { at: r.u64()?, count: r.u64()?, index: r.u64()?, end: r.u64()? })
    }
    fn encode(&self, _: &mut Pool) -> PV {
        PV::List(vec![PV::Str("e"), PV::int(self.at), PV::int(self.count), PV::int(self.index), PV::int(self.end)])
    }
}

const MOST: u64 = 4096;
const LONGEST: u64 = 1024;

fn header(magic: &[u8]) -> Option<u64> {
    match magic {
        b"EDL1" => Some(12),
        b"EDL2" => Some(16),
        _ => None,
    }
}

fn format(magic: &[u8]) -> Option<&'static str> {
    ["EDL1", "EDL2", "PDL1", "PDL2", "PDL3"].into_iter().find(|f| f.as_bytes() == magic)
}

/// The model at `at`; its end.
fn model(f: &File, out: &mut Out, at: u64, name: &[u8]) -> Result<u64, Stop> {
    let magic = f.around(at, 4)?;
    let (Some(size), Some(format)) = (header(magic), format(magic)) else { return bad("there is no model where one should be") };
    let (mode, length) = (f.number(at + 4, 4, false)?, f.number(at + 8, 4, false)?);
    if mode > 1 {
        return bad("the kind of encryption is not one that a model can have");
    }
    let place = (at + size, length);
    f.has(place.0, length)?;
    let v = vec![("name", out.text(name)), ("format", PV::Str(format)), ("encrypted", PV::Bool(mode == 1))];
    let node = out.add(NodeTarget::SelfNode, "model", Some(place), PV::map(v));
    if mode == 1 {
        out.error(node, ErrorCode::Unsupported, "the model is encrypted");
    } else {
        out.open(node, "flatbuffers", "espdl-model", place);
    }
    Ok(at + size + length)
}

impl Walk for St {
    const CUT: &'static str = "the file ends before what its header says";

    fn next(&mut self, f: &File, out: &mut Out) -> Result<bool, Stop> {
        if self.at == 0 {
            let magic = f.around(0, 4)?;
            let Some(format) = format(magic) else { return bad("it does not begin as a model of ESP-DL") };
            let mut v = vec![("format", PV::Str(format))];
            if header(magic).is_some() {
                f.has(0, 12)?;
                out.root(PV::map(v));
                let end = model(f, out, 0, b"model")?;
                (self.at, self.end) = (end, end);
                return Ok(false);
            }
            let mut table = 8;
            if format == "PDL3" {
                let b = f.around(4, 16)?;
                let text = &b[..b.iter().position(|c| *c == 0).unwrap_or(16)];
                v.push(("package_version", out.text(text)));
                v.push(("package_size", PV::int(f.number(20, 4, false)?)));
                v.push(("sha256", out.cx.pool.bytes(f.around(24, 32)?)));
                table = 60;
            }
            let count = f.number(table - 4, 4, false)?;
            if count == 0 || count > MOST {
                return bad("a package has between 1 and 4096 models");
            }
            f.has(table, 12 * count)?;
            out.root(PV::map(v));
            (self.at, self.count) = (table, count);
            return Ok(false);
        }
        if self.index == self.count {
            return Ok(true);
        }
        let row = self.at + 12 * self.index;
        let (at, name, length) = (f.number(row, 4, false)?, f.number(row + 4, 4, false)?, f.number(row + 8, 4, false)?);
        if length > LONGEST || at < self.at + 12 * self.count {
            return bad("an entry of the package is damaged");
        }
        let end = model(f, out, at, f.around(name, length)?)?;
        self.end = self.end.max(end);
        self.index += 1;
        Ok(false)
    }

    fn length(&self, _: u64) -> u64 {
        self.end
    }
}

fn look(b: &[u8], size: u64) -> bool {
    let word = |at: usize| b.get(at..at + 4).map(|b| u64::from(u32::from_le_bytes([b[0], b[1], b[2], b[3]])));
    match b.get(..4).and_then(format) {
        Some(f) if f.starts_with('E') => word(4).is_some_and(|m| m <= 1) && word(8).is_some_and(|n| n <= size),
        Some(f) => word(if f == "PDL3" { 56 } else { 4 }).is_some_and(|n| (1..=MOST).contains(&n) && n * 12 < size),
        None => false,
    }
}

#[derive(Default)]
pub struct Espdl(Walker<St>);

impl Plugin for Espdl {
    fn manifest() -> Manifest<'static> {
        Manifest {
            id: "espdl",
            version: "0.1.0",
            kind: Kind::Native,
            abi_version: 1,
            architecture: None,
            roles: vec![Role::Parser],
            identification: Identification {
                extensions: vec![".espdl"],
                magic: vec![(0, b"EDL1"), (0, b"EDL2"), (0, b"PDL1"), (0, b"PDL2"), (0, b"PDL3")],
                rank: Rank::Structure,
                supersedes: vec![],
                load_policy: LoadPolicy::Full,
                claims: vec![],
                container: Some(Container { enumerates: true, random_access: false }),
            },
            profiles: vec![],
            unipath_drivers: vec!["ns+espdl"],
            value_layout_cddl: None,
            runtime_requirements: vec![],
            inputs: 1,
            takes: vec![],
        }
    }

    fn new() -> Self {
        Espdl::default()
    }

    fn probe(&mut self, _name: &str, input: &Input) -> Probe {
        probe_head(input, 64, |b| Probe::Is(look(b, input.span.length)))
    }

    fn step<'a>(&'a mut self, input: &'a Input<'a>) -> Output<'a> {
        self.0.step(input)
    }
}

export_plugin!(pparse_plugin_v1_espdl, Espdl);
