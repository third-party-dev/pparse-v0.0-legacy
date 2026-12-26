//! The parser for the weights of a model of BigDL that are in a file of their own.
//! Format notes: `packages/thirdparty_pparse/docs/formats/FORMAT-bigdl.md`.
//!
//! The root is `{count}`, with a `storage` `{name, dtype, count}` for each record, whose span is the data, big endian. Its name is its number, which the tensors of the model (the `bigdl` profile of `protobuf`) have too. Texts and
//! bytes have their lengths before each. The last child is `checksum`, whose span is the MD5 of all that is before it; it is not compared.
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
const FIRST: [u8; 4] = [0, 0, 0x0e, 0x89];
const TYPES: [(&str, u64); 10] = [("F32", 4), ("F64", 8), ("U16", 2), ("BOOL", 1), ("STRING", 0), ("I32", 4), ("I16", 2), ("I64", 8), ("BYTES", 0), ("I8", 1)];

#[derive(Default)]
struct St {
    at: u64,
    /// Records, and elements of one with lengths, that are left.
    left: u64,
    items: u64,
    /// Where that one begins.
    from: u64,
    end: bool,
}

impl State for St {
    fn decode(v: &Value, _: Span) -> Option<St> {
        if *v == Value::Null {
            return Some(St::default());
        }
        let mut r = StateReader::new(v, "b")?;
        Some(St { at: r.u64()?, left: r.u64()?, items: r.u64()?, from: r.u64()?, end: r.u64()? == 1 })
    }
    fn encode(&self, _: &mut Pool) -> PV {
        PV::List(vec![PV::Str("b"), PV::int(self.at), PV::int(self.left), PV::int(self.items), PV::int(self.from), PV::int(self.end.into())])
    }
}

/// A number that is not negative.
fn size(f: &File, at: u64) -> Result<u64, Stop> {
    let n = f.number(at, 4, true)?;
    if n >> 31 == 1 { bad("a length or a number of records is negative") } else { Ok(n) }
}

impl St {
    fn record(&mut self, f: &File, out: &mut Out, from: u64, end: u64) -> Result<(), Stop> {
        let (id, kind, count) = (f.number(from, 4, true)? as u32 as i32, f.number(from + 4, 4, true)?, size(f, from + 8)?);
        let mut name = digits(id.unsigned_abs().into());
        if id < 0 {
            name.insert(0, b'-');
        }
        let v = vec![("name", out.text(&name)), ("dtype", PV::Str(TYPES[kind as usize].0)), ("count", PV::int(count))];
        out.add(NodeTarget::SelfNode, "storage", Some((from + 12, end - from - 12)), PV::map(v));
        self.left -= 1;
        self.at = end;
        Ok(())
    }
}

impl Walk for St {
    const CUT: &'static str = "the file ends before its records and the checksum";

    fn next(&mut self, f: &File, out: &mut Out) -> Result<bool, Stop> {
        if self.at == 0 {
            if f.around(0, 4)? != FIRST {
                return bad("the file does not begin as weights of BigDL");
            }
            let count = size(f, 4)?;
            out.root(PV::map(vec![("count", PV::int(count))]));
            (self.at, self.left) = (8, count);
        } else if self.items > 0 {
            let end = self.at + 4 + size(f, self.at)?;
            f.has(self.at, end - self.at)?;
            if self.items == 1 {
                let from = self.from;
                self.record(f, out, from, end)?;
            }
            self.items -= 1;
            self.at = end;
        } else if self.left > 0 {
            let (kind, count) = (f.number(self.at + 4, 4, true)?, size(f, self.at + 8)?);
            let Some((_, width)) = TYPES.get(kind as usize) else { return bad("a record has no type that it can have") };
            if *width == 0 && count > 0 {
                (self.from, self.items, self.at) = (self.at, count, self.at + 12);
                return Ok(false);
            }
            f.has(self.at + 12, width * count)?;
            self.record(f, out, self.at, self.at + 12 + width * count)?;
        } else if !self.end {
            if size(f, self.at)? != 16 {
                return bad("the checksum is not one of 16 bytes");
            }
            f.has(self.at + 4, 16)?;
            out.add(NodeTarget::SelfNode, "checksum", Some((self.at + 4, 16)), PV::Null);
            (self.at, self.end) = (self.at + 20, true);
        } else {
            return Ok(true);
        }
        Ok(false)
    }

    fn length(&self, _: u64) -> u64 {
        self.at
    }
}

#[derive(Default)]
pub struct BigdlWeights(Walker<St>);

impl Plugin for BigdlWeights {
    fn manifest() -> Manifest<'static> {
        Manifest {
            id: "bigdl_weights",
            version: "0.1.0",
            kind: Kind::Native,
            abi_version: 1,
            architecture: None,
            roles: vec![Role::Parser],
            identification: Identification {
                extensions: vec![],
                magic: vec![(0, &FIRST)],
                rank: Rank::Structure,
                supersedes: vec![],
                load_policy: LoadPolicy::Full,
                claims: vec![],
                container: Some(Container { enumerates: true, random_access: false }),
            },
            profiles: vec![],
            unipath_drivers: vec!["ns+bigdl_weights"],
            value_layout_cddl: None,
            runtime_requirements: vec![],
            inputs: 1,
            takes: vec![],
        }
    }

    fn new() -> Self {
        BigdlWeights::default()
    }

    fn probe(&mut self, _name: &str, input: &Input) -> Probe {
        probe_head(input, 8, |b| Probe::Is(b.len() == 8 && b.starts_with(&FIRST) && b[4] < 128 && input.span.length >= 28))
    }

    fn step<'a>(&'a mut self, input: &'a Input<'a>) -> Output<'a> {
        self.0.step(input)
    }
}

export_plugin!(pparse_plugin_v1_bigdl_weights, BigdlWeights);
