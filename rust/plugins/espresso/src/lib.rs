//! The parser for the weights of networks that Core ML has compiled for Espresso (`model.espresso.weights`).
//! Format notes: `packages/thirdparty_pparse/docs/formats/FORMAT-espresso.md`.
//!
//! The root is `{count}`, with a `blob` `{name}` for each entry of the table, whose span is its data. Its name is its number, which the network beside it (`model.espresso.net`, the `espresso-net` profile of `json`) uses. The
//! types are only there.
//!
//! A network that is compressed (`pbze`) is known, but not read: it needs LZFSE.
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
const PACKED: [u8; 4] = *b"pbze";
const MOST: u64 = 1 << 20;

#[derive(Default)]
struct St {
    count: u64,
    index: u64,
    at: u64,
}

impl State for St {
    fn decode(v: &Value, _: Span) -> Option<St> {
        if *v == Value::Null {
            return Some(St::default());
        }
        let mut r = StateReader::new(v, "e")?;
        Some(St { count: r.u64()?, index: r.u64()?, at: r.u64()? })
    }
    fn encode(&self, _: &mut Pool) -> PV {
        PV::List(vec![PV::Str("e"), PV::int(self.count), PV::int(self.index), PV::int(self.at)])
    }
}

impl Walk for St {
    const CUT: &'static str = "the file ends before the blobs of its table";

    fn next(&mut self, f: &File, out: &mut Out) -> Result<bool, Stop> {
        if self.at == 0 {
            if f.around(0, 4)? == PACKED {
                return unsupported("the network is compressed with LZFSE, which is not read");
            }
            let count = f.u64(0)?;
            if count > MOST || count == 0 {
                return bad("the table of the weights is damaged");
            }
            f.has(8, 16 * count)?;
            out.root(PV::map(vec![("count", PV::int(count))]));
            (self.count, self.at) = (count, 8 + 16 * count);
            return Ok(false);
        }
        if self.index == self.count {
            return Ok(true);
        }
        let row = 8 + 16 * self.index;
        let (key, size) = (f.number(row, 8, false)?, f.number(row + 8, 8, false)?);
        f.has(self.at, size)?;
        let v = PV::map(vec![("name", out.text(&digits(key)))]);
        out.add(NodeTarget::SelfNode, "blob", Some((self.at, size)), v);
        self.at += size;
        self.index += 1;
        Ok(false)
    }

    fn length(&self, _: u64) -> u64 {
        self.at
    }
}

/// The blobs of the table are the rest of the file. Of a long table only the beginning is seen.
fn look(b: &[u8], size: u64, named: bool) -> bool {
    let word = |b: &[u8]| b.iter().rev().fold(0u64, |n, x| n << 8 | u64::from(*x));
    let Some(count) = b.get(..8).map(word) else { return false };
    if count == 0 || count > MOST || 8 + 16 * count > size {
        return false;
    }
    let rows = b[8..].chunks_exact(16).take(count as usize);
    let whole = rows.len() as u64 == count;
    let end = rows.fold(8 + 16 * count, |n, r| n.saturating_add(word(&r[8..])));
    if whole { end == size } else { named && end <= size }
}

const FIRST: [(u64, &[u8]); 1] = [(0, &PACKED)];

#[derive(Default)]
pub struct Espresso(Walker<St>);

impl Plugin for Espresso {
    fn manifest() -> Manifest<'static> {
        Manifest {
            id: "espresso",
            version: "0.1.0",
            kind: Kind::Native,
            abi_version: 1,
            architecture: None,
            roles: vec![Role::Parser],
            identification: Identification {
                extensions: vec![".weights", ".net"],
                magic: FIRST.to_vec(),
                rank: Rank::Structure,
                supersedes: vec![],
                load_policy: LoadPolicy::Full,
                claims: vec![],
                container: Some(Container { enumerates: true, random_access: false }),
            },
            profiles: vec![],
            unipath_drivers: vec!["ns+espresso"],
            value_layout_cddl: None,
            runtime_requirements: vec![],
            inputs: 1,
            takes: vec![],
        }
    }

    fn new() -> Self {
        Espresso::default()
    }

    fn probe(&mut self, name: &str, input: &Input) -> Probe {
        probe_head(input, 4096, |b| Probe::Is(b.starts_with(&PACKED) || name.to_ascii_lowercase().ends_with(".espresso.weights") && look(b, input.span.length, true) || look(b, input.span.length, false)))
    }

    fn step<'a>(&'a mut self, input: &'a Input<'a>) -> Output<'a> {
        self.0.step(input)
    }
}

export_plugin!(pparse_plugin_v1_espresso, Espresso);
