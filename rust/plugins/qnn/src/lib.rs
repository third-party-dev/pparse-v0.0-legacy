//! The parser for context binaries of Qualcomm's QNN, with or without the wrapper that ExecuTorch puts around them.
//! Format notes: `packages/thirdparty_pparse/docs/formats/FORMAT-qnn.md`.
//!
//! Nobody has published what is in one: the root is `{signature}`, and what is after these 16 bytes is not known, not even where it ends, so the root is only these. A wrapped one has `wrapper` `{signature, size}` too, and the child `context` for the
//! part after its signature. The graph that a converter writes
//! (`*_net.json`) is the profile `qnn-net` of `json`.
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

const WRAPPER: [u8; 4] = [0xCD, 0xAB, 0x78, 0x56];
const WRAPPED: u64 = 256;
/// The second and the last word of a signature; the first is 2 and the third 0.
const SIGNATURES: [([u8; 4], [u8; 4]); 6] =
    [([0, 0, 0, 1], [4, 0, 0, 0]), ([0, 0, 0, 2], [0; 4]), ([0, 0, 0, 2], [12, 0, 0, 0]), ([0, 0, 0, 3], [0, 0, 0, 1]), ([0, 0, 0, 3], [0; 4]), ([0, 0, 0, 1], [0; 4])];

#[derive(Default)]
struct St {
    /// How much of the file is known to be this; 0 before the start.
    end: u64,
}

impl State for St {
    fn decode(v: &Value, _: Span) -> Option<St> {
        if *v == Value::Null {
            return Some(St::default());
        }
        let mut r = StateReader::new(v, "q")?;
        Some(St { end: r.u64()? })
    }
    fn encode(&self, _: &mut Pool) -> PV {
        PV::List(vec![PV::Str("q"), PV::int(self.end)])
    }
}

fn signed(b: &[u8]) -> bool {
    b.len() >= 16 && b[..4] == [0, 0, 0, 2] && b[8..12] == [0; 4] && SIGNATURES.iter().any(|s| b[4..8] == s.0 && b[12..16] == s.1)
}

impl Walk for St {
    const CUT: &'static str = "the file ends inside the header, or before what the wrapper says";

    fn next(&mut self, f: &File, out: &mut Out) -> Result<bool, Stop> {
        let wrapped = f.get(0, 4)? == WRAPPER;
        let start = if wrapped { WRAPPED } else { 0 };
        let b = f.get(start, 16)?;
        if !signed(b) {
            return bad("it does not begin as a context of QNN");
        }
        let mut v = vec![("signature", out.cx.pool.bytes(b))];
        if wrapped {
            v.push(("wrapper", PV::map(vec![("signature", PV::int(f.u64(4)?)), ("size", PV::int(f.u64(12)?))])));
        }
        out.root(PV::map(v));
        if wrapped {
            let size = f.u64(12)?;
            if size < 16 {
                return bad("the size that the wrapper has is too small");
            }
            f.has(start, size)?;
            out.add(NodeTarget::SelfNode, "context", Some((start + 16, size - 16)), PV::map(vec![("name", PV::Str("context"))]));
        }
        self.end = if wrapped { start + f.u64(12)? } else { 16 };
        Ok(true)
    }

    fn length(&self, _: u64) -> u64 {
        self.end
    }
}

fn look(b: &[u8], _: u64) -> bool {
    signed(b) || b.starts_with(&WRAPPER) && b.get(WRAPPED as usize..).is_some_and(signed)
}

#[derive(Default)]
pub struct Qnn(Walker<St>);

impl Plugin for Qnn {
    fn manifest() -> Manifest<'static> {
        Manifest {
            id: "qnn",
            version: "0.1.0",
            kind: Kind::Native,
            abi_version: 1,
            architecture: None,
            roles: vec![Role::Parser],
            identification: Identification {
                extensions: vec![".bin", ".serialized"],
                magic: vec![(0, &[0, 0, 0, 2]), (0, &WRAPPER)],
                rank: Rank::Structure,
                supersedes: vec![],
                load_policy: LoadPolicy::Full,
                claims: vec![],
                container: Some(Container { enumerates: true, random_access: false }),
            },
            profiles: vec![],
            unipath_drivers: vec!["ns+qnn"],
            value_layout_cddl: None,
            runtime_requirements: vec![],
            inputs: 1,
            takes: vec![],
        }
    }

    fn new() -> Self {
        Qnn::default()
    }

    fn probe(&mut self, _name: &str, input: &Input) -> Probe {
        probe_head(input, 272, |b| Probe::Is(look(b, input.span.length)))
    }

    fn step<'a>(&'a mut self, input: &'a Input<'a>) -> Output<'a> {
        self.0.step(input)
    }
}

export_plugin!(pparse_plugin_v1_qnn, Qnn);
