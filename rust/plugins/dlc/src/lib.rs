//! The parser for `model` and `model.params`, the members of a Qualcomm DLC (SNPE, QAIRT): a header of 8 bytes and a flatbuffer.
//! Format notes: `packages/thirdparty_pparse/docs/formats/FORMAT-dlc.md`.
//!
//! The root is `{version, identifier}` with one `data` child `{name: "data"}`, the flatbuffer, opened with the profile for this version. The first files have no header: the
//! profiles `dlc-v3-model` and `dlc-v3-params` find them.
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

const HEADER: u64 = 8;
const PROFILES: [(&str, u8, &str); 5] = [
    ("NETD", 3, "dlc-v3-model"),
    ("NETP", 3, "dlc-v3-params"),
    ("NETD", 4, "dlc-v4-model"),
    ("NETP", 4, "dlc-v4-params"),
    ("NR64", 4, "dlc-v4-params64"),
];

struct St;

impl State for St {
    fn decode(_: &Value, _: Span) -> Option<St> {
        Some(St)
    }
    fn encode(&self, _: &mut Pool) -> PV {
        PV::Null
    }
}

/// The version and the identifier.
fn header(b: &[u8]) -> Option<([u8; 2], [u8; 4])> {
    let b = b.first_chunk::<16>()?;
    let known = PROFILES.iter().any(|p| p.0.as_bytes() == &b[12..16]) || b[2] == 2;
    (b[..2] == [0xD5, 0x0A] && b[3] == 0 && b[5] == 0 && b[6] == 0 && known).then_some(([b[2], b[4]], [b[12], b[13], b[14], b[15]]))
}

impl Walk for St {
    const CUT: &'static str = "the file ends inside the header";

    fn next(&mut self, f: &File, out: &mut Out) -> Result<bool, Stop> {
        let Some((version, ident)) = header(f.get(0, HEADER + 8)?) else {
            return bad("it does not begin as a member of a DLC");
        };
        let number = out.text(&[&digits(version[0].into())[..], b".", &digits(version[1].into())].concat());
        let text = out.text(&ident);
        out.root(PV::map(vec![("version", number), ("identifier", text)]));
        let Some(p) = PROFILES.iter().find(|p| p.0.as_bytes() == ident && p.1 == version[0]) else {
            return unsupported("nobody has published what a file of this version is");
        };
        let place = (HEADER, f.end() - HEADER);
        let node = out.add(NodeTarget::SelfNode, "data", Some(place), PV::map(vec![("name", PV::Str("data"))]));
        out.open(node, "flatbuffers", p.2, place);
        Ok(true)
    }
}

#[derive(Default)]
pub struct Dlc(Walker<St>);

impl Plugin for Dlc {
    fn manifest() -> Manifest<'static> {
        Manifest {
            id: "dlc",
            version: "0.1.0",
            kind: Kind::Native,
            abi_version: 1,
            architecture: None,
            roles: vec![Role::Parser],
            identification: Identification {
                extensions: vec![],
                magic: vec![(0, &[0xD5, 0x0A])],
                rank: Rank::Structure,
                supersedes: vec![],
                load_policy: LoadPolicy::Full,
                claims: vec![],
                container: Some(Container { enumerates: true, random_access: false }),
            },
            profiles: vec![],
            unipath_drivers: vec!["ns+dlc"],
            value_layout_cddl: None,
            runtime_requirements: vec![],
            inputs: 1,
            takes: vec![],
        }
    }

    fn new() -> Self {
        Dlc::default()
    }

    fn probe(&mut self, _name: &str, input: &Input) -> Probe {
        probe_head(input, HEADER + 8, |b| Probe::Is(header(b).is_some()))
    }

    fn step<'a>(&'a mut self, input: &'a Input<'a>) -> Output<'a> {
        self.0.step(input)
    }
}

export_plugin!(pparse_plugin_v1_dlc, Dlc);
