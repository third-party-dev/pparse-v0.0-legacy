//! The parser for Hailo's executables (`.hef`), versions 0 to 3. Format notes: `packages/thirdparty_pparse/docs/formats/FORMAT-hailo.md`.
//!
//! The root has the fields of the header. Its child `proto` is the message that describes the networks, opened with the profile `hef-proto`; `ccws` are the commands for the chip and `resources` what is after them. The other
//! files of Hailo are JSON (the profiles `hailo-hn` and `hailo-manifest`) and an archive of them (`.har`, which `tar` reads).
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

const MAGIC: [u8; 4] = *b"\x01HEF";
/// How long the header of a version is, and its fields after the first three: a name and a width.
const HEADERS: [(u64, &[(&str, u64)]); 4] = [
    (32, &[]),
    (28, &[("crc32", 4), ("ccws_size", 8), ("reserved", 4)]),
    (44, &[("xxh3_64", 8), ("ccws_size", 8), ("reserved1", 8), ("reserved2", 8)]),
    (56, &[("xxh3_64", 8), ("ccws_size", 8), ("padding_size", 4), ("additional_info_size", 8), ("proto_xxh3_64", 8), ("reserved", 8)]),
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

fn part(out: &mut Out, name: &'static str, at: u64, size: u64) -> NodeTarget {
    out.add(NodeTarget::SelfNode, name, Some((at, size)), PV::map(vec![("name", PV::Str(name))]))
}

impl Walk for St {
    const CUT: &'static str = "the file ends before what its header says";

    fn next(&mut self, f: &File, out: &mut Out) -> Result<bool, Stop> {
        let head = f.get(0, 12)?;
        if head[..4] != MAGIC {
            return bad("it does not begin as a HEF");
        }
        let (version, size) = (f.number(4, 4, true)?, f.number(8, 4, true)?);
        let mut v = vec![("version", PV::int(version)), ("proto_size", PV::int(size))];
        let Some((length, fields)) = HEADERS.get(version as usize) else {
            out.root(PV::map(v));
            return unsupported("the header of this version is not known");
        };
        f.has(0, *length)?;
        let (mut at, mut sizes) = (12, [0; 3]);
        if version == 0 {
            v.push(("md5", out.cx.pool.bytes(f.get(16, 16)?)));
        }
        for (name, width) in *fields {
            let n = f.number(at, *width, true)?;
            v.push((name, PV::int(n)));
            at += width;
            if let Some(i) = ["ccws_size", "padding_size", "additional_info_size"].iter().position(|x| x == name) {
                sizes[i] = n;
            }
        }
        let [stored, padding, more] = sizes;
        if size == 0 || padding > stored || padding >= 4096 {
            return bad("the sizes in the header do not fit together");
        }
        out.root(PV::map(v));
        f.has(*length, size)?;
        let node = part(out, "proto", *length, size);
        out.open(node, "protobuf", "hef-proto", (*length, size));
        let mut at = length + size + padding;
        for (name, size) in [("ccws", stored - padding), ("resources", more)] {
            if size > 0 {
                f.has(at, size)?;
                part(out, name, at, size);
                at += size;
            }
        }
        if at < f.end() {
            part(out, "rest", at, f.end() - at);
        }
        Ok(true)
    }
}

fn look(b: &[u8], size: u64) -> bool {
    b.starts_with(&MAGIC) && b.get(4..12).is_some_and(|b| b[..3] == [0; 3] && 12 < size)
}

#[derive(Default)]
pub struct Hef(Walker<St>);

impl Plugin for Hef {
    fn manifest() -> Manifest<'static> {
        Manifest {
            id: "hef",
            version: "0.1.0",
            kind: Kind::Native,
            abi_version: 1,
            architecture: None,
            roles: vec![Role::Parser],
            identification: Identification {
                extensions: vec![".hef"],
                magic: vec![(0, &MAGIC)],
                rank: Rank::Structure,
                supersedes: vec![],
                load_policy: LoadPolicy::Full,
                claims: vec![],
                container: Some(Container { enumerates: true, random_access: false }),
            },
            profiles: vec![],
            unipath_drivers: vec!["ns+hef"],
            value_layout_cddl: None,
            runtime_requirements: vec![],
            inputs: 1,
            takes: vec![],
        }
    }

    fn new() -> Self {
        Hef::default()
    }

    fn probe(&mut self, _name: &str, input: &Input) -> Probe {
        probe_head(input, 64, |b| Probe::Is(look(b, input.span.length)))
    }

    fn step<'a>(&'a mut self, input: &'a Input<'a>) -> Output<'a> {
        self.0.step(input)
    }
}

export_plugin!(pparse_plugin_v1_hef, Hef);
