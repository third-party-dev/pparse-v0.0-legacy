//! The parser for the weights of a Core ML program (`weights/weight.bin` in an `.mlpackage`): a table entry of 64 bytes before each blob.
//! Format notes: `packages/thirdparty_pparse/docs/formats/FORMAT-coreml.md`.
//!
//! The root is `{version, count}`. Each blob is a `tensor` child whose span is its data and whose value is `{name, dtype, mil_type, nbytes, padding_bits}`.
//! Blobs have no names or shapes: `name` is where its entry is in the file, which is what the program calls it by. `dtype` is missing if the type
//! has no name here.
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

const ALIGNMENT: u64 = 64;
const SENTINEL: u64 = 0xDEAD_BEEF;
const MAX_BLOBS: u64 = 1 << 20;
/// `MILBlob::BlobDataType`.
const TYPES: [&str; 18] = ["", "F16", "F32", "U8", "I8", "BF16", "I16", "U16", "I4", "U1", "U2", "U4", "U3", "U6", "I32", "U32", "F8_E4M3", "F8_E5M2"];

/// The end of the last blob; how many there are, and how many were read.
struct St {
    at: u64,
    count: u64,
    done: u64,
}

impl State for St {
    fn decode(v: &Value, _: Span) -> Option<St> {
        if *v == Value::Null {
            return Some(St { at: 0, count: 0, done: 0 });
        }
        let mut r = StateReader::new(v, "b")?;
        Some(St { at: r.u64()?, count: r.u64()?, done: r.u64()? })
    }
    fn encode(&self, _: &mut Pool) -> PV {
        PV::List(vec![PV::Str("b"), PV::int(self.at), PV::int(self.count), PV::int(self.done)])
    }
}

impl Walk for St {
    const CUT: &'static str = "the file ends inside a blob";

    fn next(&mut self, f: &File, out: &mut Out) -> Result<bool, Stop> {
        if self.at == 0 {
            let (count, version) = (f.u32(0)?, f.u32(4)?);
            f.get(0, ALIGNMENT)?;
            if version != 2 || count > MAX_BLOBS {
                return unsupported("the version of the file is not 2");
            }
            out.root(PV::map(vec![("version", PV::int(version)), ("count", PV::int(count))]));
            (self.at, self.count) = (ALIGNMENT, count);
        }
        if self.done == self.count {
            return Ok(true);
        }
        let entry = self.at.next_multiple_of(ALIGNMENT);
        f.near(entry, ALIGNMENT, 4 * ALIGNMENT)?;
        if f.u32(entry)? != SENTINEL {
            return bad("the entry of a blob does not begin as one");
        }
        let (kind, size, data, padding) = (f.u32(entry + 4)?, f.u64(entry + 8)?, f.u64(entry + 16)?, f.u64(entry + 24)?);
        if data < entry + ALIGNMENT || size >= 1 << 48 || data >= 1 << 48 {
            return bad("a blob is not after its entry");
        }
        f.has(data, size)?;
        let mut value = vec![("name", out.text(&digits(entry)))];
        if let Some(name) = TYPES.get(kind as usize).filter(|n| !n.is_empty()) {
            value.push(("dtype", PV::Str(name)));
        }
        value.extend([("mil_type", PV::int(kind)), ("nbytes", PV::int(size)), ("padding_bits", PV::int(padding))]);
        out.add(NodeTarget::SelfNode, "tensor", Some((data, size)), PV::map(value));
        (self.at, self.done) = (data + size, self.done + 1);
        Ok(false)
    }
}

#[derive(Default)]
pub struct MilBlob(Walker<St>);

impl Plugin for MilBlob {
    fn manifest() -> Manifest<'static> {
        Manifest {
            id: "mil_blob",
            version: "0.1.0",
            kind: Kind::Native,
            abi_version: 1,
            architecture: None,
            roles: vec![Role::Parser],
            identification: Identification {
                extensions: vec![".bin"],
                magic: vec![],
                rank: Rank::Structure,
                supersedes: vec![],
                load_policy: LoadPolicy::Full,
                claims: vec![],
                container: Some(Container { enumerates: true, random_access: false }),
            },
            profiles: vec![],
            unipath_drivers: vec!["ns+mil-blob"],
            value_layout_cddl: None,
            runtime_requirements: vec![],
            inputs: 1,
            takes: vec![],
        }
    }

    fn new() -> Self {
        MilBlob::default()
    }

    fn probe(&mut self, _name: &str, input: &Input) -> Probe {
        probe_head(input, ALIGNMENT + 4, |b| Probe::Is(b.get(4..8) == Some(&[2, 0, 0, 0]) && b.get(8..64).is_some_and(|b| b.iter().all(|c| *c == 0)) && b.get(64..68) == Some(&[0xEF, 0xBE, 0xAD, 0xDE])))
    }

    fn step<'a>(&'a mut self, input: &'a Input<'a>) -> Output<'a> {
        self.0.step(input)
    }
}

export_plugin!(pparse_plugin_v1_mil_blob, MilBlob);
