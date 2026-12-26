//! The parser for the IR files of Imagination's IMGDNN (the NNA of PowerVR): a header of 13 bytes, `IMGDNN00M00m\n`, in front of the graph as
//! NNVM's JSON or of its parameters as TVM's. Format notes: `packages/thirdparty_pparse/docs/formats/FORMAT-imgdnn.md`; the header is what
//! the SDK's own reader checks, and nothing after it has been seen in a file of Imagination's.
//!
//! The root is `{header: "valid", version: {major, minor}, data_offset, body}`, `body` being `arch` or `params`; the bytes after the header
//! are a child of that kind, opened by `json` or `tvm`. A file with the magic but another header is `{header: "invalid", data_offset: 0}`.
#![cfg_attr(target_arch = "wasm32", no_std)]
#![deny(unsafe_code)]

extern crate alloc;

use alloc::vec;

use pparse_sdk::cbor::Value;
use pparse_sdk::live::State;
use pparse_sdk::msg::*;
use pparse_sdk::pool::*;
use pparse_sdk::reads::Miss;
use pparse_sdk::walk::*;
use pparse_sdk::{Plugin, Probe, export_plugin};

const MAGIC: &[u8] = b"IMGDNN";
const HEADER: u64 = 13;
const PARAMS: [u8; 8] = [0xb7, 0x9c, 0x04, 0x05, 0x4f, 0x8d, 0xe5, 0xf7];
const LOOK: u64 = 64;

/// `(major, minor)` of a whole header; None if a byte breaks it. `Some(None)`: the bytes so far can still be one.
fn header(b: &[u8]) -> Option<Option<(u64, u64)>> {
    let pattern: &[u8; 13] = b"IMGDNN00?00?\n";
    for (byte, want) in b.iter().zip(pattern) {
        if if *want == b'?' { !byte.is_ascii_digit() } else { byte != want } {
            return None;
        }
    }
    if (b.len() as u64) < HEADER {
        return Some(None);
    }
    Some(Some((u64::from(b[8] - b'0'), u64::from(b[11] - b'0'))))
}

#[derive(Default)]
struct St;

impl State for St {
    fn decode(_: &Value, _: Span) -> Option<St> {
        Some(St)
    }
    fn encode(&self, _: &mut Pool) -> PV {
        PV::Null
    }
}

impl Walk for St {
    const CUT: &'static str = "the file ends in its header or before its body";

    fn next(&mut self, f: &File, out: &mut Out) -> Result<bool, Stop> {
        let head = f.up_to(0, HEADER)?;
        if !head.starts_with(MAGIC) && !MAGIC.starts_with(head) {
            return bad("it does not begin as an IMGDNN file");
        }
        let (major, minor) = match header(head) {
            None => {
                out.root(PV::map(vec![("header", PV::Str("invalid")), ("data_offset", PV::int(0))]));
                return unsupported("the header is not that of an IR, and what follows it is not known");
            }
            Some(None) => return Err(Stop::Miss(Miss::Cut)),
            Some(Some(v)) => v,
        };
        let body = f.up_to(HEADER, LOOK)?;
        let text = &body[body.iter().position(|c| !b" \t\r\n".contains(c)).unwrap_or(body.len())..];
        let text = text.strip_prefix(b"\xef\xbb\xbf".as_slice()).unwrap_or(text);
        let kind = if text.starts_with(b"{") {
            "arch"
        } else if body.starts_with(&PARAMS) {
            "params"
        } else if text.is_empty() || body.len() < PARAMS.len() && PARAMS.starts_with(body) {
            return Err(Stop::Miss(Miss::Cut));
        } else {
            "unknown"
        };
        let version = PV::map(vec![("major", PV::int(major)), ("minor", PV::int(minor))]);
        out.root(PV::map(vec![("header", PV::Str("valid")), ("version", version), ("data_offset", PV::int(HEADER)), ("body", PV::Str(kind))]));
        out.add(NodeTarget::SelfNode, "header", Some((0, HEADER)), PV::map(vec![]));
        // Nothing says how long the body is: it is the rest of the file, which a cut file is too. The span is only that of what is opened.
        let size = f.end() - HEADER;
        match kind {
            "arch" => {
                let node = out.add(NodeTarget::SelfNode, "arch", None, PV::map(vec![]));
                out.open(node, "json", "", (HEADER, size));
            }
            "params" => {
                let node = out.add(NodeTarget::SelfNode, "params", None, PV::map(vec![]));
                out.open(node, "tvm", "", (HEADER, size));
            }
            _ => return unsupported("what follows the header is neither the JSON of a graph nor parameters"),
        }
        Ok(true)
    }
}

#[derive(Default)]
pub struct Imgdnn(Walker<St>);

impl Plugin for Imgdnn {
    fn manifest() -> Manifest<'static> {
        Manifest {
            id: "imgdnn",
            version: "0.1.0",
            kind: Kind::Native,
            abi_version: 1,
            architecture: None,
            roles: vec![Role::Parser],
            identification: Identification {
                // .dnn, .json and params are those of other formats too.
                extensions: vec![],
                magic: vec![(0, MAGIC)],
                rank: Rank::Structure,
                supersedes: vec![],
                load_policy: LoadPolicy::Full,
                claims: vec![],
                container: Some(Container { enumerates: true, random_access: false }),
            },
            profiles: vec![],
            unipath_drivers: vec!["ns+imgdnn"],
            value_layout_cddl: None,
            runtime_requirements: vec![],
            inputs: 1,
            takes: vec![],
        }
    }

    fn new() -> Self {
        Imgdnn::default()
    }

    fn probe(&mut self, _name: &str, input: &Input) -> Probe {
        probe_head(input, 16, |b| Probe::Is(b.starts_with(MAGIC)))
    }

    fn step<'a>(&'a mut self, input: &'a Input<'a>) -> Output<'a> {
        self.0.step(input)
    }
}

export_plugin!(pparse_plugin_v1_imgdnn, Imgdnn);
