//! The parser for what is around the flatbuffers of MegEngine (`.mge`): graphs, packed models, and the older files, whose graph is not read.
//! Format notes: `packages/thirdparty_pparse/docs/formats/FORMAT-megengine.md`.
//!
//! The root is `{form, test_cases}`: `graph` has a `model` child, opened with the profile `megengine-graph`, and `packed` one that is opened with `megengine-pack`. A graph with inputs for a test has them in a
//! `tests` child. `old` has the two children `tensors` and `graph`.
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

const TESTS: &[u8] = b"mgbtest0";
const PACKED: &[u8] = b"packed_model";
const GRAPH: &[u8] = b"mgv2";
/// How the older files begin, and how long their header is.
const OLD: [(&[u8], u64); 2] = [(b"MGBC", 24), (b"MGBS", 16)];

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
        let mut head = [0; 12];
        head.copy_from_slice(f.get(0, 12)?);
        if let Some((_, size)) = OLD.iter().find(|o| head.starts_with(o.0)) {
            let at = f.u64(size - 8)?;
            let graph = at.saturating_add(*size);
            f.has(graph, 4)?;
            let n = f.u32(graph)?;
            out.root(PV::map(vec![("form", PV::Str("old"))]));
            part(out, "tensors", *size, at);
            f.has(graph + 4, n)?;
            part(out, "graph", graph + 4, n);
            return Ok(true);
        }
        if head == PACKED {
            f.has(12, 8)?;
            out.root(PV::map(vec![("form", PV::Str("packed"))]));
            let place = (12, f.end() - 12);
            let node = part(out, "model", place.0, place.1);
            out.open(node, "flatbuffers", "megengine-pack", place);
            return Ok(true);
        }
        let tests = head.starts_with(TESTS).then(|| u32::from_le_bytes([head[8], head[9], head[10], head[11]]));
        let start = if tests.is_some() { 12 } else { 0 };
        let size = f.u32(start)?;
        if f.get(start + 8, 4)? != GRAPH {
            return bad("it does not begin as a file of MegEngine");
        }
        f.has(start + 4, size)?;
        let mut value = vec![("form", PV::Str("graph"))];
        value.extend(tests.map(|n| ("test_cases", PV::int(n.into()))));
        out.root(PV::map(value));
        let node = part(out, "model", start + 4, size);
        out.open(node, "flatbuffers", "megengine-graph", (start + 4, size));
        let end = start + 4 + size;
        let left = f.end() - end;
        if left > 0 {
            part(out, if tests.is_some() { "tests" } else { "rest" }, end, left);
        }
        Ok(true)
    }
}

fn is(b: &[u8]) -> bool {
    let graph = |b: &[u8]| b.get(8..12) == Some(GRAPH) && b[3] < 0x80 && b[..4] >= [16, 0, 0, 0][..];
    graph(b) || (b.starts_with(TESTS) && graph(&b[12.min(b.len())..])) || b.starts_with(PACKED) || (b.len() >= 16 && OLD.iter().any(|o| b.starts_with(o.0)))
}

#[derive(Default)]
pub struct Megengine(Walker<St>);

impl Plugin for Megengine {
    fn manifest() -> Manifest<'static> {
        Manifest {
            id: "megengine",
            version: "0.1.0",
            kind: Kind::Native,
            abi_version: 1,
            architecture: None,
            roles: vec![Role::Parser],
            identification: Identification {
                extensions: vec![".mge"],
                magic: vec![(8, GRAPH), (0, TESTS), (0, PACKED), (0, b"MGBC"), (0, b"MGBS")],
                rank: Rank::Structure,
                supersedes: vec![],
                load_policy: LoadPolicy::Full,
                claims: vec![],
                container: Some(Container { enumerates: true, random_access: false }),
            },
            profiles: vec![],
            unipath_drivers: vec!["ns+megengine"],
            value_layout_cddl: None,
            runtime_requirements: vec![],
            inputs: 1,
            takes: vec![],
        }
    }

    fn new() -> Self {
        Megengine::default()
    }

    fn probe(&mut self, _name: &str, input: &Input) -> Probe {
        probe_head(input, 24, |b| Probe::Is(is(b)))
    }

    fn step<'a>(&'a mut self, input: &'a Input<'a>) -> Output<'a> {
        self.0.step(input)
    }
}

export_plugin!(pparse_plugin_v1_megengine, Megengine);
