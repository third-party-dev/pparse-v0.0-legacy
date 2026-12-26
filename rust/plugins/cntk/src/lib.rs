//! The parser for models of the Cognitive Toolkit (CNTK) that are not only a message: those of version 1, a stream of records with names in UTF-16, and the large ones of version 2.
//! Format notes: `packages/thirdparty_pparse/docs/formats/FORMAT-cntk.md`.
//!
//! The root of version 1 is `{form: "v1", version, node_count}`. What a node has depends on its type and is not read, but the arrays in it are found: each is a `tensor` child, `{name, label, rows, cols,
//! dtype, nbytes}`, whose span is its numbers, column by column. What is between them are `records` children, `{texts}`, all texts there: the type of a node comes just before its name. Then come a
//! `relation` child for each node, `{node, inputs}`, and a `group` child for each list of nodes with a purpose, `{group, nodes}`.
//! The root of version 2 is `{form: "v2"}` with a `model` child, opened with the profile `cntk-v2`, and a `payloads` child, the numbers after it. A smaller model of version 2 is only the message.
#![cfg_attr(target_arch = "wasm32", no_std)]
#![deny(unsafe_code)]

extern crate alloc;

use alloc::vec;
use alloc::vec::Vec;
use pparse_sdk::cbor::Value;
use pparse_sdk::live::State;
use pparse_sdk::msg::*;
use pparse_sdk::pool::*;
use pparse_sdk::reads::Miss;
use pparse_sdk::walk::*;
use pparse_sdk::{Plugin, Probe, export_plugin};

const LARGE: &[u8] = b"ktnc";
/// Bytes of a name with its end.
const MAX_NAME: u64 = 2048;
const MAX_INPUTS: u64 = 100_000;
/// What is searched for an array at once.
const CHUNK: u64 = 1 << 16;

/// `part`: 0 the header, 1 the nodes, 2 the relations, 3 the groups.
#[derive(Default)]
struct St {
    at: u64,
    part: u64,
    count: u64,
    done: u64,
}

impl State for St {
    fn decode(v: &Value, _: Span) -> Option<St> {
        if *v == Value::Null {
            return Some(St::default());
        }
        let mut r = StateReader::new(v, "c")?;
        Some(St { at: r.u64()?, part: r.u64()?, count: r.u64()?, done: r.u64()? })
    }
    fn encode(&self, _: &mut Pool) -> PV {
        PV::List(vec![PV::Str("c"), PV::int(self.at), PV::int(self.part), PV::int(self.count), PV::int(self.done)])
    }
}

/// As the file has it: UTF-16 and a zero.
fn wide(text: &str) -> Vec<u8> {
    text.bytes().chain([0]).flat_map(|c| [c, 0]).collect()
}

fn find(b: &[u8], what: &[u8]) -> Option<usize> {
    b.windows(what.len()).position(|w| w == what)
}

/// Reads one thing after another.
struct Cur<'f, 'r> {
    f: &'f File<'r>,
    at: u64,
}

impl Cur<'_, '_> {
    /// A text, in UTF-8.
    fn text(&mut self) -> Result<Vec<u8>, Stop> {
        let b = self.f.up_to(self.at, MAX_NAME)?;
        let units = b.as_chunks::<2>().0;
        let Some(n) = units.iter().position(|c| *c == [0, 0]) else {
            return if (b.len() as u64) < MAX_NAME { Err(Stop::Miss(Miss::Cut)) } else { bad("a name is too long") };
        };
        self.at += 2 * n as u64 + 2;
        let mut out = Vec::new();
        for c in char::decode_utf16(units[..n].iter().map(|c| u16::from_le_bytes(*c))) {
            out.extend_from_slice(c.unwrap_or(char::REPLACEMENT_CHARACTER).encode_utf8(&mut [0; 4]).as_bytes());
        }
        Ok(out)
    }
    fn mark(&mut self, text: &str) -> Result<(), Stop> {
        if self.text()? == text.as_bytes() { Ok(()) } else { bad("something else is where a part of the file has to begin or end") }
    }
    fn u64(&mut self) -> Result<u64, Stop> {
        self.at += 8;
        Ok(self.f.u64(self.at - 8)?)
    }
    fn texts(&mut self, out: &mut Out, n: u64) -> Result<PV, Stop> {
        (0..n).map(|_| self.text().map(|t| out.text(&t))).collect::<Result<_, _>>().map(PV::List)
    }
}

/// The texts of ASCII in some bytes. A small number looks like a text of one character, too.
fn texts(b: &[u8]) -> Vec<Vec<u8>> {
    let (mut out, mut i) = (Vec::new(), 0);
    while i + 4 <= b.len() {
        let run = b[i..].as_chunks::<2>().0.iter().take(512).take_while(|c| (b' '..=b'~').contains(&c[0]) && c[1] == 0).count();
        if run > 0 && b[i + 2 * run..].starts_with(&[0, 0]) {
            out.push(b[i..i + 2 * run].iter().copied().step_by(2).collect());
            i += 2 * run + 2;
        } else {
            i += 1;
        }
    }
    out
}

impl St {
    fn header(&mut self, f: &File, out: &mut Out) -> Result<bool, Stop> {
        if f.get(0, 4)? == LARGE {
            let n = f.u32(4)?;
            f.has(8, n)?;
            out.root(PV::map(vec![("form", PV::Str("v2"))]));
            let node = out.add(NodeTarget::SelfNode, "model", Some((8, n)), PV::map(vec![("name", PV::Str("model"))]));
            out.open(node, "protobuf", "cntk-v2", (8, n));
            let left = f.end() - 8 - n;
            if left > 0 {
                out.add(NodeTarget::SelfNode, "payloads", Some((8 + n, left)), PV::map(vec![("name", PV::Str("payloads"))]));
            }
            return Ok(true);
        }
        let mut c = Cur { f, at: 0 };
        c.mark("BCN")?;
        if c.text()? != b"BVersion" {
            return unsupported("a file without a version is not read");
        }
        let version = c.u64()?;
        c.mark("EVersion")?;
        let count = c.u64()?;
        c.mark("BNodeList")?;
        out.root(PV::map(vec![("form", PV::Str("v1")), ("version", PV::int(version)), ("node_count", PV::int(count))]));
        *self = St { at: c.at, part: 1, count, done: 0 };
        Ok(false)
    }

    /// The texts up to the next array, and the array.
    fn nodes(&mut self, f: &File, out: &mut Out) -> Result<(), Stop> {
        let (matrix, end) = (wide("BMAT"), wide("ENodeList"));
        let b = f.up_to(self.at, CHUNK)?;
        let mut from = 0;
        let (n, last) = loop {
            let (m, e) = (find(&b[from..], &matrix), find(&b[from..], &end));
            match (m, e) {
                (Some(m), e) if e.is_none_or(|e| m < e) => {
                    let at = from + m;
                    // The word can be in something else.
                    if [2, 4, 8].contains(&f.u64(self.at + (at + matrix.len()) as u64)?) {
                        break (at, false);
                    }
                    from = at + 2;
                }
                (_, Some(e)) => break (from + e, true),
                _ if (b.len() as u64) < CHUNK => return Err(Stop::Miss(Miss::Cut)),
                _ => break (b.len() - 64, false),
            }
        };
        let found = texts(&b[..n]);
        let records = |out: &mut Out| {
            if n > 0 {
                let list = found.iter().map(|t| out.text(t)).collect();
                out.add(NodeTarget::SelfNode, "records", Some((self.at, n as u64)), PV::map(vec![("texts", PV::List(list))]));
            }
        };
        let mut c = Cur { f, at: self.at + n as u64 };
        if last {
            c.mark("ENodeList")?;
            c.mark("BRelation")?;
            records(out);
            (self.at, self.part) = (c.at, 2);
            return Ok(());
        }
        if !b[n..].starts_with(&matrix) {
            records(out);
            self.at = c.at;
            return Ok(());
        }
        c.mark("BMAT")?;
        let width = c.u64()?;
        let label = c.text()?;
        c.at += 4; // how it is stored
        let (rows, cols) = (c.u64()?, c.u64()?);
        let Some(size) = rows.checked_mul(cols).and_then(|n| n.checked_mul(width)).filter(|n| *n < 1 << 62) else {
            return bad("the size of an array cannot be right");
        };
        let at = c.at;
        f.has(at, size)?;
        c.at += size;
        c.mark("EMAT")?;
        records(out);
        // A parameter is of this type, and only its name comes after that.
        let name = found.iter().rposition(|t| t == b"LearnableParameter").and_then(|i| found.get(i + 1)).unwrap_or(&label);
        let value = vec![
            ("name", out.text(name)),
            ("label", out.text(&label)),
            ("rows", PV::int(rows)),
            ("cols", PV::int(cols)),
            ("dtype", PV::Str(match width { 2 => "F16", 4 => "F32", _ => "F64" })),
            ("nbytes", PV::int(size)),
        ];
        out.add(NodeTarget::SelfNode, "tensor", Some((at, size)), PV::map(value));
        self.at = c.at;
        Ok(())
    }

    fn relation(&mut self, f: &File, out: &mut Out) -> Result<(), Stop> {
        f.near(self.at, 2, 4096)?;
        let mut c = Cur { f, at: self.at };
        if self.done == self.count {
            c.mark("ERelation")?;
            c.mark("BRootNodes")?;
            self.part = 3;
        } else {
            let (name, n) = (c.text()?, c.u64()?);
            if n > MAX_INPUTS {
                return bad("a node has too many inputs");
            }
            let value = vec![("node", out.text(&name)), ("inputs", c.texts(out, n)?)];
            out.add(NodeTarget::SelfNode, "relation", Some((self.at, c.at - self.at)), PV::map(value));
            self.done += 1;
        }
        self.at = c.at;
        Ok(())
    }

    fn group(&mut self, f: &File, out: &mut Out) -> Result<bool, Stop> {
        let mut c = Cur { f, at: self.at };
        let name = c.text()?;
        if name == b"ERootNodes" {
            c.mark("ECN")?;
            let left = f.end().saturating_sub(c.at);
            if left > 0 {
                out.add(NodeTarget::SelfNode, "rest", Some((c.at, left)), PV::Null);
            }
            return Ok(true);
        }
        let Some(kind) = name.strip_prefix(b"B").and_then(|n| n.strip_suffix(b"Nodes")) else {
            return bad("something else is where a list of nodes has to begin");
        };
        let n = c.u64()?;
        if n > self.count {
            return bad("a list has more nodes than there are");
        }
        let value = vec![("group", out.text(kind)), ("nodes", c.texts(out, n)?)];
        if c.text()?.strip_prefix(b"E") != name.get(1..) {
            return bad("a list of nodes does not end as it began");
        }
        out.add(NodeTarget::SelfNode, "group", Some((self.at, c.at - self.at)), PV::map(value));
        self.at = c.at;
        Ok(false)
    }
}

impl Walk for St {
    const CUT: &'static str = "the file ends inside a node or a list";

    fn next(&mut self, f: &File, out: &mut Out) -> Result<bool, Stop> {
        match self.part {
            0 => return self.header(f, out),
            1 => self.nodes(f, out)?,
            2 => self.relation(f, out)?,
            _ => return self.group(f, out),
        }
        Ok(false)
    }
}

#[derive(Default)]
pub struct Cntk(Walker<St>);

impl Plugin for Cntk {
    fn manifest() -> Manifest<'static> {
        Manifest {
            id: "cntk",
            version: "0.1.0",
            kind: Kind::Native,
            abi_version: 1,
            architecture: None,
            roles: vec![Role::Parser],
            identification: Identification {
                extensions: vec![".cmf", ".dnn"],
                magic: vec![(0, b"B\0C\0N\0\0\0"), (0, LARGE)],
                rank: Rank::Structure,
                supersedes: vec![],
                load_policy: LoadPolicy::Full,
                claims: vec![],
                container: Some(Container { enumerates: true, random_access: false }),
            },
            profiles: vec![],
            unipath_drivers: vec!["ns+cntk"],
            value_layout_cddl: None,
            runtime_requirements: vec![],
            inputs: 1,
            takes: vec![],
        }
    }

    fn new() -> Self {
        Cntk::default()
    }

    fn probe(&mut self, _name: &str, input: &Input) -> Probe {
        probe_head(input, 8, |b| Probe::Is(b == b"B\0C\0N\0\0\0" || b.starts_with(LARGE)))
    }

    fn step<'a>(&'a mut self, input: &'a Input<'a>) -> Output<'a> {
        self.0.step(input)
    }
}

export_plugin!(pparse_plugin_v1_cntk, Cntk);
