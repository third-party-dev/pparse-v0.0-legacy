//! The parser for what Samsung's compiler puts around the flatbuffer of a model (`NNC3`, `.nnc`), and for the program of the NPU (NCP) in it.
//! Format notes: `packages/thirdparty_pparse/docs/formats/FORMAT-nnc.md`.
//!
//! The root of a file is `{form: "nnc3", version}`. Its child `model` is the flatbuffer, opened with the profile `ennc`, which also reads the older files that are only that. The others are the sections: `npu_binary`, `weight_binary`,
//! `bias_binary`. `npu_binary` is opened with this parser: the root is `{form: "ncp"}` and what the header says, with a `vector` `{name, record_size}` for each of its tables, whose `record`s are lists of numbers, and then `data` `{name}`
//! for the code (`isa[0]`), weights and constants that the tables name. Data that is not in the program, but in a section, has only its `offset` and `length`. The layout of version 29 is a guess from two files.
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

const NCP: [u8; 4] = [0xE0, 0xFE, 0x0F, 0x0C];
const END: u64 = 0xC0DE_C0DE;
const SECTIONS: [&str; 3] = ["npu_binary", "weight_binary", "bias_binary"];
/// Of a table.
const MOST: u64 = 1 << 20;

/// The name of a table, where the header has its place and its count (0 for one record), and the length of a record.
type Table = (&'static str, u64, u64, u64);

struct Layout {
    version: u64,
    header: u64,
    body: u64,
    model: (u64, u64),
    build: &'static [(u64, u64)],
    tables: &'static [Table],
    /// In a record of `address`: the place and the size.
    address: (usize, usize),
    /// The same in a record of `group`.
    group: (usize, usize),
    /// In a record of `memory`: the number of its address.
    memory: usize,
    kinds: [(u32, &'static str); 3],
}

/// All places in a record are in words.
const LAYOUTS: [Layout; 3] = [
    Layout {
        version: 27,
        header: 0x1B0,
        body: 0x88,
        model: (0x14, 20),
        build: &[],
        tables: &[
            ("address", 0x40, 0x44, 16), ("memory", 0x48, 0x4C, 36), ("pwrest", 0x50, 0x54, 16), ("interruption", 0x58, 0x5C, 28), ("group", 0x60, 0x64, 68), ("thread", 0x68, 0x6C, 28),
            ("constant", 0x70, 0x74, 12), ("cu", 0x78, 0x7C, 16), ("ntc", 0x80, 0, 4), ("llc", 0xA4, 0xA8, 16),
        ],
        address: (1, 3),
        group: (15, 16),
        memory: 8,
        kinds: [(7, "weight"), (10, "cdata"), (13, "cucode")],
    },
    Layout {
        version: 28,
        header: 0x22C,
        body: 0x7C,
        model: (0x14, 64),
        build: &[(0x158, 40)],
        tables: &[
            ("address", 0x184, 0x188, 16), ("memory", 0x190, 0x194, 104), ("group", 0x19C, 0x1A0, 60), ("thread", 0x1A8, 0x1AC, 24), ("interruption", 0x1B4, 0x1B8, 28), ("descriptor", 0x1C0, 0x1C4, 20),
            ("kernel", 0x1CC, 0x1D0, 72), ("pwrest", 0x1D8, 0x1DC, 16), ("llc", 0x1E4, 0x1E8, 16),
        ],
        address: (1, 3),
        group: (7, 9),
        memory: 21,
        kinds: [(7, "cucode"), (8, "weight"), (9, "cdata")],
    },
    Layout {
        version: 29,
        header: 0x280,
        body: 0xCC,
        model: (0x64, 64),
        build: &[(0x14, 40), (0x3C, 40)],
        tables: &[
            ("address", 0x1D8, 0x1DC, 24), ("memory", 0x1E4, 0x1E8, 104), ("group", 0x1F0, 0x1F4, 68), ("thread", 0x1FC, 0x200, 72), ("interruption", 0x208, 0x20C, 28), ("llc", 0x22C, 0x230, 16),
        ],
        address: (1, 5),
        group: (9, 11),
        memory: 21,
        kinds: [(7, "cucode"), (8, "weight"), (9, "cdata")],
    },
];

#[derive(Default)]
struct St {
    /// Of the program; 0 before the start.
    version: u64,
    /// Tables that are done, and nodes of them.
    table: u64,
    nodes: u64,
    /// Records of this one that are done.
    record: u64,
    /// Where a file with sections ends; 0 for a program.
    end: u64,
    /// The node that this output has added for it.
    here: Option<NodeTarget>,
}

impl State for St {
    fn decode(v: &Value, _: Span) -> Option<St> {
        if *v == Value::Null {
            return Some(St::default());
        }
        let mut r = StateReader::new(v, "n")?;
        Some(St { version: r.u64()?, table: r.u64()?, nodes: r.u64()?, record: r.u64()?, end: r.u64()?, here: None })
    }
    fn encode(&self, _: &mut Pool) -> PV {
        PV::List(vec![PV::Str("n"), PV::int(self.version), PV::int(self.table), PV::int(self.nodes), PV::int(self.record), PV::int(self.end)])
    }
}

/// The text before a zero.
fn short(b: &[u8]) -> &[u8] {
    &b[..b.iter().position(|c| *c == 0).unwrap_or(b.len())]
}

fn words(b: &[u8]) -> impl Iterator<Item = u32> {
    b.chunks_exact(4).map(|b| u32::from_le_bytes([b[0], b[1], b[2], b[3]]))
}

/// The place, the count of records and the length of all of a table; 0 of them if it is not inside the program.
fn table(f: &File, l: &Layout, t: &Table) -> Result<(u64, u64, u64), Miss> {
    let at = f.number(t.1, 4, false)?;
    let count = if t.2 > 0 { f.number(t.2, 4, false)? } else { (at > 0).into() };
    let size = count * t.3;
    Ok(if size > MOST || at < l.header || at + size > f.end() { (at, 0, size) } else { (at, count, size) })
}

fn container(f: &File, out: &mut Out) -> Result<u64, Stop> {
    let version = f.number(4, 4, false)?;
    let (at, size, count) = (f.number(8, 4, false)?, f.number(16, 8, false)?, f.number(24, 4, false)?);
    if count == 0 || count > 16 || at < 32 + 24 * count || size < 8 {
        return bad("the header of the file is damaged");
    }
    f.has(32, 24 * count)?;
    let ours = f.around(at + 4, 4)? == b"ENNC";
    if !ours {
        return bad("there is no model of ENN in it");
    }
    out.root(PV::map(vec![("form", PV::Str("nnc3")), ("version", PV::int(version))]));
    f.has(at, size)?;
    let mut end = at + size;
    let node = out.add(NodeTarget::SelfNode, "model", Some((at, size)), PV::map(vec![("name", PV::Str("model"))]));
    out.open(node, "flatbuffers", "ennc", (at, size));
    for i in 0..count {
        let row = 32 + 24 * i;
        let place = f.number(row + 8, 8, false)?.checked_add(at).ok_or(Miss::Cut)?;
        let size = f.number(row + 16, 8, false)?;
        f.has(place, size)?;
        end = end.max(place + size);
        let program = i == 0 && size >= 4 && f.around(place, 4)? == NCP;
        let name = match SECTIONS.get(i as usize) {
            Some(s) => PV::Str(s),
            None => out.text(&[&b"section"[..], &digits(i)].concat()),
        };
        let node = out.add(NodeTarget::SelfNode, "section", Some((place, size)), PV::map(vec![("name", name), ("index", PV::int(f.number(row, 4, false)?))]));
        if program {
            out.open(node, "samsung_nnc", "", (place, size));
        }
    }
    Ok(end)
}

impl St {
    fn header(&mut self, f: &File, out: &mut Out) -> Result<(), Stop> {
        let version = f.number(4, 4, false)?;
        let mut v = vec![("form", PV::Str("ncp")), ("version", PV::int(version)), ("intrinsic_version", PV::int(f.number(12, 4, false)?)), ("abi_version", PV::int(f.number(16, 4, false)?))];
        let Some(l) = LAYOUTS.iter().find(|l| l.version == version) else {
            out.root(PV::map(v));
            return unsupported("the layout of this version is not known");
        };
        f.has(0, l.header)?;
        let name = out.text(short(f.around(l.model.0, l.model.1)?));
        let mut build = Vec::new();
        for b in l.build {
            build.push(out.text(short(f.around(b.0, b.1)?)));
        }
        v.extend([("model_name", name), ("build", PV::List(build)), ("body_offset", PV::int(f.number(l.body, 4, false)?)), ("body_size", PV::int(f.number(l.body + 4, 4, false)?))]);
        let closed = f.number(l.header - 4, 4, false)? == END;
        out.root(PV::map(v));
        if !closed {
            out.error(NodeTarget::SelfNode, ErrorCode::Malformed, "the header does not end as it should");
        }
        self.version = version;
        Ok(())
    }

    /// What the tables name.
    fn data(&self, f: &File, l: &Layout, out: &mut Out) -> Result<(), Stop> {
        let of = |name: &str| -> Result<(&[u8], usize), Stop> {
            let Some(t) = l.tables.iter().find(|t| t.0 == name) else { return Ok((&[], 4)) };
            let (at, count, size) = table(f, l, t)?;
            Ok((if count > 0 { f.around(at, size)? } else { &[] }, t.3 as usize))
        };
        let (body, all) = (f.number(l.body, 4, false)?, f.end());
        let word = |b: &[u8], i: usize| words(b.get(4 * i..).unwrap_or(&[])).next().unwrap_or(0);
        let mut found: Vec<(Vec<u8>, u64, u64)> = Vec::new();
        let named = |name: &str, i: u64| [name.as_bytes(), b"[", &digits(i), b"]"].concat();
        let (groups, width) = of("group")?;
        for (i, g) in groups.chunks_exact(width).enumerate() {
            let size = word(g, l.group.1);
            if size > 0 {
                found.push((named("isa", i as u64), body + u64::from(word(g, l.group.0)), size.into()));
            }
        }
        let (addresses, long) = of("address")?;
        let (memory, width) = of("memory")?;
        let base = if l.version == 27 { 0 } else { body };
        let (mut seen, first, mut lost) = ([0; 3], found.len(), false);
        for m in memory.chunks_exact(width) {
            let Some(k) = l.kinds.iter().position(|k| k.0 == word(m, 0)) else { continue };
            let Some(a) = addresses.chunks_exact(long).nth(word(m, l.memory) as usize) else {
                lost = true;
                continue;
            };
            let place = (base + u64::from(word(a, l.address.0)), u64::from(word(a, l.address.1)));
            if place.1 > 0 && !found[first..].iter().any(|x| (x.1, x.2) == place) && found.len() < 4096 {
                found.push((named(l.kinds[k].1, seen[k]), place.0, place.1));
                seen[k] += 1;
            }
        }
        // Weights can be in sections of their own: their places count from there, and would be in the code here.
        let end = base + if l.version == 27 { body } else { 0 } + f.number(l.body + 4, 4, false)?;
        let code: Vec<(u64, u64)> = found[..first].iter().map(|x| (x.1, x.1 + x.2)).collect();
        for (i, (name, at, size)) in found.into_iter().enumerate() {
            let inside = at + size <= end.max(all) && (i < first || !code.iter().any(|c| at < c.1 && c.0 < at + size));
            if inside && at + size > all {
                return Err(Miss::Cut.into());
            }
            let mut v = vec![("name", out.text(&name))];
            if !inside {
                v.extend([("offset", PV::int(at - base)), ("length", PV::int(size))]);
            }
            out.add(NodeTarget::SelfNode, "data", inside.then_some((at, size)), PV::map(v));
        }
        if lost {
            out.error(NodeTarget::SelfNode, ErrorCode::Malformed, "a part of the memory has an address that is not in the table");
        }
        Ok(())
    }
}

impl Walk for St {
    const CUT: &'static str = "the file ends before what its header says";

    fn begin(&mut self) {
        self.here = None;
    }

    fn next(&mut self, f: &File, out: &mut Out) -> Result<bool, Stop> {
        if self.version == 0 {
            let magic = f.around(0, 4)?;
            if magic == b"NNC3" {
                self.end = container(f, out)?;
                return Ok(true);
            }
            if magic != NCP {
                return bad("it does not begin as a file for Samsung's NPU");
            }
            self.header(f, out)?;
            return Ok(false);
        }
        let Some(l) = LAYOUTS.iter().find(|l| l.version == self.version) else { return Ok(true) };
        let Some(t) = l.tables.get(self.table as usize) else {
            self.data(f, l, out)?;
            return Ok(true);
        };
        let (at, count, size) = table(f, l, t)?;
        if count == 0 && size > 0 {
            if at + size > f.end() && size <= MOST {
                return Err(Miss::Cut.into());
            }
            out.error(NodeTarget::SelfNode, ErrorCode::Malformed, "a table is not inside the program");
        }
        if self.record == count {
            (self.table, self.record, self.here) = (self.table + 1, 0, None);
            self.nodes += u64::from(count > 0);
            return Ok(false);
        }
        let place = at + self.record * t.3;
        let some = (count - self.record).min(64);
        let b = f.around(place, some * t.3)?;
        let node = match self.here {
            Some(n) => n,
            None if self.record > 0 => out.child(NodeTarget::SelfNode, self.nodes),
            None => out.add(NodeTarget::SelfNode, "vector", Some((at, size)), PV::map(vec![("name", PV::Str(t.0)), ("record_size", PV::int(t.3))])),
        };
        for (i, r) in b.chunks_exact(t.3 as usize).enumerate() {
            out.add(node, "record", Some((place + i as u64 * t.3, t.3)), PV::List(words(r).map(|n| PV::int(n.into())).collect()));
        }
        self.here = Some(node);
        self.record += some;
        Ok(false)
    }

    fn length(&self, whole: u64) -> u64 {
        if self.end > 0 { self.end } else { whole }
    }
}

fn look(b: &[u8], _: u64) -> bool {
    b.len() >= 32 && b.starts_with(b"NNC3") || b.len() >= 20 && b.starts_with(&NCP)
}

#[derive(Default)]
pub struct SamsungNnc(Walker<St>);

impl Plugin for SamsungNnc {
    fn manifest() -> Manifest<'static> {
        Manifest {
            id: "samsung_nnc",
            version: "0.1.0",
            kind: Kind::Native,
            abi_version: 1,
            architecture: None,
            roles: vec![Role::Parser],
            identification: Identification {
                extensions: vec![".nnc"],
                magic: vec![(0, b"NNC3"), (0, &NCP)],
                rank: Rank::Structure,
                supersedes: vec![],
                load_policy: LoadPolicy::Full,
                claims: vec![],
                container: Some(Container { enumerates: true, random_access: false }),
            },
            profiles: vec![],
            unipath_drivers: vec!["ns+samsung_nnc"],
            value_layout_cddl: None,
            runtime_requirements: vec![],
            inputs: 1,
            takes: vec![],
        }
    }

    fn new() -> Self {
        SamsungNnc::default()
    }

    fn probe(&mut self, _name: &str, input: &Input) -> Probe {
        probe_head(input, 64, |b| Probe::Is(look(b, input.span.length)))
    }

    fn step<'a>(&'a mut self, input: &'a Input<'a>) -> Output<'a> {
        self.0.step(input)
    }
}

export_plugin!(pparse_plugin_v1_samsung_nnc, SamsungNnc);
