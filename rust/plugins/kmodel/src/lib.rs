//! The parser for models that nncase compiles for the chips of Kendryte (`.kmodel`), versions 3 to 7. Format notes: `packages/thirdparty_pparse/docs/formats/FORMAT-kmodel.md`.
//!
//! Versions 3 and 4 have a list of layers: the root is `{version, ...}` with the fields of the header, and each `layer` `{name, type}`, named by its number; version 4 has a child `constants` before them. From version 5 on there are `module`s
//! `{name, kind, version, size, mempools}` with their `function`s and `section`s; what is in the sections is code of the chip or of a virtual machine, and is not read.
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

const MAGIC: &[u8] = b"LDMK";
const MOST: u64 = 100_000;
const FEW: u64 = 64;

#[derive(Default)]
struct St {
    version: u64,
    /// Where the next one is.
    at: u64,
    /// Layers or modules that are done, and how many there are.
    index: u64,
    count: u64,
    /// The table of the layers.
    table: u64,
    /// The module that is open, and where it ends; 0 for none.
    start: u64,
    end: u64,
    /// What it has left.
    functions: u64,
    sections: u64,
    /// What it has already.
    done: u64,
    /// The node that this output has added for it.
    here: Option<NodeTarget>,
}

impl State for St {
    fn decode(v: &Value, _: Span) -> Option<St> {
        if *v == Value::Null {
            return Some(St::default());
        }
        let mut r = StateReader::new(v, "k")?;
        Some(St { version: r.u64()?, at: r.u64()?, index: r.u64()?, count: r.u64()?, table: r.u64()?, start: r.u64()?, end: r.u64()?, functions: r.u64()?, sections: r.u64()?, done: r.u64()?, here: None })
    }
    fn encode(&self, _: &mut Pool) -> PV {
        PV::List(vec![PV::Str("k"), PV::int(self.version), PV::int(self.at), PV::int(self.index), PV::int(self.count), PV::int(self.table), PV::int(self.start), PV::int(self.end), PV::int(self.functions), PV::int(self.sections), PV::int(self.done)])
    }
}

/// The text before a zero.
fn short(b: &[u8]) -> &[u8] {
    &b[..b.iter().position(|c| *c == 0).unwrap_or(b.len())]
}

fn words(f: &File, at: u64, count: u64) -> Result<Vec<u64>, Miss> {
    Ok(f.around(at, 4 * count)?.chunks_exact(4).map(|b| u32::from_le_bytes([b[0], b[1], b[2], b[3]]).into()).collect())
}

fn list(v: &[u64]) -> PV {
    PV::List(v.iter().map(|n| PV::int(*n)).collect())
}

/// Lists of `n` numbers.
fn lists(v: &[u64], n: usize) -> PV {
    PV::List(v.chunks_exact(n).map(list).collect())
}

/// The inputs or outputs of a function of version 5, and where they end.
fn values(f: &File, mut at: u64, count: u64, end: u64) -> Result<(PV, u64), Stop> {
    let mut shapes = at + 12 * count;
    let mut out = Vec::new();
    for _ in 0..count {
        if shapes + 4 > end {
            return bad("the values of a function are damaged");
        }
        let b = f.around(at, 2)?;
        let (location, dtype) = (b[0], b[1]);
        let place = words(f, at + 4, 2)?;
        let rank = f.number(shapes, 4, false)?;
        if rank > FEW || shapes + 4 + 4 * rank > end {
            return bad("the values of a function are damaged");
        }
        let shape = words(f, shapes + 4, rank)?;
        out.push(PV::map(vec![("location", PV::int(location.into())), ("dtype", PV::int(dtype.into())), ("start", PV::int(place[0])), ("size", PV::int(place[1])), ("shape", list(&shape))]));
        at += 12;
        shapes += 4 + 4 * rank;
    }
    Ok((PV::List(out), shapes))
}

impl St {
    fn header(&mut self, f: &File, out: &mut Out) -> Result<(), Stop> {
        let magic = f.around(0, 4)? == MAGIC;
        let version = if magic { f.number(4, 4, false)? } else { f.number(0, 4, false)? };
        let mut v = vec![("version", PV::int(version))];
        match (magic, version) {
            (false, 3) => {
                let w = words(f, 0, 7)?;
                let (layers, outputs) = (w[3], w[6]);
                if w[2] != 0 || layers == 0 || layers > MOST || outputs > MOST {
                    return bad("the header is damaged");
                }
                v.extend([("flags", PV::int(w[1])), ("arch", PV::int(w[2])), ("max_start_address", PV::int(w[4])), ("main_mem_usage", PV::int(w[5]))]);
                v.push(("outputs", lists(&words(f, 28, 2 * outputs)?, 2)));
                (self.count, self.table) = (layers, 28 + 8 * outputs);
                self.at = self.table + 8 * layers;
                f.has(self.table, 8 * layers)?;
                out.root(PV::map(v));
            }
            (true, 4) => {
                let w = words(f, 0, 10)?;
                let (constants, nodes, inputs, outputs) = (w[4], w[6], w[7], w[8]);
                if w[3] > 1 || nodes > MOST || inputs > FEW || outputs > FEW {
                    return bad("the header is damaged");
                }
                v.extend([("flags", PV::int(w[2])), ("target", PV::int(w[3])), ("main_mem", PV::int(w[5]))]);
                let four = |at: u64, n: u64| words(f, at, 4 * n).map(|w: Vec<u64>| lists(&w, 4));
                v.extend([("inputs", four(40, inputs)?), ("input_shapes", four(40 + 16 * inputs, inputs)?), ("outputs", four(40 + 32 * inputs, outputs)?)]);
                let start = 40 + 32 * inputs + 16 * outputs;
                f.has(start, constants + 8 * nodes)?;
                out.root(PV::map(v));
                out.add(NodeTarget::SelfNode, "constants", Some((start, constants)), PV::map(vec![("name", PV::Str("constants"))]));
                (self.count, self.table) = (nodes, start + constants);
                self.at = self.table + 8 * nodes;
            }
            (true, 5..=7) => {
                let w = words(f, 0, 8)?;
                let (size, w): (u64, &[u64]) = if version == 5 { (w[2], &w[3..]) } else { (32, &w[2..7]) };
                if size < 32 || w[2] > FEW {
                    return bad("the header is damaged");
                }
                f.has(0, size)?;
                v.extend([("flags", PV::int(w[0])), ("alignment", PV::int(w[1])), ("entry_module", PV::int(w[3])), ("entry_function", PV::int(w[4]))]);
                out.root(PV::map(v));
                (self.count, self.at) = (w[2], size);
            }
            (true, _) => return unsupported("this version is not known"),
            _ => return bad("it does not begin as a model for Kendryte"),
        }
        self.version = version;
        Ok(())
    }

    fn module(&mut self, f: &File, out: &mut Out) -> Result<(), Stop> {
        let at = self.at;
        let kind = f.around(at, 16)?;
        let mut v = vec![("name", out.text(&digits(self.index))), ("kind", out.text(short(kind)))];
        let (body, size, sections, functions, version);
        match self.version {
            5 => {
                let w = words(f, at + 16, 8)?;
                if w[1] < 48 || w[3] > FEW || w[4] > FEW {
                    return bad("the header of a module is damaged");
                }
                let mut pools = Vec::new();
                for i in 0..w[3] {
                    let row = at + w[1] + 8 * i;
                    pools.push(PV::List(vec![PV::int(f.number(row, 1, false)?), PV::int(f.number(row + 4, 4, false)?)]));
                }
                v.push(("mempools", PV::List(pools)));
                (body, size, sections, functions, version) = (w[1] + 8 * (w[3] + w[4]), w[2], w[5], w[6], w[0]);
            }
            6 => {
                let w = words(f, at + 16, 4)?;
                (body, size, sections, functions, version) = (32, w[1], w[2], w[3], w[0]);
            }
            _ => {
                let w = words(f, at + 16, 4)?;
                (body, size, sections, functions, version) = (40, f.number(at + 32, 8, false)?, w[1], w[2], w[0]);
            }
        }
        if sections > FEW || functions > MOST || size < body {
            return bad("the header of a module is damaged");
        }
        f.has(at, body)?;
        let end = at.checked_add(size).ok_or(Miss::Cut)?;
        v.extend([("version", PV::int(version)), ("size", PV::int(size))]);
        self.here = Some(out.add(NodeTarget::SelfNode, "module", Some((at, body)), PV::map(v)));
        (self.start, self.end, self.at, self.functions, self.sections, self.done) = (at, end, at + body, functions, sections, 0);
        Ok(())
    }

    fn function(&mut self, f: &File, out: &mut Out) -> Result<(), Stop> {
        let at = self.at;
        let mut v = vec![("name", out.text(&digits(self.done)))];
        let (size, least);
        if self.version == 5 {
            let w = words(f, at, 8)?;
            (size, least) = (w[1], 32);
            if w[4] > FEW || w[5] > FEW {
                return bad("the header of a function is damaged");
            }
            v.extend([("entrypoint", PV::int(w[6])), ("text_size", PV::int(w[7])), ("input_pool_size", PV::int(w[2])), ("output_pool_size", PV::int(w[3]))]);
            if size >= least && at + size <= self.end {
                f.has(at, size)?;
                let (inputs, next) = values(f, at + w[0].max(32), w[4], at + size)?;
                let (outputs, _) = values(f, next, w[5], at + size)?;
                v.extend([("inputs", inputs), ("outputs", outputs)]);
            }
        } else {
            let w = words(f, at, if self.version == 6 { 6 } else { 8 })?;
            let wide = |i: usize| w[i] | w[i + 1] << 32;
            let (parameters, sections, entry, text);
            (parameters, sections, entry, text, size, least) = if self.version == 6 { (w[0], w[4], w[1], w[2], w[3], 24) } else { (w[0], w[1], wide(2), wide(4), wide(6), 32) };
            v.extend([("entrypoint", PV::int(entry)), ("text_size", PV::int(text)), ("parameters", PV::int(parameters)), ("sections", PV::int(sections))]);
        }
        if size < least || at.checked_add(size).is_none_or(|e| e > self.end) {
            return bad("a function is not inside its module");
        }
        f.has(at, size)?;
        self.add(out, "function", (at, size), v);
        self.at = at + size;
        self.functions -= 1;
        Ok(())
    }

    fn section(&mut self, f: &File, out: &mut Out) -> Result<(), Stop> {
        let at = self.at;
        let name = out.text(short(f.around(at, 16)?));
        let w = words(f, at + 16, [4, 6, 10][self.version as usize - 5])?;
        let wide = |i: usize| w[i] | w[i + 1] << 32;
        let (header, start, size, memory) = match self.version {
            5 => (32, w[1], w[2], None),
            6 => (40, w[2], w[3], Some(w[4])),
            _ => (56, wide(4), wide(6), Some(wide(8))),
        };
        let place = (at + header).checked_add(start);
        let Some((place, end)) = place.and_then(|p| Some((p, p.checked_add(size)?))).filter(|p| p.1 <= self.end) else { return bad("a section is not inside its module") };
        f.has(place, size)?;
        self.add(out, "section", (place, size), vec![("name", name), ("flags", PV::int(w[0])), ("memory_size", memory.map_or(PV::Null, PV::int))]);
        self.at = end.next_multiple_of(8);
        self.sections -= 1;
        Ok(())
    }

    fn add(&mut self, out: &mut Out, kind: &'static str, at: (u64, u64), v: Vec<(&'static str, PV)>) {
        let module = match self.here {
            Some(n) => n,
            None => out.child(NodeTarget::SelfNode, self.index),
        };
        self.here = Some(module);
        out.add(module, kind, Some(at), PV::map(v));
        self.done = if kind == "function" && self.functions == 1 { 0 } else { self.done + 1 };
    }
}

impl Walk for St {
    const CUT: &'static str = "the file ends before what its header says";

    fn begin(&mut self) {
        self.here = None;
    }

    fn next(&mut self, f: &File, out: &mut Out) -> Result<bool, Stop> {
        if self.version == 0 {
            self.header(f, out)?;
        } else if self.start > 0 {
            if self.functions > 0 {
                self.function(f, out)?;
            } else if self.sections > 0 {
                self.section(f, out)?;
            } else {
                f.has(self.start, self.end - self.start)?;
                (self.at, self.start, self.here) = (self.end, 0, None);
                self.index += 1;
            }
        } else if self.index == self.count {
            return Ok(true);
        } else if self.version > 4 {
            self.module(f, out)?;
        } else {
            let row = words(f, self.table + 8 * self.index, 2)?;
            f.has(self.at, row[1])?;
            let v = vec![("name", out.text(&digits(self.index))), ("type", PV::int(row[0]))];
            out.add(NodeTarget::SelfNode, "layer", Some((self.at, row[1])), PV::map(v));
            self.at += row[1];
            self.index += 1;
        }
        Ok(false)
    }

    fn length(&self, whole: u64) -> u64 {
        self.at.min(whole)
    }
}

/// Version 3 has nothing to know it by but a few numbers that fit.
fn look(b: &[u8], size: u64) -> bool {
    let word = |i: usize| b.get(4 * i..4 * i + 4).map_or(u64::MAX, |b| u32::from_le_bytes([b[0], b[1], b[2], b[3]]).into());
    if b.starts_with(MAGIC) {
        return (4..=7).contains(&word(1));
    }
    let (layers, outputs) = (word(3), word(6));
    word(0) == 3 && word(1) < 16 && word(2) == 0 && (1..=MOST).contains(&layers) && (1..=FEW).contains(&outputs) && 28 + 8 * (layers + outputs) <= size
}

#[derive(Default)]
pub struct Kmodel(Walker<St>);

impl Plugin for Kmodel {
    fn manifest() -> Manifest<'static> {
        Manifest {
            id: "kmodel",
            version: "0.1.0",
            kind: Kind::Native,
            abi_version: 1,
            architecture: None,
            roles: vec![Role::Parser],
            identification: Identification {
                extensions: vec![".kmodel"],
                magic: vec![(0, MAGIC)],
                rank: Rank::Structure,
                supersedes: vec![],
                load_policy: LoadPolicy::Full,
                claims: vec![],
                container: Some(Container { enumerates: true, random_access: false }),
            },
            profiles: vec![],
            unipath_drivers: vec!["ns+kmodel"],
            value_layout_cddl: None,
            runtime_requirements: vec![],
            inputs: 1,
            takes: vec![],
        }
    }

    fn new() -> Self {
        Kmodel::default()
    }

    fn probe(&mut self, _name: &str, input: &Input) -> Probe {
        probe_head(input, 64, |b| Probe::Is(look(b, input.span.length)))
    }

    fn step<'a>(&'a mut self, input: &'a Input<'a>) -> Output<'a> {
        self.0.step(input)
    }
}

export_plugin!(pparse_plugin_v1_kmodel, Kmodel);
