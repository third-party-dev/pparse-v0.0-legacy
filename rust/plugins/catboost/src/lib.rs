//! The parser for the native models of CatBoost (`.cbm`): `CBM1`, the size of the core (`SaveSize`: a u32, or `ffffffff` and a u64), the
//! core as a FlatBuffers buffer of `TModelCore`, then the parts that the core's `ModelPartIds` lists. The first, `static_provider_v1`, is
//! the CTR tables: their count and each table as a sized FlatBuffers buffer of `TCtrValueTable`. Format notes:
//! `packages/thirdparty_pparse/docs/formats/FORMAT-catboost.md`; schemas in `tools/bundles/schemas/catboost`.
//!
//! The root is `{format: "catboost", core_offset, core_size, part_ids}` (and `ctr_count` with the CTR tables). Its children are `header`,
//! `core` (opened by `flatbuffers` with the profile `catboost-core`), and with the CTR tables `ctr_tables` `{count}` and a `ctr` `{index}`
//! for each (opened with `catboost-ctr`). The parts after them (text and embedding processing) have no known layout: they are left as
//! the bytes after the node.
#![cfg_attr(target_arch = "wasm32", no_std)]
#![deny(unsafe_code)]

extern crate alloc;

use alloc::vec;
use alloc::vec::Vec;

use pparse_sdk::cbor::Value;
use pparse_sdk::live::State;
use pparse_sdk::msg::*;
use pparse_sdk::pool::*;
use pparse_sdk::walk::*;
use pparse_sdk::{Plugin, Probe, export_plugin};

const MAGIC: &[u8] = b"CBM1";
const CTR: &[u8] = b"static_provider_v1";
const MAX_CTR_TABLES: u64 = 1 << 20;
const MAX_PARTS: u64 = 1 << 10;

const START: u64 = 0;
const TABLE: u64 = 1;
const DONE: u64 = 2;

#[derive(Default, Clone)]
struct St {
    stage: u64,
    at: u64,
    count: u64,
    index: u64,
}

impl State for St {
    fn decode(v: &Value, _: Span) -> Option<St> {
        if *v == Value::Null {
            return Some(St::default());
        }
        let mut r = StateReader::new(v, "v")?;
        Some(St { stage: r.u64()?, at: r.u64()?, count: r.u64()?, index: r.u64()? })
    }
    fn encode(&self, _: &mut Pool) -> PV {
        PV::List(vec![PV::Str("v"), PV::int(self.stage), PV::int(self.at), PV::int(self.count), PV::int(self.index)])
    }
}

/// `SaveSize` at `at`: the size and the bytes it takes.
fn size(f: &File, at: u64) -> Result<(u64, u64), Stop> {
    let n = f.u32(at)?;
    if n != 0xffff_ffff {
        return Ok((n, 4));
    }
    Ok((f.u64(at + 4)?, 12))
}

fn wrong<T>() -> Result<T, Stop> {
    bad("the core does not say which parts follow it")
}

/// The texts of `ModelPartIds` (field 3 of the root table) in the buffer at `(base, length)`.
fn part_ids(f: &File, base: u64, length: u64) -> Result<Vec<Vec<u8>>, Stop> {
    let end = base + length;
    let u32at = |at: u64| -> Result<u64, Stop> { if at.checked_add(4).is_some_and(|e| e <= end) { Ok(f.u32(at)?) } else { wrong() } };
    let root = base + u32at(base)?;
    let back = u32at(root)? as u32 as i32;
    let Some(table) = (root as i64).checked_sub(i64::from(back)).filter(|t| *t >= base as i64) else { return wrong() };
    let table = table as u64;
    if table + 4 > end {
        return wrong();
    }
    let t = f.get(table, 4)?;
    let table_size = u64::from(u16::from_le_bytes([t[0], t[1]]));
    if table_size < 12 || table + table_size > end {
        return Ok(Vec::new());
    }
    let s = f.get(table + 10, 2)?;
    let slot = u64::from(u16::from_le_bytes([s[0], s[1]]));
    if slot == 0 {
        return Ok(Vec::new());
    }
    let field = root + slot;
    let list = field + u32at(field)?;
    let n = u32at(list)?;
    if n > MAX_PARTS {
        return wrong();
    }
    let mut out = Vec::new();
    for i in 0..n {
        let at = list + 4 + 4 * i;
        let text = at + u32at(at)?;
        let len = u32at(text)?;
        if text + 4 + len > end {
            return wrong();
        }
        out.push(f.get(text + 4, len)?.to_vec());
    }
    Ok(out)
}

impl St {
    fn start(&mut self, f: &File, out: &mut Out) -> Result<(), Stop> {
        let head = f.up_to(0, 4)?;
        if !head.starts_with(MAGIC) && !MAGIC.starts_with(head) || head.is_empty() {
            return bad("it does not begin as a CatBoost model");
        }
        let (core, width) = size(f, 4)?;
        let offset = 4 + width;
        if core < 8 {
            return bad("the core is too short to be a FlatBuffers buffer");
        }
        f.has(offset, core)?;
        let ids = part_ids(f, offset, core)?;
        let ctr = ids.first().is_some_and(|p| p == CTR);
        let mut v = vec![("format", PV::Str("catboost")), ("core_offset", PV::int(offset)), ("core_size", PV::int(core))];
        let names = ids.iter().map(|p| out.text(p)).collect();
        v.push(("part_ids", PV::List(names)));
        self.at = offset + core;
        let mut count = None;
        if ctr {
            let (n, width) = size(f, self.at)?;
            if n > MAX_CTR_TABLES {
                return bad("a list is longer than it can be");
            }
            v.push(("ctr_count", PV::int(n)));
            count = Some((n, width));
        }
        out.root(PV::map(v));
        out.add(NodeTarget::SelfNode, "header", Some((0, offset)), PV::map(vec![]));
        let node = out.add(NodeTarget::SelfNode, "core", Some((offset, core)), PV::map(vec![]));
        out.open(node, "flatbuffers", "catboost-core", (offset, core));
        match count {
            Some((n, width)) => {
                out.add(NodeTarget::SelfNode, "ctr_tables", Some((self.at, width)), PV::map(vec![("count", PV::int(n))]));
                self.at += width;
                self.count = n;
                self.stage = TABLE;
            }
            None => self.stage = DONE,
        }
        Ok(())
    }

    fn table(&mut self, f: &File, out: &mut Out) -> Result<(), Stop> {
        if self.index == self.count {
            self.stage = DONE;
            return Ok(());
        }
        let (n, width) = size(f, self.at)?;
        if n < 8 {
            return bad("a table is too short to be a FlatBuffers buffer");
        }
        f.has(self.at + width, n)?;
        let node = out.add(NodeTarget::SelfNode, "ctr", Some((self.at, width + n)), PV::map(vec![("index", PV::int(self.index))]));
        out.open(node, "flatbuffers", "catboost-ctr", (self.at + width, n));
        self.at += width + n;
        self.index += 1;
        Ok(())
    }
}

impl Walk for St {
    const CUT: &'static str = "the file ends before what the model says";

    fn next(&mut self, f: &File, out: &mut Out) -> Result<bool, Stop> {
        let saved = self.clone();
        let done = match self.stage {
            START => self.start(f, out),
            TABLE => self.table(f, out),
            _ => Ok(()),
        };
        if let Err(Stop::Miss(m)) = done {
            *self = saved;
            return Err(Stop::Miss(m));
        }
        done.map(|_| self.stage == DONE)
    }

    fn length(&self, whole: u64) -> u64 {
        if self.stage == DONE { self.at.min(whole) } else { whole }
    }
}

#[derive(Default)]
pub struct CatBoost(Walker<St>);

impl Plugin for CatBoost {
    fn manifest() -> Manifest<'static> {
        Manifest {
            id: "catboost",
            version: "0.1.0",
            kind: Kind::Native,
            abi_version: 1,
            architecture: None,
            roles: vec![Role::Parser],
            identification: Identification {
                extensions: vec![".cbm"],
                magic: vec![(0, MAGIC)],
                rank: Rank::Magic,
                supersedes: vec![],
                load_policy: LoadPolicy::Full,
                claims: vec![],
                container: Some(Container { enumerates: true, random_access: false }),
            },
            profiles: vec![],
            unipath_drivers: vec!["ns+catboost"],
            value_layout_cddl: None,
            runtime_requirements: vec![],
            inputs: 1,
            takes: vec![],
        }
    }

    fn new() -> Self {
        CatBoost::default()
    }

    fn probe(&mut self, _name: &str, input: &Input) -> Probe {
        probe_head(input, 8, |b| Probe::Is(b.starts_with(MAGIC)))
    }

    fn step<'a>(&'a mut self, input: &'a Input<'a>) -> Output<'a> {
        self.0.step(input)
    }
}

export_plugin!(pparse_plugin_v1_catboost, CatBoost);
