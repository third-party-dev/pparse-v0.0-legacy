//! The parser for models that ATC compiles for Huawei's Ascend chips (`.om`): the files with partitions (`IMOD`) and those for cameras (`PICO`).
//! Format notes: `packages/thirdparty_pparse/docs/formats/FORMAT-om.md`.
//!
//! The root is `{form: "IMOD", ...}` with the fields of the header. Each `partition` is `{name, type}`: `MODEL_DEF` is opened with the profile `om-model`, `TASK_INFO` with `om-tasks`, or `om-graph` in the older files. `TBE_KERNELS` has a `kernel`
//! `{name}` for each program, `DEVICE_CONFIG` a `device`, and `MODEL_INOUT_INFO` `tensor`s in `inputs` and `outputs`. An encrypted file has only the places of its partitions.
//!
//! The root of the others is `{form: "PICO", ...}`, with `parameters`, `model` and `tfm`; `model` has a tree of `item`s `{tag, value}`.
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

const HEADER: u64 = 256;
const NEW: u64 = 0x2000_0000;
const KERNEL: u64 = 0x5D77_6EFD;
/// What one record of a partition may be, but for the content of a kernel.
const LONGEST: u64 = 1 << 20;
const NAMES: [(u64, &str); 18] = [
    (0, "MODEL_DEF"), (1, "WEIGHTS_DATA"), (2, "TASK_INFO"), (3, "TBE_KERNELS"), (4, "CUST_AICPU_KERNELS"), (5, "DEVICE_CONFIG"), (6, "FLOW_MODEL"), (7, "FLOW_SUBMODEL"), (8, "MODEL_INOUT_INFO"), (9, "STATIC_TASK_DESC"),
    (10, "DYNAMIC_TASK_DESC"), (11, "TASK_PARAM"), (12, "TILING_DATA"), (20, "PRE_MODEL_DESC"), (21, "PRE_MODEL_SQE"), (22, "PRE_KERNEL_ARGS"), (23, "PRE_MODEL_DESC_EXTEND"), (24, "BUNDLE_MODEL_INFO"),
];
/// Items that hold others: in the list, in one of these, and in one of those.
const NESTED: [&[u16]; 2] = [&[0x0040, 0x0111], &[0x0050, 0x0060]];

#[derive(Default)]
struct St {
    /// 0 at the start, 1 for partitions, 2 for the items of a camera model.
    stage: u64,
    /// Where the table is, how wide its numbers are, and how many entries it has.
    table: u64,
    width: u64,
    count: u64,
    /// Partitions that are done.
    index: u64,
    version: u64,
    /// Is it encrypted?
    locked: u64,
    /// Where the next record of the open partition is, and where that ends; 0 for none.
    at: u64,
    end: u64,
    /// The node that this output has added for it.
    here: Option<NodeTarget>,
}

impl State for St {
    fn decode(v: &Value, _: Span) -> Option<St> {
        if *v == Value::Null {
            return Some(St::default());
        }
        let mut r = StateReader::new(v, "o")?;
        Some(St { stage: r.u64()?, table: r.u64()?, width: r.u64()?, count: r.u64()?, index: r.u64()?, version: r.u64()?, locked: r.u64()?, at: r.u64()?, end: r.u64()?, here: None })
    }
    fn encode(&self, _: &mut Pool) -> PV {
        PV::List(vec![PV::Str("o"), PV::int(self.stage), PV::int(self.table), PV::int(self.width), PV::int(self.count), PV::int(self.index), PV::int(self.version), PV::int(self.locked), PV::int(self.at), PV::int(self.end)])
    }
}

/// The text before a zero.
fn short(b: &[u8]) -> &[u8] {
    &b[..b.iter().position(|c| *c == 0).unwrap_or(b.len())]
}

fn number(b: &[u8]) -> u64 {
    b.iter().rev().fold(0, |n, x| n << 8 | u64::from(*x))
}

/// The entries `(type, offset, size)` of a table whose numbers have `width` bytes.
fn entries(b: &[u8], width: usize, count: usize) -> Option<Vec<[u64; 3]>> {
    let b = b.get(width..width + 3 * width * count)?;
    Some(b.chunks_exact(3 * width).map(|r| [number(&r[..width]), number(&r[width..2 * width]), number(&r[2 * width..])]).collect())
}

/// How wide the numbers in the table are: nothing says it. The partitions of the right width fill the file (`room` bytes from the table on), or at least fit in it and do not contradict each other. In a file that is cut
/// short they have to follow each other without a gap.
fn width(b: &[u8], count: usize, room: u64) -> Option<usize> {
    let fits = |width: usize, room: Option<u64>| -> Option<bool> {
        let v = entries(b, width, count)?;
        let known = |i: usize| v[i][0] < 32 && v[..i].iter().all(|e| e[0] != v[i][0]);
        if !(0..count).all(known) || !v.iter().any(|e| e[0] == 0 && e[2] > 0) {
            return None;
        }
        let left = match room {
            Some(r) => Some(r.checked_sub((width + 3 * width * count) as u64)?),
            None => None,
        };
        let mut ends: Vec<(u64, u64)> = Vec::new();
        for e in &v {
            ends.push((e[1], e[1].checked_add(e[2]).filter(|e| left.is_none_or(|l| *e <= l))?));
        }
        ends.sort_unstable();
        Some(ends[0].0 == 0 && ends.windows(2).all(|w| w[0].1 == w[1].0) && left.is_none_or(|l| ends[count - 1].1 == l))
    };
    let both = |room| [8, 4].map(|w| (w, fits(w, room)));
    let whole = both(Some(room));
    let exact = |t: &[(usize, Option<bool>); 2]| t.iter().find(|x| x.1 == Some(true)).map(|x| x.0);
    exact(&whole).or(whole.iter().find(|x| x.1.is_some()).map(|x| x.0)).or_else(|| exact(&both(None)))
}

fn head(f: &File, out: &mut Out) -> Result<(PV, u64, bool), Stop> {
    let b = f.around(0, HEADER)?;
    let n = |at: usize, size: usize| PV::int(number(&b[at..at + size]));
    let version = number(&b[8..12]);
    let some = |out: &mut Out, at: usize, size: usize| {
        let b = &b[at..at + size];
        if b.iter().all(|c| *c == 0) { PV::Null } else { out.cx.pool.bytes(b) }
    };
    let new = version >= NEW;
    let at = if new { 0xA0 } else { 0x9C };
    let mut v = vec![("form", PV::Str("IMOD")), ("headsize", n(4, 4)), ("version", PV::int(version)), ("checksum", some(out, 12, 64)), ("length", n(0x4C, 4)), ("is_encrypt", n(0x50, 1)), ("is_checksum", n(0x51, 1))];
    v.extend([("modeltype", n(0x52, 1)), ("genmode", n(0x53, 1)), ("model_name", out.text(short(&b[0x54..0x74]))), ("ops", n(0x74, 4)), ("userdefineinfo", some(out, 0x78, 32)), ("om_ir_version", n(0x98, 4))]);
    v.extend([("platform_version", out.text(short(&b[at..at + 20]))), ("platform_type", n(at + 20, 1))]);
    if new {
        v.extend([("model_num", n(0x9C, 4)), ("model_length", n(0xB8, 8)), ("need_check_os_cpu_info", n(0xC0, 1)), ("is_unknow_model", n(0xC1, 1))]);
    }
    Ok((PV::map(v), version, b[0x50] != 0))
}

/// The descriptions of inputs or outputs.
fn tensors(b: &[u8], out: &mut Out, parent: NodeTarget, at: u64) -> bool {
    let Some(count) = b.get(..4).map(number) else { return false };
    let mut i = 4;
    for _ in 0..count {
        let Some(h) = b.get(i..i + 32) else { return false };
        let n = |i: usize| number(&h[4 * i..4 * i + 4]);
        let sizes = [n(4), n(5), n(6), n(7)];
        let size = 32 + sizes.iter().sum::<u64>();
        if sizes[1] % 8 + sizes[2] % 8 != 0 || size > (b.len() - i) as u64 {
            return false;
        }
        let (dims, more) = (i + 32 + sizes[0] as usize, sizes[1] as usize);
        let shape = |b: &[u8]| PV::List(b.chunks_exact(8).map(|d| PV::Int((number(d) as i64).into())).collect());
        let v = vec![
            ("name", out.text(&b[i + 32..dims])), ("size", PV::int(number(&h[..8]))), ("format", PV::int(n(2))), ("dtype", PV::int(n(3))), ("shape", shape(&b[dims..dims + more])),
            ("shape_v2", shape(&b[dims + more..dims + more + sizes[2] as usize])),
        ];
        out.add(parent, "tensor", Some((at + i as u64, size)), PV::map(v));
        i += size as usize;
    }
    i == b.len()
}

/// The next item of a list: its tag, its number or the place of its bytes, and where it ends.
fn item(b: &[u8], at: usize) -> Option<(u16, Result<i64, (usize, usize)>, usize)> {
    let tag = u16::from_le_bytes([*b.get(at)?, *b.get(at + 1)?]);
    let kind = tag >> 13;
    if !(1..=6).contains(&kind) {
        return None;
    }
    let size = [1, 2, 4][(kind as usize - 1) % 3];
    let start = at + 2 + size;
    let n = number(b.get(at + 2..start)?);
    let n = if size == 1 { i64::from(n as u8 as i8) } else { n as i64 };
    if kind < 4 {
        return Some((tag, Ok(n), start));
    }
    let end = start.checked_add(usize::try_from(n).ok()?)?;
    (end <= b.len()).then_some((tag, Err((start, end)), end))
}

/// An item with all that is in it.
fn show(b: &[u8], base: u64, at: usize, parent: NodeTarget, depth: usize, out: &mut Out) -> Option<usize> {
    let (tag, what, end) = item(b, at)?;
    let nested = NESTED.get(depth).is_some_and(|t| t.contains(&(tag & 0x1FFF)));
    let value = match what {
        Ok(n) => PV::Int(n.into()),
        Err(_) if nested => PV::Null,
        Err((from, to)) if to - from > 1024 => PV::Span(out.place(base + from as u64, (to - from) as u64)),
        Err((from, to)) => out.cx.pool.bytes(&b[from..to]),
    };
    let node = out.add(parent, "item", Some((base + at as u64, (end - at) as u64)), PV::map(vec![("tag", PV::int(tag.into())), ("value", value)]));
    if let (true, Err((from, to))) = (nested, what) {
        let mut i = from;
        while let Some(next) = show(&b[..to], base, i, node, depth + 1, out) {
            i = next;
        }
        if i < to {
            out.error(node, ErrorCode::Malformed, "the items in it do not end where it does");
        }
    }
    Some(end)
}

impl St {
    fn start(&mut self, f: &File, out: &mut Out) -> Result<bool, Stop> {
        let magic = f.around(0, 4)?;
        if magic == b"PICO" {
            return self.camera(f, out);
        }
        if magic != b"IMOD" {
            return bad("it does not begin as a model for Ascend");
        }
        let (root, version, locked) = head(f, out)?;
        let table = f.number(4, 4, false)?;
        if table < HEADER {
            return bad("the header says that it is shorter than it is");
        }
        let count = f.number(table, 4, false)?;
        if count == 0 || count > 32 {
            return bad("a file has between 1 and 32 partitions");
        }
        let room = f.end() - table;
        let b = f.around(table, room.min(8 + 24 * count))?;
        let Some(width) = width(b, count as usize, room) else {
            if (b.len() as u64) < 8 + 24 * count {
                return Err(Miss::Cut.into());
            }
            return bad("the table of the partitions does not fit the file");
        };
        out.root(root);
        if locked {
            out.error(NodeTarget::SelfNode, ErrorCode::Unsupported, "the model is encrypted");
        }
        (self.stage, self.table, self.width, self.count, self.version, self.locked) = (1, table, width as u64, count, version, locked.into());
        Ok(false)
    }

    fn camera(&mut self, f: &File, out: &mut Out) -> Result<bool, Stop> {
        let b = f.around(0, 32)?;
        let n = |i: usize| number(&b[4 * i..4 * i + 4]);
        let (size, from, tfm) = (n(2), n(4) + n(3), n(6));
        if n(4) < 32 || from > tfm || tfm + n(7) > size {
            return bad("the parts that the header names do not fit together");
        }
        let v = ["size", "param_size", "param_offset", "tmp_bufsize", "tfm_offset", "tfm_size"].iter().enumerate().map(|(i, k)| (*k, PV::int(n(i + 2))));
        let mut root = vec![("form", PV::Str("PICO"))];
        root.extend(v);
        out.root(PV::map(root));
        let parts = [("parameters", n(4), n(3)), ("tfm", tfm, n(7)), ("model", from, tfm - from)];
        for (name, at, size) in parts {
            f.has(at, size)?;
            self.here = Some(out.add(NodeTarget::SelfNode, name, Some((at, size)), PV::map(vec![("name", PV::Str(name))])));
        }
        (self.stage, self.at, self.end) = (2, from, tfm);
        Ok(false)
    }

    /// The next one of the partitions; its records follow.
    fn partition(&mut self, f: &File, out: &mut Out) -> Result<(), Stop> {
        let w = self.width;
        let row = self.table + w + 3 * w * self.index;
        let (kind, offset, size) = (f.number(row, w, false)?, f.number(row + w, w, false)?, f.number(row + 2 * w, w, false)?);
        let at = offset.checked_add(self.table + w + 3 * w * self.count).ok_or(Miss::Cut)?;
        let name = match NAMES.iter().find(|n| n.0 == kind) {
            Some(n) => PV::Str(n.1),
            None => out.text(&[&b"TYPE_"[..], &digits(kind)].concat()),
        };
        f.has(at, size)?;
        let node = out.add(NodeTarget::SelfNode, "partition", Some((at, size)), PV::map(vec![("name", name), ("type", PV::int(kind))]));
        if self.locked == 0 && size > 0 {
            match kind {
                0 => out.open(node, "protobuf", "om-model", (at, size)),
                2 => out.open(node, "protobuf", if self.version >= NEW { "om-tasks" } else { "om-graph" }, (at, size)),
                3 | 5 | 8 => (self.at, self.end, self.here) = (at + if kind == 5 { 4 } else { 0 }, at + size, Some(node)),
                _ => {}
            }
        }
        self.index += u64::from(self.at == 0);
        Ok(())
    }

    /// The next record of a partition.
    fn record(&mut self, f: &File, out: &mut Out) -> Result<(), Stop> {
        let w = self.width;
        let kind = f.number(self.table + w + 3 * w * self.index, w, false)?;
        if self.at >= self.end {
            (self.at, self.here) = (0, None);
            self.index += 1;
            return Ok(());
        }
        let node = match self.here {
            Some(n) => n,
            None => out.child(NodeTarget::SelfNode, self.index),
        };
        self.here = Some(node);
        let (at, left) = (self.at, self.end - self.at);
        let next = match kind {
            3 => {
                let h = if left >= 12 { f.around(at, 12)? } else { &[] };
                let (name, size) = if h.is_empty() || number(&h[..4]) != KERNEL { (left, 0) } else { (number(&h[4..8]), number(&h[8..])) };
                if name > 4096 || 12 + name + size > left {
                    None
                } else {
                    let v = vec![("name", out.text(f.around(at + 12, name)?))];
                    out.add(node, "kernel", Some((at + 12 + name, size)), PV::map(v));
                    Some(12 + name + size)
                }
            }
            5 => {
                let n = if left >= 8 { f.number(at, 4, false)? } else { left };
                if n > LONGEST || n + 8 > left {
                    None
                } else {
                    let v = vec![("name", out.text(f.around(at + 4, n)?)), ("device", PV::int(f.number(at + 4 + n, 4, false)?))];
                    out.add(node, "device", Some((at, 8 + n)), PV::map(v));
                    Some(8 + n)
                }
            }
            _ => {
                let (what, n) = if left >= 8 { (f.number(at, 4, false)?, f.number(at + 4, 4, false)?) } else { (0, left) };
                if n > LONGEST || n + 8 > left {
                    None
                } else {
                    let b = f.around(at + 8, n)?;
                    let v = match what {
                        0 => PV::map(vec![("name", PV::Str("inputs"))]),
                        1 => PV::map(vec![("name", PV::Str("outputs"))]),
                        _ => PV::map(vec![("type", PV::int(what))]),
                    };
                    let list = out.add(node, "record", Some((at, 8 + n)), v);
                    if what < 2 && !tensors(b, out, list, at + 8) {
                        out.error(list, ErrorCode::Malformed, "the descriptions of the tensors are damaged");
                    }
                    Some(8 + n)
                }
            }
        };
        match next {
            Some(n) => self.at += n,
            None => {
                out.error(node, ErrorCode::Malformed, "its records do not end where it does");
                self.at = self.end;
            }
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
        match self.stage {
            0 => return self.start(f, out),
            1 if self.at > 0 => self.record(f, out)?,
            1 if self.index == self.count => return Ok(true),
            1 => self.partition(f, out)?,
            _ => {
                let left = self.end - self.at;
                if left == 0 {
                    return Ok(true);
                }
                let head = f.around(self.at, left.min(6))?;
                // Bytes that say how long they are.
                let size = match u16::from_le_bytes([head[0], *head.get(1).unwrap_or(&0)]) >> 13 {
                    k @ 4..=6 if head.len() == 6 => 2 + [1, 2, 4][k as usize - 4] + number(&head[2..2 + [1, 2, 4][k as usize - 4]]),
                    _ => 6,
                };
                if size > LONGEST + 8 && size <= left {
                    return unsupported("an item is too long");
                }
                let b = f.around(self.at, size.min(left))?;
                let node = match self.here {
                    Some(n) => n,
                    None => out.child(NodeTarget::SelfNode, 2),
                };
                self.here = Some(node);
                let Some(end) = show(b, self.at, 0, node, 0, out) else {
                    // Zeros to the next part.
                    if left >= 16 || head.iter().any(|c| *c != 0) {
                        out.error(node, ErrorCode::Malformed, "the items end before it does");
                    }
                    return Ok(true);
                };
                self.at += end as u64;
            }
        }
        Ok(false)
    }
}

fn look(b: &[u8], size: u64) -> bool {
    let word = |at: usize| b.get(at..at + 4).map_or(u64::MAX, number);
    if b.starts_with(b"PICO") {
        let (all, from) = (word(8), word(16));
        return all >= 32 && from >= 32 && from + word(12) <= all;
    }
    b.starts_with(b"IMOD") && (HEADER..=size).contains(&word(4)) && (word(4) + 4 > b.len() as u64 || (1..=32).contains(&word(word(4) as usize)))
}

#[derive(Default)]
pub struct Om(Walker<St>);

impl Plugin for Om {
    fn manifest() -> Manifest<'static> {
        Manifest {
            id: "om",
            version: "0.1.0",
            kind: Kind::Native,
            abi_version: 1,
            architecture: None,
            roles: vec![Role::Parser],
            identification: Identification {
                extensions: vec![".om"],
                magic: vec![(0, b"IMOD"), (0, b"PICO")],
                rank: Rank::Structure,
                supersedes: vec![],
                load_policy: LoadPolicy::Full,
                claims: vec![],
                container: Some(Container { enumerates: true, random_access: false }),
            },
            profiles: vec![],
            unipath_drivers: vec!["ns+om"],
            value_layout_cddl: None,
            runtime_requirements: vec![],
            inputs: 1,
            takes: vec![],
        }
    }

    fn new() -> Self {
        Om::default()
    }

    fn probe(&mut self, _name: &str, input: &Input) -> Probe {
        probe_head(input, 1024, |b| Probe::Is(look(b, input.span.length)))
    }

    fn step<'a>(&'a mut self, input: &'a Input<'a>) -> Output<'a> {
        self.0.step(input)
    }
}

export_plugin!(pparse_plugin_v1_om, Om);
