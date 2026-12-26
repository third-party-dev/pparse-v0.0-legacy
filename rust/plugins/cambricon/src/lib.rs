//! The parser for Cambricon's offline models (`.cambricon`), which CNRT loads: compiled code for one accelerator. Format notes: `packages/thirdparty_pparse/docs/formats/FORMAT-cambricon.md`.
//!
//! Two layouts share only the name. The binary one (`\x7fMEF`) has the root `{variant: "binary", version, version_known, version_field, function_count, name, level, builds, table, end}` and a `function` `{index, kind, name,
//! cache_mode, field_4}` for each row of its table. A function that is a graph has its `kernel`s `{name, sections, header_length, core_version, parallelism, core_limit, inst_data_split}`, then an `input` and an `output` for each tensor it
//! describes, `{dims, name, id, data_type, dim_order, quantize_position, quantize_scale}`; one that is a single kernel has only that. The code of a kernel is not decoded.
//!
//! The older text one (`cambricon_offlineV1...`) has the root `{variant: "text", version, table, end}`, the `blob`s `input` and `output` `{name, dims, address, device_bytes}`, and a `segment` `{index, kind, address}` for each piece of
//! data or code. Nothing points at its table: it is where two lists of addresses run on, each rounded up to 256.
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

const TEXT_MAGIC: &[u8] = b"cambricon_offline";
const BINARY_MAGIC: &[u8] = b"\x7fMEF";
const TEXT_BLOBS: u64 = 0x95;
const TABLE_LIMIT: u64 = 1 << 16;
const ALIGNMENT: u64 = 256;
const HEADER: u64 = 0x400;
const EXTENSION: u64 = 0x24;
/// The versions CNRT 4.10 loads (century, year, month, day). The first two have no extension.
const VERSIONS: [[u8; 4]; 11] = [[20, 18, 5, 31], [20, 19, 1, 10], [20, 19, 2, 25], [20, 19, 3, 14], [20, 19, 5, 29], [20, 19, 8, 29], [20, 19, 10, 30], [20, 19, 11, 23], [20, 19, 11, 30], [20, 20, 3, 23], [20, 20, 3, 30]];
const GRAPH_LEVEL: u64 = 11;
const GRAPH_TAGS: (&[u8], &[u8]) = (b"wfcs", b"CDHB");
const KERNEL_TAGS: (&[u8], &[u8]) = (b"hdxf", b"ZLYF");
const KERNEL_HEADER: u64 = 2;
const KERNEL_HEADER_SIZE: u64 = 0x38;
const TENSOR_MAGIC: u64 = 0x1426_0609;
const MAX_FUNCTIONS: u64 = 4096;
const MAX_COUNT: u64 = 4096;
const MAX_RANK: u64 = 16;

fn data_type(n: i64) -> PV {
    let name = match n {
        0x12 => "float16",
        0x13 => "float32",
        0x14 => "float64",
        0x20 => "int4",
        0x21 => "int8",
        0x22 => "int16",
        0x23 => "int32",
        0x24 => "int64",
        0x31 => "uint8",
        0x32 => "uint16",
        0x33 => "uint32",
        0x41 => "fix8",
        0x51 => "quant8",
        0x61 => "bool",
        _ => return PV::Int(n.into()),
    };
    PV::Str(name)
}

fn dim_order(n: i64) -> PV {
    let name = match n {
        0x0123 => "NCHW",
        0x0231 => "NHWC",
        0x2310 => "HWCN",
        0x401 => "TNC",
        0x041 => "NTC",
        0x01523 => "NCDHW",
        0x05231 => "NDHWC",
        0x52310 => "DHWCN",
        _ => return PV::Int(n.into()),
    };
    PV::Str(name)
}

fn le(b: &[u8]) -> u64 {
    b.iter().rev().fold(0, |n, x| n << 8 | u64::from(*x))
}

fn table_offset(version: &[u8]) -> u64 {
    if VERSIONS[..2].iter().any(|v| v == version) { HEADER } else { HEADER + EXTENSION }
}

/// Reads one after the other.
struct R<'a, 'r> {
    f: &'a File<'r>,
    at: u64,
}

impl R<'_, '_> {
    fn take(&mut self, n: u64) -> Result<&[u8], Stop> {
        let b = self.f.around(self.at, n)?;
        self.at += n;
        Ok(b)
    }
    fn uint(&mut self, n: u64) -> Result<u64, Stop> {
        Ok(le(self.take(n)?))
    }
    fn int(&mut self) -> Result<i64, Stop> {
        Ok(i64::from(self.uint(4)? as u32 as i32))
    }
    /// An i32 that has to be between 0 and `most`.
    fn small(&mut self, most: u64, message: &'static str) -> Result<u64, Stop> {
        let n = self.int()?;
        if n < 0 || n as u64 > most {
            return bad(message);
        }
        Ok(n as u64)
    }
}

#[derive(Default)]
struct St {
    /// 0 at the start, 1 for the functions of the binary layout.
    stage: u64,
    count: u64,
    table: u64,
    /// 1 if the file has a model level, and the level.
    levelled: u64,
    level: u64,
    index: u64,
}

impl State for St {
    fn decode(v: &Value, _: Span) -> Option<St> {
        if *v == Value::Null {
            return Some(St::default());
        }
        let mut r = StateReader::new(v, "c")?;
        Some(St { stage: r.u64()?, count: r.u64()?, table: r.u64()?, levelled: r.u64()?, level: r.u64()?, index: r.u64()? })
    }
    fn encode(&self, _: &mut Pool) -> PV {
        PV::List(vec![PV::Str("c"), PV::int(self.stage), PV::int(self.count), PV::int(self.table), PV::int(self.levelled), PV::int(self.level), PV::int(self.index)])
    }
}

/// `(table, data offset, [(address, bytes, code?)])` of the text layout.
fn find_segments(head: &[u8]) -> Option<(usize, usize, Vec<(u64, u64, bool)>)> {
    let n = head.len();
    let q = |at: usize| le(&head[at..at + 8]);
    let start = (TEXT_BLOBS + 76) as usize;
    for at in start..n.saturating_sub(24) {
        let count = q(at);
        if !(2..=TABLE_LIMIT / 16).contains(&count) {
            continue;
        }
        let mut rows: Vec<(u64, u64, bool)> = Vec::new();
        let (mut place, mut total) = (at, count as usize);
        let mut done = false;
        for code in [false, true] {
            if place + 8 + 16 * total > n {
                break;
            }
            let mut whole = true;
            for i in 0..total {
                let (address, size) = (q(place + 8 + 16 * i), q(place + 16 + 16 * i));
                let next = rows.last().map(|r| (r.0 + r.1).div_ceil(ALIGNMENT) * ALIGNMENT);
                if size == 0 || next.is_some_and(|x| address != x) {
                    whole = false;
                    break;
                }
                rows.push((address, size, code));
            }
            if !whole {
                break;
            }
            place += 8 + 16 * total;
            if code {
                done = true;
                break;
            }
            if place + 8 > n {
                break;
            }
            total = q(place) as usize;
            if !(1..=(TABLE_LIMIT / 16) as usize).contains(&total) {
                break;
            }
        }
        if done {
            return Some((at, place, rows));
        }
    }
    None
}

impl St {
    fn text(&mut self, f: &File, out: &mut Out) -> Result<bool, Stop> {
        let raw = f.around(0, TEXT_BLOBS + 4 + 72)?.to_vec();
        let mut blobs = Vec::new();
        for (i, name) in ["input", "output"].iter().enumerate() {
            let at = (TEXT_BLOBS + 4 + 36 * i as u64) as usize;
            let w = |k: usize| le(&raw[at + 4 * k..at + 4 * k + 4]);
            let (begin, end) = (le(&raw[at + 20..at + 28]), le(&raw[at + 28..at + 36]));
            if w(0) != 1 || end <= begin {
                return bad("there is no description of the input or of the output");
            }
            blobs.push((*name, [w(1), w(2), w(3), w(4)], begin, end - begin, at as u64));
        }
        let head = f.up_to(0, TABLE_LIMIT)?;
        let Some((table, data, rows)) = find_segments(head) else {
            if (head.len() as u64) < TABLE_LIMIT {
                return Err(Stop::Miss(Miss::Cut));
            }
            return bad("there is no table of the segments");
        };
        let end = rows.iter().fold(data as u64, |n, r| n.saturating_add(r.1));
        f.has(0, end)?;
        let version = &raw[..TEXT_BLOBS as usize];
        let version = &version[..version.iter().position(|c| *c == 0).unwrap_or(version.len())];
        let v = vec![("variant", PV::Str("text")), ("version", out.text(version)), ("table", PV::int(table as u64)), ("end", PV::int(end))];
        out.root(PV::map(v));
        for (name, dims, address, bytes, at) in blobs {
            let value = PV::map(vec![("name", PV::Str(name)), ("dims", PV::List(dims.iter().map(|d| PV::int(*d)).collect())), ("address", PV::int(address)), ("device_bytes", PV::int(bytes))]);
            out.add(NodeTarget::SelfNode, "blob", Some((at, 36)), value);
        }
        let mut at = data as u64;
        for (i, (address, size, code)) in rows.iter().enumerate() {
            let value = PV::map(vec![("index", PV::int(i as u64)), ("kind", PV::Str(if *code { "code" } else { "data" })), ("address", PV::int(*address))]);
            out.add(NodeTarget::SelfNode, "segment", Some((at, *size)), value);
            at += size;
        }
        Ok(true)
    }

    fn binary(&mut self, f: &File, out: &mut Out) -> Result<bool, Stop> {
        let head = f.around(0, 16)?.to_vec();
        let version = &head[4..8];
        let (count, length) = (le(&head[8..12]) as u32 as i32, le(&head[12..16]) as u32 as i32);
        if !(1..=MAX_FUNCTIONS as i32).contains(&count) {
            return bad("the number of functions is not right");
        }
        if !(0..=(HEADER - 16) as i32).contains(&length) {
            return bad("the name of the model is too long");
        }
        let count = count as u64;
        let name = f.around(16, length as u64)?.to_vec();
        let table = table_offset(version);
        let mut r = R { f, at: HEADER };
        let (mut level, mut builds) = (None, PV::Null);
        if table > HEADER {
            level = Some(r.int()?);
            let mut list = Vec::new();
            for _ in 0..2 {
                let number = r.uint(4)?;
                let commit = r.take(8)?.to_vec();
                let flags = r.uint(4)?;
                let commit = &commit[..commit.iter().position(|c| *c == 0).unwrap_or(8)];
                list.push(PV::map(vec![("number", PV::int(number)), ("commit", out.text(commit)), ("flags", PV::int(flags))]));
            }
            builds = PV::List(list);
        }
        let rows = f.around(table, 16 * count)?.to_vec();
        let mut end = table + 16 * count;
        for row in rows.chunks_exact(16) {
            let (offset, size) = (le(&row[..8]), le(&row[8..]));
            if offset < end || size < 16 {
                return bad("a function overlaps the table or the function before it");
            }
            end = offset.saturating_add(size);
        }
        f.has(0, end)?;
        let known = VERSIONS.iter().any(|v| v == version);
        let mut date = digits(u64::from(version[0]));
        for (i, part) in version[1..].iter().enumerate() {
            if i > 0 {
                date.push(b'-');
            }
            if *part < 10 {
                date.push(b'0');
            }
            date.extend(digits(u64::from(*part)));
        }
        let v = vec![
            ("variant", PV::Str("binary")),
            ("version", out.text(&date)),
            ("version_known", PV::Bool(known)),
            ("version_field", PV::int(le(version))),
            ("function_count", PV::int(count)),
            ("name", out.text(&name)),
            ("level", level.map_or(PV::Null, |l| PV::Int(l.into()))),
            ("builds", builds),
            ("table", PV::int(table)),
            ("end", PV::int(end)),
        ];
        out.root(PV::map(v));
        (self.stage, self.count, self.table) = (1, count, table);
        (self.levelled, self.level) = (u64::from(level.is_some()), level.unwrap_or(0) as u64);
        Ok(false)
    }

    fn function(&mut self, f: &File, out: &mut Out) -> Result<bool, Stop> {
        if self.index == self.count {
            return Ok(true);
        }
        let row = f.around(self.table + 16 * self.index, 16)?;
        let (offset, size) = (le(&row[..8]), le(&row[8..]));
        let tags = (f.around(offset, 4)?.to_vec(), f.around(offset + size - 4, 4)?.to_vec());
        let graph = (tags.0.as_slice(), tags.1.as_slice()) == GRAPH_TAGS;
        if !graph && (tags.0.as_slice(), tags.1.as_slice()) != KERNEL_TAGS {
            return bad("a function is marked neither as a graph nor as a kernel");
        }
        if self.levelled == 1 && graph != (self.level as i64 > GRAPH_LEVEL as i64) {
            return bad("the model level and the kind of a function do not agree");
        }
        let mut r = R { f, at: offset };
        // What is read is first gathered: a record that waits for bytes adds nothing.
        let mut kernels = Vec::new();
        let mut tensors = Vec::new();
        let mut v = vec![("index", PV::int(self.index)), ("kind", PV::Str(if graph { "graph" } else { "kernel" }))];
        if graph {
            r.take(4)?;
            let field = r.uint(4)?;
            if r.uint(8)? != size {
                return bad("a graph does not have the size that the table says");
            }
            for _ in 0..r.small(MAX_COUNT, "the number of kernels is not right")? {
                let n = r.uint(8)?;
                kernels.push(kernel(&mut r, n)?);
            }
            for kind in ["input", "output"] {
                for _ in 0..r.small(MAX_COUNT, "the number of tensors is not right")? {
                    tensors.push((kind, tensor(&mut r)?));
                }
            }
            let n = r.small(MAX_COUNT, "the name of a function is too long")?;
            let name = r.take(n)?.to_vec();
            let cache = r.uint(1)?;
            r.take(4)?;
            v.extend([("name", out.text(&name)), ("cache_mode", PV::int(cache)), ("field_4", PV::int(field))]);
        } else {
            kernels.push(kernel(&mut r, size)?);
            v.push(("name", PV::Str("")));
        }
        if r.at != offset + size {
            return bad("a function does not end where the table says");
        }
        let node = out.add(NodeTarget::SelfNode, "function", Some((offset, size)), PV::map(v));
        for k in kernels {
            let value = PV::map(vec![
                ("name", out.text(&k.name)),
                ("sections", PV::int(k.sections)),
                ("header_length", PV::int(k.header)),
                ("core_version", k.core.map_or(PV::Null, |n| PV::Int(n.into()))),
                ("parallelism", k.parallelism.map_or(PV::Null, |n| PV::Int(n.into()))),
                ("core_limit", k.limit.map_or(PV::Null, PV::int)),
                ("inst_data_split", k.split.map_or(PV::Null, PV::Bool)),
            ]);
            out.add(node, "kernel", Some((k.at, k.size)), value);
        }
        for (kind, t) in tensors {
            let scale = f32::from_bits(t.scale as u32);
            let value = PV::map(vec![
                ("dims", PV::List(t.dims.iter().map(|d| PV::Int((*d).into())).collect())),
                ("name", out.text(&t.name)),
                ("id", PV::Int(t.id.into())),
                ("data_type", data_type(t.kind)),
                ("dim_order", dim_order(t.order)),
                ("quantize_position", PV::Int(t.position.into())),
                ("quantize_scale", if scale.is_finite() { PV::Float32(t.scale as u32) } else { PV::Null }),
            ]);
            out.add(node, kind, Some((t.at, t.size)), value);
        }
        self.index += 1;
        Ok(false)
    }
}

struct Kernel {
    at: u64,
    size: u64,
    sections: u64,
    header: u64,
    name: Vec<u8>,
    core: Option<i64>,
    parallelism: Option<i64>,
    limit: Option<u64>,
    split: Option<bool>,
}

/// `hdxf`, the last section id, the size, sections, `ZLYF`. Only section 2, the header, is read.
fn kernel(r: &mut R, size: u64) -> Result<Kernel, Stop> {
    let at = r.at;
    if size < 24 || at.checked_add(size).is_none() || r.f.around(at, 4)? != KERNEL_TAGS.0 || r.f.around(at + size - 4, 4)? != KERNEL_TAGS.1 {
        return bad("there is no kernel of the size that is given");
    }
    r.take(4)?;
    let sections = r.uint(4)?;
    if r.uint(8)? != size {
        return bad("a kernel does not have the size that is given");
    }
    let mut k = Kernel { at, size, sections, header: 0, name: Vec::new(), core: None, parallelism: None, limit: None, split: None };
    let (section, ident) = (r.f.number(r.at, 4, false)?, r.f.number(r.at + 4, 4, false)?);
    if ident == KERNEL_HEADER {
        if section < KERNEL_HEADER_SIZE || section > size - 28 {
            return bad("the header of a kernel is not of a size it can have");
        }
        r.take(16)?;
        let core = r.int()?;
        let parallelism = r.int()?;
        let length = r.int()?;
        r.take(12)?;
        let limit = r.uint(8)?;
        let split = r.uint(8)?;
        r.take(section - KERNEL_HEADER_SIZE)?;
        if !(0..=MAX_COUNT as i64).contains(&length) {
            return bad("the name of a kernel is too long");
        }
        let length = length as u64;
        k.name = r.take(length)?.to_vec();
        r.take((length + 4) / 4 * 4 - length)?;
        (k.core, k.parallelism, k.limit, k.split) = (Some(core), Some(parallelism), Some(limit), Some(split != 0));
    }
    k.header = r.at - at;
    if r.at > at + size - 4 {
        return bad("the header of a kernel goes past the kernel");
    }
    r.at = at + size;
    Ok(k)
}

struct Tensor {
    at: u64,
    size: u64,
    dims: Vec<i64>,
    name: Vec<u8>,
    id: i64,
    kind: i64,
    order: i64,
    position: i64,
    scale: u64,
}

fn tensor(r: &mut R) -> Result<Tensor, Stop> {
    let at = r.at;
    let size = r.uint(8)?;
    let mark = r.uint(4)?;
    let rank = r.int()?;
    if mark != TENSOR_MAGIC || !(0..=MAX_RANK as i64).contains(&rank) || size < 40 + 4 * rank as u64 {
        return bad("there is no description of a tensor where one should be");
    }
    let mut dims = Vec::new();
    for _ in 0..rank {
        dims.push(r.int()?);
    }
    let n = r.small(MAX_COUNT, "the name of a tensor is too long")?;
    let name = r.take(n)?.to_vec();
    let (id, kind, order, position) = (r.int()?, r.int()?, r.int()?, r.int()?);
    let scale = r.uint(4)?;
    if r.at != at + size {
        return bad("the description of a tensor does not end where its size says");
    }
    Ok(Tensor { at, size, dims, name, id, kind, order, position, scale })
}

impl Walk for St {
    const CUT: &'static str = "the file ends before what the model says";

    fn next(&mut self, f: &File, out: &mut Out) -> Result<bool, Stop> {
        if self.stage == 1 {
            return self.function(f, out);
        }
        let head = f.up_to(0, TEXT_MAGIC.len() as u64)?;
        if head.starts_with(BINARY_MAGIC) {
            self.binary(f, out)
        } else if head == TEXT_MAGIC {
            self.text(f, out)
        } else if head.len() < TEXT_MAGIC.len() && TEXT_MAGIC.starts_with(head) {
            Err(Stop::Miss(Miss::Cut))
        } else {
            bad("it does not begin as a Cambricon model")
        }
    }
}

#[derive(Default)]
pub struct Cambricon(Walker<St>);

impl Plugin for Cambricon {
    fn manifest() -> Manifest<'static> {
        Manifest {
            id: "cambricon",
            version: "0.1.0",
            kind: Kind::Native,
            abi_version: 1,
            architecture: None,
            roles: vec![Role::Parser],
            identification: Identification {
                extensions: vec![".cambricon"],
                magic: vec![(0, BINARY_MAGIC), (0, TEXT_MAGIC)],
                rank: Rank::Structure,
                supersedes: vec![],
                load_policy: LoadPolicy::Full,
                claims: vec![],
                container: Some(Container { enumerates: true, random_access: false }),
            },
            profiles: vec![],
            unipath_drivers: vec!["ns+cambricon"],
            value_layout_cddl: None,
            runtime_requirements: vec![],
            inputs: 1,
            takes: vec![],
        }
    }

    fn new() -> Self {
        Cambricon::default()
    }

    fn probe(&mut self, _name: &str, input: &Input) -> Probe {
        probe_head(input, 32, |b| Probe::Is(b.starts_with(BINARY_MAGIC) || b.starts_with(TEXT_MAGIC)))
    }

    fn step<'a>(&'a mut self, input: &'a Input<'a>) -> Output<'a> {
        self.0.step(input)
    }
}

export_plugin!(pparse_plugin_v1_cambricon, Cambricon);
