//! The parser for TensorRT plans (`.engine`, `.plan`, `.trt`), without a GPU. Format notes: `packages/thirdparty_pparse/docs/formats/FORMAT-tensorrt.md`.
//!
//! The root is `{magic, serialization_revision, plan_offset, ...}` with the fields of the header. Its children follow the file: `wrapper`, the JSON that Ultralytics puts in front (opened by `json`), `header`, an `entry`
//! `{name, word_at_4, plan_offset, length}` for each entry of the directory of an `ftrt` plan, and each `section` `{name}` in the order of the file, with `padding` or `gap` between them, and `trailer` or `tail` at the end. A section
//! `NAEL` that is a PE image is opened by `pe`. A section `NGNE` that is a `ptrt` record has the fields of its header, and the children `header`, `payload` and `trailer`. A plan that is one `ptrt` record has those three as children
//! of the root.
//!
//! After them come what the payload of `NGNE` tells in revisions 0xEF and 0xF0: a `tensor` `{name, index, type, dtype_id, shape, dimensions_raw, storage_array_raw}` for each record of its table, `weights` `{leading_length,
//! indexed_length}` with a `slot` `{id}` for each weight it indexes, and each `fatbin` (opened by `cuda_fatbin`). Last is `stream`: the tagged objects of the body of the first `ptrt` record with a trailer. An object of the stream is an
//! `array` `{tag}` of its items, an array of the stream an `array` `{element, count}` (or `packed` if it is long), a scalar a leaf whose kind is its type (`u64`, `i32`, `bool`, ...), and there are `string`s and `blob`s. An array of bytes that is the code of a
//! kernel is a `kernel` `{element, count, dtype, name}`, opened by `elf`, or by `cuda_fatbin` after the name; one with a name only is in TensorRT's library. Objects whose
//! close never comes (markers) hold what follows them up to the close of the object around them.
#![cfg_attr(target_arch = "wasm32", no_std)]
#![deny(unsafe_code)]

extern crate alloc;

use alloc::vec;
use alloc::vec::Vec;

use pparse_sdk::cbor::Value;
use pparse_sdk::live::State;
use pparse_sdk::msg::*;
use pparse_sdk::nest::{INLINE, Nest, Number};
use pparse_sdk::pool::*;
use pparse_sdk::walk::*;
use pparse_sdk::{Plugin, Probe, export_plugin};

const FTRT: &[u8] = b"ftrt";
const PTRT: &[u8] = b"ptrt";
const FTRT_TRAILER: [u8; 4] = [0x99, 0x8b, 0x8d, 0x8b];
const PTRT_TRAILER: [u8; 4] = [0x8f, 0x8b, 0x8d, 0x8b];
const MAX_OFFSET: u64 = (1 << 63) - 1;
/// Entries of a directory that are read.
const MOST_ENTRIES: u64 = 1 << 16;
/// How far the old parser looked: the JSON of a wrapper and the tensor records.
const HEAD: u64 = 64 << 10;

/// The size of the header of a `ptrt` record of a revision, and where its body size is.
fn ptrt_layout(revision: u64, nested: bool) -> Option<(u64, u64)> {
    match revision {
        0 => Some((24, 16)),
        0x60 => Some((24, 12)),
        0xEF | 0xF0 if nested => Some((20, 8)),
        _ => None,
    }
}

// The tagged stream.
const ARRAY: u64 = 0x8001;
const STRING: u64 = 0x8018;
const CHARS: u64 = 0x800C;
const LENGTH: u64 = 0x8009;
const BYTES: u64 = 0x8002;
/// The field that the name of a kernel is in.
const KERNEL_NAME: u64 = 1024;
const MAX_ITEMS: u64 = 1_000_000;
const MAX_DEPTH: usize = 4096;
const MAX_STRING: u64 = 1 << 20;

fn scalar(tag: u64) -> Option<(&'static str, Number)> {
    Some(match tag {
        0x8002 => ("u8", Number::Uint(1)),
        0x8003 => ("i8", Number::Int(1)),
        0x8006 => ("u32", Number::Uint(4)),
        0x8007 => ("i32", Number::Int(4)),
        0x8008 => ("u64", Number::Uint(8)),
        0x8009 => ("i64", Number::Int(8)),
        0x800A => ("bool", Number::Bool(1)),
        0x800B => ("f32", Number::Float(4)),
        0x800C => ("char", Number::Uint(1)),
        0x8019 => ("f64", Number::Float(8)),
        _ => return None,
    })
}

// The payload of NGNE.
const COUNT_TAG: [u8; 4] = [0x08, 0x80, 0x01, 0x00];
const TENSOR_TAG: [u8; 8] = [0x9f, 0x80, 0x01, 0x00, 0x26, 0x80, 0x01, 0x00];
const NAME_TAG: [u8; 4] = [0x18, 0x80, 0x01, 0x00];
const NAME_DATA_TAG: [u8; 6] = [0x01, 0x80, 0x0c, 0x80, 0x01, 0x00];
const END_TAG: [u8; 2] = [0x60, 0x7f];
const ARRAY_TAG: [u8; 4] = [0x09, 0x80, 0x01, 0x00];
const RANK_TAG: [u8; 4] = [0x07, 0x80, 0x01, 0x00];
const AFTER_NAME: [&[u8]; 3] = [&[0x37, 0x80, 0x01, 0x00, 0x03, 0x80, 0x01, 0x00], &[0x0e, 0x80, 0x01, 0x00, 0x07, 0x80, 0x01, 0x00], &[0x03, 0x80, 0x01, 0x00]];
const MIN_TENSOR: u64 = 188;
const WEIGHT_ARENA: u64 = 218;
const WEIGHT_TABLE_TAG: [u8; 4] = [0xe9, 0x80, 0x01, 0x00];
const FATBIN: [u8; 8] = [0x50, 0xed, 0x55, 0xba, 1, 0, 16, 0];
const SEARCH: u64 = 1 << 20;

fn dtype(id: u64) -> PV {
    match id {
        0 => PV::Str("F32"),
        1 => PV::Str("F16"),
        2 => PV::Str("I8"),
        3 => PV::Str("I32"),
        4 => PV::Str("BOOL"),
        8 => PV::Str("I64"),
        _ => PV::Null,
    }
}

fn le(b: &[u8]) -> u64 {
    b.iter().rev().fold(0, |n, x| n << 8 | u64::from(*x))
}

fn find(b: &[u8], what: &[u8], from: usize) -> Option<usize> {
    b.get(from..)?.windows(what.len()).position(|w| w == what).map(|i| i + from)
}

fn aligned(n: u64) -> u64 {
    n.saturating_add(7) & !7
}

/// The stages.
const START: u64 = 0;
const ENTRIES: u64 = 1;
const SECTIONS: u64 = 2;
const TAIL: u64 = 3;
const PAYLOAD: u64 = 4;
const STREAM: u64 = 5;
const TOKENS: u64 = 6;

#[derive(Default)]
struct St {
    stage: u64,
    /// Where the plan begins, and where it ends.
    base: u64,
    size: u64,
    /// For sections: how many are done and where the last ended.
    index: u64,
    end: u64,
    /// Children of the root so far.
    top: u64,
    /// The sections in the order of the file: tag, offset, length.
    order: Vec<[u64; 3]>,
    /// The body of the first NGNE of revision 0xEF or 0xF0 (offset, length, revision) and THGW (offset, length); 0 for none.
    body: [u64; 3],
    weights: [u64; 2],
    /// For the payload: 0 weights, 1 tensors, 2 fatbins; where it reads, and tensors found and declared.
    sub: u64,
    cursor: u64,
    tensors: u64,
    declared: u64,
    /// The stream: where it is and where it ends, the ordinal of its node, items so far.
    stream: [u64; 2],
    pos: u64,
    node: u64,
    items: u64,
    /// Open objects: tag, elements left after this one, and 1 if it is an element of an array.
    frames: Vec<[u64; 3]>,
    nest: Nest,
    /// The node of the stream, if this output added it.
    here: Option<NodeTarget>,
}

impl State for St {
    fn decode(v: &Value, _: Span) -> Option<St> {
        if *v == Value::Null {
            return Some(St::default());
        }
        let mut r = StateReader::new(v, "t")?;
        let mut s = St::default();
        let mut n = [0u64; 20];
        for x in n.iter_mut() {
            *x = r.u64()?;
        }
        let [stage, base, size, index, end, top, b0, b1, b2, w0, w1, sub, cursor, tensors, declared, s0, s1, pos, node, items] = n;
        (s.stage, s.base, s.size, s.index, s.end, s.top, s.body, s.weights, s.sub, s.cursor) = (stage, base, size, index, end, top, [b0, b1, b2], [w0, w1], sub, cursor);
        (s.tensors, s.declared, s.stream, s.pos, s.node, s.items) = (tensors, declared, [s0, s1], pos, node, items);
        s.nest = Nest::read(&mut r)?;
        for _ in 0..r.u64()? {
            s.order.push([r.u64()?, r.u64()?, r.u64()?]);
        }
        for _ in 0..r.u64()? {
            s.frames.push([r.u64()?, r.u64()?, r.u64()?]);
        }
        Some(s)
    }
    fn encode(&self, _: &mut Pool) -> PV {
        let mut v = vec![PV::Str("t")];
        for x in [self.stage, self.base, self.size, self.index, self.end, self.top, self.body[0], self.body[1], self.body[2], self.weights[0], self.weights[1], self.sub, self.cursor, self.tensors, self.declared, self.stream[0], self.stream[1], self.pos, self.node, self.items] {
            v.push(PV::int(x));
        }
        v.push(self.nest.encode());
        v.push(PV::int(self.order.len() as u64));
        v.extend(self.order.iter().flatten().map(|x| PV::int(*x)));
        v.push(PV::int(self.frames.len() as u64));
        v.extend(self.frames.iter().flatten().map(|x| PV::int(*x)));
        PV::List(v)
    }
}

/// The fields of the header of a `ptrt` record: `(fields, body size)`.
fn ptrt_header(f: &File, at: u64, revision: u64, layout: (u64, u64), size: Option<u64>) -> Result<(Vec<(&'static str, PV)>, u64), Stop> {
    const WORDS: [&str; 4] = ["word_at_8", "word_at_12", "word_at_16", "word_at_20"];
    let (length, place) = layout;
    let raw = f.around(at, length)?.to_vec();
    let body = le(&raw[place as usize..place as usize + 8]);
    let mut v = vec![("magic", PV::Str("ptrt")), ("serialization_revision", PV::int(revision)), ("body_size", PV::int(body)), ("size", PV::int(size.unwrap_or(length.saturating_add(body))))];
    for (i, name) in WORDS.iter().enumerate() {
        let o = 8 + 4 * i as u64;
        if o < length && o != place && o != place + 4 {
            v.push((name, PV::int(le(&raw[o as usize..o as usize + 4]))));
        }
    }
    Ok((v, body))
}

impl St {
    fn part(&mut self, out: &mut Out, parent: Option<NodeTarget>, kind: &'static str, at: (u64, u64), value: PV) -> NodeTarget {
        if parent.is_none() {
            self.top += 1;
        }
        out.add(parent.unwrap_or(NodeTarget::SelfNode), kind, Some(at), value)
    }

    /// `header`, `payload` and `trailer` of a `ptrt` record; true if it has the trailer.
    fn ptrt_parts(&mut self, f: &File, out: &mut Out, parent: Option<NodeTarget>, start: u64, end: u64, header: u64, trailer: bool) -> Result<bool, Stop> {
        let body = start + header;
        let marker = trailer && end >= body + 4 && f.around(end - 4, 4)? == PTRT_TRAILER;
        let body_end = if marker { end - 4 } else { end };
        self.part(out, parent, "header", (start, header), PV::Null);
        if body_end > body {
            self.part(out, parent, "payload", (body, body_end - body), PV::Null);
        }
        if marker {
            self.part(out, parent, "trailer", (end - 4, 4), PV::Null);
        }
        Ok(marker)
    }

    fn gap(&mut self, f: &File, out: &mut Out, start: u64, end: u64) -> Result<(), Stop> {
        if start >= end {
            return Ok(());
        }
        if end - self.base == aligned(start - self.base) && f.around(start, end - start)?.iter().all(|b| *b == 0) {
            self.part(out, None, "padding", (start, end - start), PV::map(vec![("alignment", PV::int(8))]));
        } else {
            self.part(out, None, "gap", (start, end - start), PV::Null);
        }
        Ok(())
    }

    /// The declared end of the plan against the file.
    fn fits(&self, f: &File, size: u64) -> Result<(), Stop> {
        if size > MAX_OFFSET {
            return bad("the plan is larger than a file can be");
        }
        f.has(0, size)?;
        if size < f.end() {
            return unsupported("the file goes on after the plan");
        }
        Ok(())
    }

    fn start(&mut self, f: &File, out: &mut Out) -> Result<bool, Stop> {
        let first = f.around(0, 4)?;
        let base = if first == FTRT || first == PTRT {
            0
        } else {
            let n = le(first) as u32 as i32;
            if n < 2 {
                return bad("it does not begin as a TensorRT plan");
            }
            let base = 4 + n as u64;
            let tag = f.around(base, 4)?;
            if tag != FTRT && tag != PTRT {
                return bad("there is no plan where the wrapper ends");
            }
            base
        };
        let (magic, revision) = (f.around(base, 4)?.to_vec(), f.number(base + 4, 4, false)?);
        let mut root = vec![("magic", PV::Str(if magic == FTRT { "ftrt" } else { "ptrt" })), ("serialization_revision", PV::int(revision)), ("plan_offset", PV::int(base))];
        self.base = base;
        if magic == FTRT && revision == 0 {
            let h = f.around(base + 8, 24)?.to_vec();
            let (count, total) = (le(&h[..8]), le(&h[8..16]));
            if count == 0 || count > total.saturating_sub(32) / 24 || base.saturating_add(total) > MAX_OFFSET {
                return bad("the directory of the plan does not fit in it");
            }
            if count > MOST_ENTRIES {
                return unsupported("the directory has too many entries");
            }
            let producer = &h[16..20];
            let mut version = Vec::new();
            for (i, p) in producer.iter().enumerate() {
                if i > 0 {
                    version.push(b'.');
                }
                version.extend(digits(u64::from(*p)));
            }
            root.extend([
                ("section_count", PV::int(count)),
                ("count_high_word", PV::int(count >> 32)),
                ("size", PV::int(total)),
                ("producer", PV::List(producer.iter().map(|p| PV::int(u64::from(*p))).collect())),
                ("word_at_28", out.cx.pool.bytes(&h[20..24])),
                ("tensorrt_version", out.text(&version)),
            ]);
            self.size = base + total;
            self.order = vec![[count, 0, 0]];
            self.stage = ENTRIES;
            out.root(PV::map(root));
            self.wrapper(out, base);
            self.part(out, None, "header", (base, 32), PV::Null);
            return Ok(false);
        }
        if magic == PTRT {
            if let Some(layout) = ptrt_layout(revision, false) {
                let (fields, body) = ptrt_header(f, base, revision, layout, None)?;
                let size = base.saturating_add(layout.0).saturating_add(body);
                self.fits(f, size)?;
                root.extend(fields.into_iter().skip(2));
                out.root(PV::map(root));
                self.wrapper(out, base);
                let marker = self.ptrt_parts(f, out, None, base, size, layout.0, revision == 0)?;
                if marker && revision == 0 {
                    self.stream = [base + layout.0, size];
                }
                self.size = size;
                self.stage = STREAM;
                return Ok(false);
            }
        }
        out.root(PV::map(root));
        self.wrapper(out, base);
        f.has(base, 8)?;
        self.part(out, None, "signature", (base, 8), PV::Null);
        unsupported("the layout of this revision of a plan is not known")
    }

    fn wrapper(&mut self, out: &mut Out, base: u64) {
        if base > 0 {
            let node = self.part(out, None, "wrapper", (0, base), PV::Null);
            out.open(node, "json", "", (4, base - 4));
        }
    }

    fn entries(&mut self, f: &File, out: &mut Out) -> Result<bool, Stop> {
        let count = self.order[0][0];
        let (base, total) = (self.base, self.size - self.base);
        let directory = 32 + count * 24;
        let raw = f.around(base + 32, count * 24)?.to_vec();
        let mut order = Vec::new();
        for (i, e) in raw.chunks_exact(24).enumerate() {
            let (offset, length) = (le(&e[8..16]), le(&e[16..24]));
            if offset < directory || offset > total || length == 0 || length > total - offset {
                return bad("a section crosses the end of the plan or its directory");
            }
            let name = out.text(&e[..4]);
            self.part(out, None, "entry", (base + 32 + 24 * i as u64, 24), PV::map(vec![("name", name), ("word_at_4", PV::int(le(&e[4..8]))), ("plan_offset", PV::int(offset)), ("length", PV::int(length))]));
            order.push([le(&e[..4]), base + offset, length]);
        }
        order.sort_by_key(|s| s[1]);
        let mut end = base + directory;
        for s in &order {
            if s[1] < end {
                return bad("sections of the plan overlap");
            }
            end = s[1] + s[2];
        }
        self.fits(f, self.size)?;
        (self.order, self.end, self.index, self.stage) = (order, base + directory, 0, SECTIONS);
        Ok(false)
    }

    fn section(&mut self, f: &File, out: &mut Out) -> Result<bool, Stop> {
        let Some(&[tag, offset, length]) = self.order.get(self.index as usize) else {
            self.stage = TAIL;
            return Ok(false);
        };
        let tag_bytes = (tag as u32).to_le_bytes();
        let mut value = vec![("name", out.text(&tag_bytes))];
        let mut nested = None;
        if &tag_bytes == b"NGNE" && length >= 8 && f.around(offset, 4)? == PTRT {
            let revision = f.number(offset + 4, 4, false)?;
            match ptrt_layout(revision, true) {
                Some(layout) if length >= layout.0 && le(&f.around(offset + layout.1, 8)?.to_vec()) == length - layout.0 => {
                    let (fields, _) = ptrt_header(f, offset, revision, layout, Some(length))?;
                    value.extend(fields);
                    nested = Some((revision, layout.0));
                }
                _ => {
                    value.extend([("magic", PV::Str("ptrt")), ("serialization_revision", PV::int(revision))]);
                    nested = Some((revision, 0));
                }
            }
        }
        let pe = &tag_bytes == b"NAEL" && pe_image(f, offset, length)?;
        if pe {
            value.push(("format", PV::Str("pe")));
        }
        if &tag_bytes == b"THGW" && self.weights[1] == 0 {
            self.weights = [offset, length];
        }
        self.gap(f, out, self.end, offset)?;
        let node = self.part(out, None, "section", (offset, length), PV::map(value));
        match nested {
            Some((_, 0)) => {
                self.part(out, Some(node), "signature", (offset, 8), PV::Null);
                if length > 8 {
                    self.part(out, Some(node), "payload", (offset + 8, length - 8), PV::Null);
                }
            }
            Some((revision, header)) => {
                let marker = self.ptrt_parts(f, out, Some(node), offset, offset + length, header, revision != 0x60)?;
                if marker && self.stream[1] == 0 {
                    self.stream = [offset + header, offset + length];
                }
                if marker && (revision == 0xEF || revision == 0xF0) && self.body[1] == 0 {
                    self.body = [offset + header, length - header - 4, revision];
                }
            }
            None if pe => out.open(node, "pe", "", (offset, length)),
            None => {}
        }
        self.end = offset + length;
        self.index += 1;
        Ok(false)
    }

    fn tail(&mut self, f: &File, out: &mut Out) -> Result<bool, Stop> {
        let (end, size) = (self.end, self.size);
        if size >= end + 4 && size - 4 - self.base == aligned(end - self.base) && f.around(size - 4, 4)? == FTRT_TRAILER {
            self.gap(f, out, end, size - 4)?;
            self.part(out, None, "trailer", (size - 4, 4), PV::Null);
        } else if size > end {
            self.part(out, None, "tail", (end, size - end), PV::Null);
        }
        self.stage = PAYLOAD;
        self.cursor = self.body[0];
        Ok(false)
    }

    fn payload(&mut self, f: &File, out: &mut Out) -> Result<bool, Stop> {
        let [start, length, revision] = self.body;
        if length == 0 {
            self.stage = STREAM;
            return Ok(false);
        }
        let end = start + length;
        match self.sub {
            0 => {
                self.weight_table(f, out, start, end)?;
                self.sub = 1;
                let data = f.around(start, length.min(HEAD))?;
                if let Some(m) = find(data, &TENSOR_TAG, 0) {
                    if m >= 12 && data[m - 12..m - 8] == COUNT_TAG {
                        let count = le(&data[m - 8..m]);
                        if count > 0 && count <= (length - m as u64) / MIN_TENSOR {
                            (self.declared, self.cursor) = (count, start + m as u64);
                            return Ok(false);
                        }
                    }
                }
                (self.sub, self.cursor) = (2, start);
            }
            1 => {
                let at = self.cursor;
                let more = self.tensors + 1 < self.declared;
                let data = f.around(at, (end - at).min(HEAD))?;
                match tensor_record(data, revision, more) {
                    Some((fields, metadata, record)) => {
                        let name = out.text(&data[46..46 + fields.name]);
                        let shape = fields.dims.iter().map(|d| if *d >= 0 { PV::Int((*d).into()) } else { PV::Null }).collect();
                        let raw = fields.dims.iter().map(|d| PV::Int((*d).into())).collect();
                        let storage = fields.storage.iter().map(|d| PV::Int((*d).into())).collect();
                        let value = PV::map(vec![("name", name), ("index", PV::int(self.tensors)), ("type", dtype(fields.dtype)), ("dtype_id", PV::int(fields.dtype)), ("shape", PV::List(shape)), ("dimensions_raw", PV::List(raw)), ("storage_array_raw", PV::List(storage))]);
                        self.part(out, None, "tensor", (at, metadata), value);
                        self.tensors += 1;
                        self.cursor = at + record;
                        if !more {
                            self.sub = 2;
                        }
                    }
                    None => (self.sub, self.cursor) = (2, if self.tensors > 0 { self.cursor } else { start }),
                }
            }
            _ => {
                let at = self.cursor;
                if end < at + 8 {
                    self.stage = STREAM;
                    return Ok(false);
                }
                let size = (end - at).min(SEARCH);
                let chunk = f.around(at, size)?;
                let Some(m) = find(chunk, &FATBIN, 0) else {
                    self.cursor = at + size - 7;
                    if size < 8 || at + size == end {
                        self.stage = STREAM;
                    }
                    return Ok(false);
                };
                let offset = at + m as u64;
                match if offset >= start + 4 { fatbin_length(f, offset, end)? } else { None } {
                    Some(n) => {
                        let node = self.part(out, None, "fatbin", (offset, n), PV::Null);
                        out.open(node, "cuda_fatbin", "", (offset, n));
                        self.cursor = offset + n;
                    }
                    None => self.cursor = offset + 1,
                }
            }
        }
        Ok(false)
    }

    /// The table of the weights in THGW, all or nothing.
    fn weight_table(&mut self, f: &File, out: &mut Out, start: u64, end: u64) -> Result<(), Stop> {
        let [thgw, thgw_length] = self.weights;
        let offset = start - 20 + WEIGHT_ARENA;
        if thgw_length == 0 || offset + 28 > end {
            return Ok(());
        }
        let h = f.around(offset, 28)?.to_vec();
        if h[..4] != ARRAY_TAG || h[12..16] != WEIGHT_TABLE_TAG || h[16..20] != ARRAY_TAG {
            return Ok(());
        }
        let (leading, table) = (le(&h[4..12]), le(&h[20..28]));
        let table_start = offset + 28;
        let Some(tail_start) = table_start.checked_add(table) else { return Ok(()) };
        if tail_start.saturating_add(44) > end || leading > thgw_length || table > SEARCH {
            return Ok(());
        }
        let t = f.around(tail_start, 44)?.to_vec();
        if t[..4] != ARRAY_TAG || t[12..16] != RANK_TAG || t[20..24] != ARRAY_TAG || t[32..36] != ARRAY_TAG {
            return Ok(());
        }
        let indexed = thgw_length - leading;
        if le(&t[24..32]) != indexed || le(&t[36..44]) != indexed {
            return Ok(());
        }
        let fields = || PV::map(vec![("leading_length", PV::int(leading)), ("indexed_length", PV::int(indexed))]);
        if table == 0 && indexed == 0 {
            let v = fields();
            self.part(out, None, "weights", (thgw + leading, 0), v);
            return Ok(());
        }
        let Some(slots) = table.checked_sub(32) else { return Ok(()) };
        if slots == 0 || slots % 16 != 0 || indexed == 0 {
            return Ok(());
        }
        let footer = f.around(table_start + slots, 12)?;
        if le(&footer[..4]) != slots / 16 || le(&footer[4..12]) != indexed {
            return Ok(());
        }
        let raw = f.around(table_start, slots)?.to_vec();
        let mut found: Vec<(u64, u64)> = Vec::new();
        for s in raw.chunks_exact(16) {
            let (id, relative) = (le(&s[..8]), le(&s[8..]));
            if relative >= indexed || (found.is_empty() && relative != 0) {
                return Ok(());
            }
            let absolute = thgw + leading + relative;
            if let Some(last) = found.last() {
                if id <= last.0 || absolute <= last.1 {
                    return Ok(());
                }
            }
            found.push((id, absolute));
        }
        let v = fields();
        let node = self.part(out, None, "weights", (thgw + leading, indexed), v);
        for (i, (id, at)) in found.iter().enumerate() {
            let next = found.get(i + 1).map_or(thgw + thgw_length, |n| n.1);
            out.add(node, "slot", Some((*at, next - at)), PV::map(vec![("id", PV::int(*id))]));
        }
        Ok(())
    }

    fn stream_start(&mut self, out: &mut Out) -> Result<bool, Stop> {
        let [start, end] = self.stream;
        if end == 0 {
            return Ok(true);
        }
        self.nest = Nest::after(self.top);
        self.node = self.top;
        self.here = Some(self.nest.open(out, false, Some((start, end - start)), PV::map(vec![("name", PV::Str("stream"))])));
        self.top += 1;
        (self.pos, self.stage) = (start, TOKENS);
        Ok(false)
    }

    fn opens(f: &File, at: u64, end: u64) -> Result<bool, Stop> {
        Ok(at + 4 <= end && f.around(at + 1, 3)? == [0x80, 0x01, 0x00])
    }

    /// Something the stream can go on with: an open, an array, a close, or the end.
    fn token(f: &File, at: u64, end: u64) -> Result<bool, Stop> {
        if at == end {
            return Ok(true);
        }
        if at + 2 > end {
            return Ok(false);
        }
        let tag = f.number(at, 2, false)?;
        Ok(tag == ARRAY || (0x7F00..=0x7FFF).contains(&tag) || St::opens(f, at, end)?)
    }

    fn fail(&mut self, out: &mut Out, message: &'static str) -> Result<bool, Stop> {
        let node = self.here.unwrap_or_else(|| out.child(NodeTarget::SelfNode, self.node));
        out.error(node, ErrorCode::Unsupported, message);
        Ok(true)
    }

    fn tokens(&mut self, f: &File, out: &mut Out) -> Result<bool, Stop> {
        let (at, end) = (self.pos, self.stream[1]);
        if at >= end {
            return Ok(true);
        }
        self.items += 1;
        if self.items > MAX_ITEMS || self.frames.len() > MAX_DEPTH {
            return self.fail(out, "the stream has too many items or levels");
        }
        if at + 2 > end {
            return self.fail(out, "the stream has bytes that are not a token");
        }
        let tag = f.number(at, 2, false)?;
        if tag == ARRAY {
            if at + 14 > end {
                return self.fail(out, "an array of the stream has no type of element");
            }
            let h = f.around(at, 14)?.to_vec();
            let element = le(&h[2..4]);
            if !(0x8000..=0x80FF).contains(&element) || h[4..6] != [1, 0] {
                return self.fail(out, "an array of the stream has no type of element");
            }
            let (mut element, mut count, mut head, mut container) = (element, le(&h[6..14]), 14, None);
            // A container (0x8015 in 10.15) can stand before the type of the numbers: the count comes after both.
            if scalar(element).is_none() && at + 18 <= end && h[8..10] == [1, 0] {
                let inner = le(&h[6..8]);
                let n = le(f.around(at + 10, 8)?);
                if let Some(e) = scalar(inner).and_then(|t| n.checked_mul(t.1.width())).and_then(|b| b.checked_add(at + 18)).filter(|e| *e <= end) {
                    if St::token(f, e, end)? {
                        (element, count, head, container) = (inner, n, 18, Some(element));
                    }
                }
            }
            let body = at + head;
            let known = scalar(element);
            if known.is_some() || (element != ARRAY && count > 0 && !St::token(f, body, end)?) {
                let width = match known {
                    Some((_, t)) => t.width(),
                    None => match guess(f, body, count, end)? {
                        Some(w) => w,
                        None => return self.fail(out, "an array of the stream has elements of no size"),
                    },
                };
                let Some(bytes) = count.checked_mul(width).filter(|n| body.checked_add(*n).is_some_and(|e| e <= end)) else {
                    return self.fail(out, "an array of the stream goes past its end");
                };
                let t = known.map_or(Number::Uint(width), |k| k.1);
                let mut value = vec![("element", PV::int(element)), ("count", PV::int(count))];
                if known.is_none() {
                    value.push(("guessed", PV::Bool(true)));
                }
                if let Some(c) = container {
                    value.push(("container", PV::int(c)));
                }
                if bytes <= INLINE {
                    let data = f.around(body, bytes)?.to_vec();
                    self.nest.open(out, false, Some((at, head + bytes)), PV::map(value));
                    for b in data.chunks_exact(width as usize) {
                        let (kind, v) = t.read(b, false);
                        self.nest.leaf(out, kind, None, v);
                    }
                    self.nest.close();
                } else {
                    value.push(("dtype", PV::Str(t.name())));
                    match if element == BYTES { kernel(f, body, bytes)? } else { None } {
                        Some((name, code)) => {
                            if let Some(n) = name {
                                let b = f.around(body, n)?.to_vec();
                                value.push(("name", out.text(&b)));
                            }
                            let node = self.nest.leaf(out, "kernel", Some((body, bytes)), PV::map(value));
                            if let Some((parser, skip)) = code {
                                out.open(node, parser, "", (body + skip, bytes - skip));
                            }
                        }
                        None => {
                            self.nest.leaf(out, "packed", Some((body, bytes)), PV::map(value));
                        }
                    }
                }
                self.pos = body + bytes;
                return Ok(false);
            }
            self.nest.open(out, false, None, PV::map(vec![("element", PV::int(element)), ("count", PV::int(count))]));
            if element != ARRAY && count > 0 {
                self.nest.open(out, false, None, PV::map(vec![("tag", PV::int(element))]));
                self.frames.push([element, count - 1, 1]);
            } else {
                self.nest.close();
            }
            self.pos = body;
            return Ok(false);
        }
        if (0x7F00..=0x7FFF).contains(&tag) {
            let want = !tag & 0xFFFF;
            let Some(i) = self.frames.iter().rposition(|fr| fr[0] == want) else {
                return self.fail(out, "a close of the stream has no open object");
            };
            while self.frames.len() > i + 1 {
                let marker = self.frames.pop().unwrap_or_default();
                self.nest.close();
                if marker[2] == 1 {
                    self.nest.close();
                }
            }
            let [element, left, in_array] = self.frames.pop().unwrap_or_default();
            self.nest.close();
            if in_array == 1 {
                if left > 0 {
                    self.nest.open(out, false, None, PV::map(vec![("tag", PV::int(element))]));
                    self.frames.push([element, left - 1, 1]);
                } else {
                    self.nest.close();
                }
            }
            self.pos = at + 2;
            return Ok(false);
        }
        if !St::opens(f, at, end)? {
            return self.fail(out, "the stream has bytes that are not a token");
        }
        if let Some((kind, t)) = scalar(tag) {
            let width = t.width();
            if at + 4 + width > end {
                return self.fail(out, "a value of the stream goes past its end");
            }
            let raw = f.around(at + 4, width)?.to_vec();
            let n = le(&raw);
            if tag == LENGTH && n > 0 && n <= end.saturating_sub(at + 12) && !St::token(f, at + 12, end)? && St::token(f, at + 12 + n, end)? {
                self.nest.leaf(out, "blob", Some((at + 12, n)), PV::Span(out.place(at + 12, n)));
                self.pos = at + 12 + n;
                return Ok(false);
            }
            let (_, v) = t.read(&raw, false);
            self.nest.leaf(out, kind, Some((at, 4 + width)), v);
            self.pos = at + 4 + width;
            return Ok(false);
        }
        if tag == STRING {
            if at + 26 > end {
                return self.fail(out, "a string of the stream has no characters");
            }
            let h = f.around(at, 26)?.to_vec();
            let length = le(&h[4..12]);
            if length > MAX_STRING || le(&h[12..14]) != ARRAY || le(&h[14..16]) != CHARS || le(&h[18..26]) != length || at + 26 + length > end {
                return self.fail(out, "a string of the stream has no characters");
            }
            let text = at + 26;
            if length <= INLINE {
                let b = f.around(text, length)?.to_vec();
                let v = out.text(&b);
                self.nest.leaf(out, "string", Some((text, length)), v);
            } else {
                self.nest.leaf(out, "string", Some((text, length)), PV::Span(out.place(text, length)));
            }
            self.pos = text + length;
            return Ok(false);
        }
        self.nest.open(out, false, None, PV::map(vec![("tag", PV::int(tag))]));
        self.frames.push([tag, 0, 0]);
        self.pos = at + 4;
        Ok(false)
    }
}

/// Whether an array of bytes is the code of a kernel: how long its name is, and the parser of the code with where that begins. The code is an ELF
/// image, or comes after a name in a field of `KERNEL_NAME` bytes as a bundle of GPU code. A name with no code is a kernel of the library.
#[allow(clippy::type_complexity)]
fn kernel(f: &File, body: u64, bytes: u64) -> Result<Option<(Option<u64>, Option<(&'static str, u64)>)>, Stop> {
    if bytes >= 64 && f.around(body, 4)? == *b"\x7fELF" {
        return Ok(Some((None, Some(("elf", 0)))));
    }
    if bytes < KERNEL_NAME + 8 {
        return Ok(None);
    }
    let h = f.around(body, KERNEL_NAME + 8)?;
    let (field, code) = h.split_at(KERNEL_NAME as usize);
    let n = field.iter().position(|b| *b == 0).unwrap_or(0);
    if n == 0 || !field[..n].iter().all(u8::is_ascii_graphic) || field[n..].iter().any(|b| *b != 0) {
        return Ok(None);
    }
    Ok(if code[..4] == FATBIN[..4] {
        Some((Some(n as u64), Some(("cuda_fatbin", KERNEL_NAME))))
    } else if bytes == KERNEL_NAME + 8 {
        Some((Some(n as u64), None))
    } else {
        None
    })
}

/// The width of the elements of an array of a type that is not known: the first of 4, 8, 1 and 2 after which a token follows.
fn guess(f: &File, body: u64, count: u64, end: u64) -> Result<Option<u64>, Stop> {
    for w in [4, 8, 1, 2] {
        if let Some(e) = count.checked_mul(w).and_then(|n| n.checked_add(body)).filter(|e| *e <= end) {
            if St::token(f, e, end)? {
                return Ok(Some(w));
            }
        }
    }
    Ok(None)
}

struct Tensor {
    name: usize,
    dtype: u64,
    dims: Vec<i64>,
    storage: Vec<i64>,
}

/// A record of the tensor table of NGNE: the tensor, how long its metadata is, and how long the record is.
fn tensor_record(d: &[u8], revision: u64, more: bool) -> Option<(Tensor, u64, u64)> {
    if !d.starts_with(&TENSOR_TAG) || (d.len() as u64) < MIN_TENSOR || d[8..12] != RANK_TAG || d[20..24] != NAME_TAG || d[32..38] != NAME_DATA_TAG {
        return None;
    }
    let n = le(&d[24..32]);
    if n != le(&d[38..46]) || n > d.len() as u64 - MIN_TENSOR {
        return None;
    }
    let name_end = 46 + n as usize;
    core::str::from_utf8(&d[46..name_end]).ok()?;
    let x = &d[name_end..];
    let (tag, element, width): (&[u8], &[u8], usize) = if revision == 0xEF { (&[0x11, 0x80, 0x01, 0x00], &RANK_TAG, 4) } else { (&[0xea, 0x80, 0x01, 0x00], &ARRAY_TAG, 8) };
    let shape_end: [u8; 2] = if revision == 0xEF { [0xee, 0x7f] } else { [0x15, 0x7f] };
    if x.len() < 140 || &x[..8] != AFTER_NAME[0] || &x[9..17] != AFTER_NAME[1] || &x[21..25] != AFTER_NAME[2] || x[26..28] != [0x01, 0x80] || x[28..32] != ARRAY_TAG || le(&x[32..40]) != 8 || &x[114..118] != tag || x[118..122] != RANK_TAG || x[126..128] != [0x01, 0x80] || &x[128..132] != element {
        return None;
    }
    let storage = x[40..104].chunks_exact(8).map(|c| le(c) as i64).collect();
    let dtype = le(&x[17..21]);
    let rank = le(&x[122..126]);
    if rank != le(&x[132..140]) || rank > 8 {
        return None;
    }
    let end = 140 + rank as usize * width;
    if x.get(end..end + 2)? != shape_end {
        return None;
    }
    let dims = x[140..end].chunks_exact(width).map(|c| if width == 4 { le(c) as u32 as i32 as i64 } else { le(c) as i64 }).collect();
    let mut next_tag = [0u8; 10];
    next_tag[..2].copy_from_slice(&END_TAG);
    next_tag[2..].copy_from_slice(&TENSOR_TAG);
    let mut table_end = [0u8; 6];
    table_end[..2].copy_from_slice(&END_TAG);
    table_end[2..].copy_from_slice(&ARRAY_TAG);
    let next = find(x, &next_tag, end + 2);
    let last = find(x, &table_end, end + 2);
    let (boundary, other) = if more { (next, last) } else { (last, next) };
    let boundary = boundary?;
    if other.is_some_and(|o| o < boundary) {
        return None;
    }
    Some((Tensor { name: n as usize, dtype, dims, storage }, (name_end + end + 2) as u64, (name_end + boundary + 2) as u64))
}

/// How long a bundle of GPU code is whose length is also in the four bytes before it, if its entries fill it.
fn fatbin_length(f: &File, offset: u64, limit: u64) -> Result<Option<u64>, Stop> {
    if offset + 16 > limit {
        return Ok(None);
    }
    let p = f.around(offset - 4, 20)?.to_vec();
    let outer = u64::from(u32::from_be_bytes([p[0], p[1], p[2], p[3]]));
    let (header, body) = (le(&p[10..12]), le(&p[12..20]));
    if outer != header.saturating_add(body) || p[4..12] != FATBIN {
        return Ok(None);
    }
    let Some(end) = offset.checked_add(16).and_then(|e| e.checked_add(body)).filter(|e| *e <= limit) else { return Ok(None) };
    let mut at = offset + 16;
    while at + 16 <= end {
        let e = f.around(at, 16)?;
        let (version, length, padded) = (le(&e[2..4]), le(&e[4..8]), le(&e[8..16]));
        let remaining = end - at;
        if version != 0x101 || !(16 <= length && length < remaining && padded > 0 && padded <= remaining - length) {
            return Ok(None);
        }
        at += length + padded;
        if at == end {
            return Ok(Some(end - offset));
        }
    }
    Ok(None)
}

/// Is `(offset, length)` a PE image for x86-64 whose sections and certificate fill it?
fn pe_image(f: &File, offset: u64, length: u64) -> Result<bool, Stop> {
    if length < 64 {
        return Ok(false);
    }
    let dos = f.around(offset, 64)?;
    if dos[..2] != *b"MZ" {
        return Ok(false);
    }
    let pe = le(&dos[60..64]);
    if pe < 64 || pe > length - 24 {
        return Ok(false);
    }
    let h = f.around(offset + pe, 24)?.to_vec();
    let (machine, count, optional) = (le(&h[4..6]), le(&h[6..8]), le(&h[20..22]));
    if h[..4] != *b"PE\0\0" || machine != 0x8664 || count == 0 {
        return Ok(false);
    }
    let table_length = optional + count * 40;
    let table_end = pe + 24 + table_length;
    if optional < 152 || table_length > HEAD || table_end > length {
        return Ok(false);
    }
    let t = f.around(offset + pe + 24, table_length)?.to_vec();
    let (magic, directories, headers) = (le(&t[..2]), le(&t[108..112]), le(&t[60..64]));
    if magic != 0x20B || directories < 5 || !(table_end <= headers && headers <= length) {
        return Ok(false);
    }
    let mut sections = Vec::new();
    for i in 0..count as usize {
        let s = &t[optional as usize + i * 40..][..40];
        let (size, start) = (le(&s[16..20]), le(&s[20..24]));
        if size > 0 {
            sections.push((start, start + size));
        }
    }
    sections.sort();
    let mut end = headers;
    for (start, stop) in sections {
        if start < end || stop > length {
            return Ok(false);
        }
        end = stop;
    }
    let (cert, cert_size) = (le(&t[144..148]), le(&t[148..152]));
    if cert_size == 0 {
        return Ok(cert == 0 && end == length);
    }
    if cert != end || cert_size < 8 || cert + cert_size != length {
        return Ok(false);
    }
    let c = f.around(offset + cert, 8)?;
    Ok(le(&c[..4]) == cert_size && le(&c[4..6]) == 0x0200 && le(&c[6..8]) == 2)
}

impl Walk for St {
    const CUT: &'static str = "the file ends before what the plan says";

    fn begin(&mut self) {
        self.nest.begin();
        self.here = None;
    }

    fn next(&mut self, f: &File, out: &mut Out) -> Result<bool, Stop> {
        // A record that waits for bytes is done again: what it changed before it read them is put back.
        let saved = (self.stage, self.base, self.size, self.index, self.end, self.top, self.body, self.weights, self.sub, self.cursor, self.tensors, self.declared, self.stream, self.pos, self.node, self.items);
        let result = match self.stage {
            START => self.start(f, out),
            ENTRIES => self.entries(f, out),
            SECTIONS => self.section(f, out),
            TAIL => self.tail(f, out),
            PAYLOAD => self.payload(f, out),
            STREAM => self.stream_start(out),
            TOKENS => self.tokens(f, out),
            _ => Ok(true),
        };
        if let Err(Stop::Miss(_)) = result {
            (self.stage, self.base, self.size, self.index, self.end, self.top, self.body, self.weights, self.sub, self.cursor, self.tensors, self.declared, self.stream, self.pos, self.node, self.items) = saved;
        }
        result
    }
}

fn look(b: &[u8]) -> bool {
    if b.starts_with(FTRT) || b.starts_with(PTRT) {
        return true;
    }
    if b.len() < 10 {
        return false;
    }
    let n = le(&b[..4]) as u32 as i32;
    let start = 4 + n as usize;
    n >= 2 && b.len() >= start + 4 && b[4] == b'{' && b[start - 1] == b'}' && (b[start..start + 4] == *FTRT || b[start..start + 4] == *PTRT)
}

#[derive(Default)]
pub struct TensorRt(Walker<St>);

impl Plugin for TensorRt {
    fn manifest() -> Manifest<'static> {
        Manifest {
            id: "tensorrt",
            version: "0.2.0",
            kind: Kind::Native,
            abi_version: 1,
            architecture: None,
            roles: vec![Role::Parser],
            identification: Identification {
                extensions: vec![".engine", ".plan", ".trt"],
                magic: vec![(0, FTRT), (0, PTRT)],
                rank: Rank::Structure,
                supersedes: vec![],
                load_policy: LoadPolicy::Full,
                claims: vec![],
                container: Some(Container { enumerates: true, random_access: false }),
            },
            profiles: vec![],
            unipath_drivers: vec!["ns+tensorrt"],
            value_layout_cddl: None,
            runtime_requirements: vec![],
            inputs: 1,
            takes: vec![],
        }
    }

    fn new() -> Self {
        TensorRt::default()
    }

    fn probe(&mut self, _name: &str, input: &Input) -> Probe {
        probe_head(input, HEAD, |b| Probe::Is(look(b)))
    }

    fn step<'a>(&'a mut self, input: &'a Input<'a>) -> Output<'a> {
        self.0.step(input)
    }
}

export_plugin!(pparse_plugin_v1_tensorrt, TensorRt);
