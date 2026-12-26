//! The gguf parser plugin (M5): GGUF versions 1 to 3, little and big endian.
//! Format notes: `packages/thirdparty_pparse/docs/formats/FORMAT-gguf.md`.
//!
//! * Root node: value `{version, byte_order, tensor_count, metadata_count, alignment, data_offset}`; `data_offset`
//!   counts from the start of the node, as all offsets in the format do.
//! * Its first child is an `array` with the value `"metadata"`: one `metadata` node per key, in file order, with
//!   the value `{name, type, value}` and the bytes of the value as its span. Text over 64 KiB stays in the file:
//!   `length` stands for the `value`.
//! * A metadata array is `{name, type: "array", element_type, count}`. Numbers and booleans have a `value` list up
//!   to 256 of them, and are only a span above that. The items of an array of strings or arrays are a thunk (an
//!   `array` of `string`, `scalars` and `array` nodes), so a tokenizer's vocabulary is only loaded when asked for.
//! * Then one `tensor` child per tensor, in file order. Its span is the tensor's bytes, which are never read; its
//!   value is `{name, dtype, ggml_type, dims, shape, offset, nbytes}`, plus `error` when the entry is wrong in
//!   itself. `dims` is as in the file (the first one is contiguous), `shape` is the reverse. The unipath name of a
//!   tensor is `ns+gguf:/<name>`, and a metadata key can be named the same way.
//!
//! Where the data begins is known at the end of the table of tensors, so the table is read twice: once for its
//! length, once for the tensors. Nothing is kept per tensor but a hash of its name.
//!
//! In a cut file, what is whole stays: the metadata before the cut, or the tensors before it (without spans, each
//! with a `truncated` error). The files of a split model are separate files here; the manifest says how they
//! are called and which `split.*` keys number them, and paths go through all of them.
#![cfg_attr(target_arch = "wasm32", no_std)]
#![deny(unsafe_code)]

extern crate alloc;

use alloc::collections::BTreeSet;
use alloc::vec;
use alloc::vec::Vec;
use pparse_sdk::cbor::Value;
use pparse_sdk::dtype::ggml;
use pparse_sdk::live::{Cx, Flow, Live, State};
use pparse_sdk::msg::*;
use pparse_sdk::names::hash;
use pparse_sdk::pool::*;
use pparse_sdk::{Plugin, export_plugin};

/// ggml's own limits.
const MAX_STRING: u64 = 1 << 30;
const MAX_ITEMS: u64 = 1 << 30;
const MAX_NAME: u64 = 63;
const MAX_DIMS: u64 = 4;
/// The format's limit for a key; tensor names are read up to it too.
const MAX_KEY: u64 = 65535;
const MAX_COUNT: u64 = 1 << 32;
/// Arrays of arrays.
const MAX_DEPTH: usize = 32;
/// Text up to this long, and lists of up to this many numbers, are values; the rest stays in the file.
const KEEP: u64 = 64 << 10;
const KEEP_ITEMS: u64 = 256;
const DEFAULT_ALIGNMENT: u64 = 32;

const FIRST_WINDOW: u64 = 8 << 10;
const WINDOW: u64 = 64 << 10;
/// A key and a text at their limits fit.
const MAX_WINDOW: u64 = 256 << 10;
const RECORDS_PER_STEP: u64 = 4096;
const R_BYTES: u64 = 1;

const U32: u64 = 4;
const STRING: u64 = 8;

#[derive(Default)]
pub struct Gguf {
    live: Live<St>,
}

const HEADER: u64 = 0;
const METADATA: u64 = 1;
/// The table of tensors, for its length.
const TABLE: u64 = 2;
const TENSORS: u64 = 3;
/// A node of its own: the items of an array.
const ITEMS: u64 = 4;

/// Over the items of an array of strings or arrays, to find its end.
struct Walk {
    /// (element type, items left) of the arrays around the next item.
    stack: Vec<(u64, u64)>,
    start: u64,
    elem: u64,
    count: u64,
    name: Vec<u8>,
    duplicate: bool,
}

struct St {
    phase: u64,
    version: u64,
    big: bool,
    pos: u64,
    win: u64,
    /// Records of this phase done, of how many.
    done: u64,
    count: u64,
    tensors: u64,
    alignment: u64,
    /// Where the table of tensors and the data begin.
    table: u64,
    data: u64,
    /// The offset the next tensor should have; `u64::MAX` after one of unknown size.
    next: u64,
    /// The end of the last byte of a tensor, from `data`; `u64::MAX` if one is unknown.
    top: u64,
    cut: bool,
    /// The element type of an `ITEMS` node.
    elem: u64,
    seen: BTreeSet<(u64, u64)>,
    walk: Option<Walk>,
}

impl St {
    fn new(pos: u64) -> St {
        St {
            phase: HEADER,
            version: 0,
            big: false,
            pos,
            win: FIRST_WINDOW,
            done: 0,
            count: 0,
            tensors: 0,
            alignment: DEFAULT_ALIGNMENT,
            table: 0,
            data: 0,
            next: 0,
            top: 0,
            cut: false,
            elem: 0,
            seen: BTreeSet::new(),
            walk: None,
        }
    }
}

impl State for St {
    fn decode(v: &Value, span: Span) -> Option<St> {
        let mut st = St::new(span.offset);
        if *v == Value::Null {
            return Some(st);
        }
        if let Some(mut r) = StateReader::new(v, "items") {
            st.phase = ITEMS;
            st.version = r.u64()?;
            st.big = r.u64()? != 0;
            st.elem = r.u64()?;
            st.count = r.u64()?;
            return Some(st);
        }
        let mut r = StateReader::new(v, "gguf")?;
        st.phase = r.u64()?;
        st.version = r.u64()?;
        st.big = r.u64()? != 0;
        for f in [&mut st.pos, &mut st.win, &mut st.done, &mut st.count, &mut st.tensors, &mut st.alignment, &mut st.table, &mut st.data, &mut st.next, &mut st.top] {
            *f = r.u64()?;
        }
        st.cut = r.u64()? != 0;
        st.elem = r.u64()?;
        let word = |c: &[u8]| c.try_into().ok().map(u64::from_le_bytes);
        st.seen = r.chunks()?.chunks_exact(16).map(|c| Some((word(&c[..8])?, word(&c[8..])?))).collect::<Option<_>>()?;
        let walk = r.list_value()?;
        if *walk != Value::Null {
            let mut r = StateReader::new(walk, "walk")?;
            let (start, elem, count, duplicate, name) = (r.u64()?, r.u64()?, r.u64()?, r.u64()? != 0, r.bytes()?.to_vec());
            let mut stack = Vec::new();
            for pair in r.list()? {
                let mut r = StateReader::new(pair, "in")?;
                stack.push((r.u64()?, r.u64()?));
            }
            st.walk = Some(Walk { stack, start, elem, count, name, duplicate });
        }
        Some(st)
    }

    fn encode(&self, pool: &mut Pool) -> PV {
        let mut out = vec![PV::Str("gguf"), PV::int(self.phase), PV::int(self.version), PV::int(self.big as u64)];
        let fields = [self.pos, self.win, self.done, self.count, self.tensors, self.alignment, self.table, self.data, self.next, self.top, self.cut as u64, self.elem];
        out.extend(fields.map(PV::int));
        let seen: Vec<u8> = self.seen.iter().flat_map(|(a, b)| a.to_le_bytes().into_iter().chain(b.to_le_bytes())).collect();
        out.push(pool.chunks(&seen));
        out.push(match &self.walk {
            None => PV::Null,
            Some(w) => {
                let stack = w.stack.iter().map(|(t, n)| PV::List(vec![PV::Str("in"), PV::int(*t), PV::int(*n)])).collect();
                let name = pool.bytes(&w.name);
                PV::List(vec![PV::Str("walk"), PV::int(w.start), PV::int(w.elem), PV::int(w.count), PV::int(w.duplicate as u64), name, PV::List(stack)])
            }
        });
        PV::List(out)
    }
}

/// Why a record was not read.
enum Stop {
    /// It goes on after the window.
    More,
    /// It goes on after the end of the node.
    Cut,
    Fail(ErrorCode, &'static str),
}

const fn bad<T>(message: &'static str) -> Result<T, Stop> {
    Err(Stop::Fail(ErrorCode::Malformed, message))
}

/// Reads from the window at `at`, an absolute offset. It can be moved past the window, never past the end.
struct Cur<'a> {
    data: &'a [u8],
    base: u64,
    at: u64,
    end: u64,
    big: bool,
    /// Counts and lengths have 64 bits (32 in version 1).
    wide: bool,
}

impl<'a> Cur<'a> {
    fn take(&mut self, n: u64) -> Result<&'a [u8], Stop> {
        if n > self.end - self.at {
            return Err(Stop::Cut);
        }
        let from = (self.at - self.base) as usize;
        let b = self.data.get(from..from + n as usize).ok_or(Stop::More)?;
        self.at += n;
        Ok(b)
    }
    fn skip(&mut self, n: u64) -> Result<(), Stop> {
        if n > self.end - self.at {
            return Err(Stop::Cut);
        }
        self.at += n;
        Ok(())
    }
    fn u32(&mut self) -> Result<u64, Stop> {
        let b = self.take(4)?;
        Ok(number(b, self.big))
    }
    fn u64(&mut self) -> Result<u64, Stop> {
        let b = self.take(8)?;
        Ok(number(b, self.big))
    }
    fn size(&mut self) -> Result<u64, Stop> {
        if self.wide { self.u64() } else { self.u32() }
    }
    /// The bytes of a name.
    fn name(&mut self, message: &'static str) -> Result<&'a [u8], Stop> {
        let n = self.size()?;
        if n > MAX_KEY {
            return bad(message);
        }
        self.take(n)
    }
    fn string_length(&mut self) -> Result<u64, Stop> {
        let n = self.size()?;
        if n > MAX_STRING { Err(Stop::Fail(ErrorCode::Limit, "a string is longer than 1 GiB")) } else { Ok(n) }
    }
    /// The element type and number of items of an array.
    fn array(&mut self) -> Result<(u64, u64), Stop> {
        let elem = self.u32()?;
        if type_name(elem).is_none() {
            return Err(Stop::Fail(ErrorCode::Unsupported, "an array has an unknown element type"));
        }
        let count = self.size()?;
        if count > MAX_ITEMS {
            return Err(Stop::Fail(ErrorCode::Limit, "an array has more than 2^30 items"));
        }
        Ok((elem, count))
    }
}

fn number(b: &[u8], big: bool) -> u64 {
    let add = |n: u64, b: &u8| n << 8 | *b as u64;
    if big { b.iter().fold(0, add) } else { b.iter().rev().fold(0, add) }
}

fn type_name(t: u64) -> Option<&'static str> {
    ["u8", "i8", "u16", "i16", "u32", "i32", "f32", "bool", "string", "array", "u64", "i64", "f64"].get(usize::try_from(t).ok()?).copied()
}

/// The bytes of a number or boolean.
fn scalar_size(t: u64) -> Option<u64> {
    Some(match t {
        0 | 1 | 7 => 1,
        2 | 3 => 2,
        4..=6 => 4,
        10..=12 => 8,
        _ => return None,
    })
}

fn scalar(t: u64, b: &[u8], big: bool) -> PV {
    let n = number(b, big);
    match t {
        1 => PV::Int(n as u8 as i8 as i128),
        3 => PV::Int(n as u16 as i16 as i128),
        5 => PV::Int(n as u32 as i32 as i128),
        11 => PV::Int(n as i64 as i128),
        6 => PV::Float32(n as u32),
        12 => PV::Float64(n),
        7 if n < 2 => PV::Bool(n == 1),
        _ => PV::int(n),
    }
}

/// Text, or how long it is; and where it is.
fn text(cx: &mut Cx, c: &mut Cur) -> Result<((&'static str, PV), u64, u64), Stop> {
    let n = c.string_length()?;
    let at = c.at;
    if n > KEEP {
        c.skip(n)?;
        return Ok((("length", PV::int(n)), at, n));
    }
    let b = c.take(n)?;
    Ok((("value", cx.pool.text(b)), at, n))
}

/// An array of numbers: what its node says of it, and where the numbers are.
fn scalars(c: &mut Cur, elem: u64, size: u64, count: u64) -> Result<(Vec<(&'static str, PV)>, u64, u64), Stop> {
    let at = c.at;
    let mut v = vec![("element_type", PV::Str(type_name(elem).unwrap_or(""))), ("count", PV::int(count))];
    if count <= KEEP_ITEMS {
        let b = c.take(count * size)?;
        v.push(("value", PV::List(b.chunks_exact(size as usize).map(|b| scalar(elem, b, c.big)).collect())));
    } else {
        c.skip(count * size)?;
    }
    Ok((v, at, count * size))
}

impl Walk {
    /// Goes on to the end of the array. What was passed stays passed when the window ends (`at` says where).
    fn run(&mut self, c: &mut Cur, at: &mut u64) -> Result<(), Stop> {
        while let Some((elem, left)) = self.stack.last_mut() {
            if *left == 0 {
                self.stack.pop();
                continue;
            }
            let inner = if *elem == STRING {
                let n = c.string_length()?;
                c.skip(n)?;
                None
            } else {
                let (elem, count) = c.array()?;
                match scalar_size(elem) {
                    Some(size) => {
                        c.skip(size * count)?;
                        None
                    }
                    None => Some((elem, count)),
                }
            };
            *left -= 1;
            *at = c.at;
            if let Some(inner) = inner {
                if self.stack.len() == MAX_DEPTH {
                    return Err(Stop::Fail(ErrorCode::Limit, "arrays nest more than 32 deep"));
                }
                self.stack.push(inner);
            }
        }
        Ok(())
    }
}

/// `n` rounded up to a multiple of `to`, a power of two.
fn round_up(n: u64, to: u64) -> Option<u64> {
    Some(n.checked_add(to - 1)? & !(to - 1))
}

/// The end of the source, if it is known and the node reaches it, else the end of the node.
fn known_end(input: &Input) -> Option<u64> {
    let end = input.span.offset + input.span.length;
    input.ends.iter().find(|e| e.source == input.span.source).and_then(|e| if let EndState::Final(n) = e.end { Some(n.min(end)) } else { None })
}

/// What the ops of one step share.
struct Step<'i, 'a> {
    input: &'i Input<'a>,
    /// The name of the metadata node in this output.
    metadata: Option<NodeTarget>,
}

impl Step<'_, '_> {
    fn span(&self, offset: u64, length: u64) -> Span {
        Span { source: self.input.span.source, offset, length }
    }

    fn metadata(&mut self, cx: &mut Cx) -> NodeTarget {
        *self.metadata.get_or_insert_with(|| {
            let local = cx.ops.len() as u64;
            cx.ops.push(POp::At { local, parent: NodeTarget::SelfNode, ordinal: 0 });
            NodeTarget::Local(local)
        })
    }

    fn key(&mut self, cx: &mut Cx, name: &[u8], duplicate: bool, mut value: Vec<(&'static str, PV)>, at: u64, length: u64) -> NodeTarget {
        let parent = self.metadata(cx);
        let local = cx.ops.len() as u64;
        value.insert(0, ("name", cx.pool.text(name)));
        cx.ops.push(POp::Add { local, parent, kind: "metadata", span: Some(self.span(at, length)), value: PV::map(value) });
        if duplicate {
            cx.ops.push(POp::Error { node: NodeTarget::Local(local), code: ErrorCode::Malformed, message: "the key is there more than once" });
        }
        NodeTarget::Local(local)
    }

    /// The items of an array of strings or arrays, to be loaded on demand.
    fn items(&self, cx: &mut Cx, st: &St, parent: NodeTarget, elem: u64, count: u64, at: u64, length: u64) {
        let local = cx.ops.len() as u64;
        let init = PV::List(vec![PV::Str("items"), PV::int(st.version), PV::int(st.big as u64), PV::int(elem), PV::int(count)]);
        cx.ops.push(POp::Thunk { local, parent, parser: "gguf".into(), fixed: PFixed::Empty, init, span: self.span(at, length), required: false, kind: Some("array") });
    }
}

impl St {
    /// One record, or the change to the next phase; `Some` ends the step. `self.pos` moves only over what was handled.
    fn record(&mut self, cx: &mut Cx, step: &mut Step, c: &mut Cur) -> Result<Option<Flow>, Stop> {
        match self.phase {
            HEADER => {
                self.header(cx, step, c)?;
            }
            METADATA if self.walk.is_none() && self.done == self.count => {
                (self.phase, self.done, self.count, self.table) = (TABLE, 0, self.tensors, self.pos);
            }
            METADATA => self.metadata(cx, step, c)?,
            TABLE if self.done == self.count => {
                let base = step.input.span.offset;
                let data = if self.count == 0 { Some(self.pos - base) } else { round_up(self.pos - base, self.alignment) };
                let Some(data) = data else { return bad("the alignment is too large") };
                self.data = base + data;
                for (key, n) in [("alignment", self.alignment), ("data_offset", data)] {
                    cx.ops.push(POp::Set { node: NodeTarget::SelfNode, path: vec![PV::Str(key)], value: PV::int(n) });
                }
                self.tensors_from_start();
            }
            TABLE => {
                c.name("a tensor's name is longer than 65535 bytes")?;
                let dims = c.u32()?;
                if dims > MAX_DIMS {
                    return bad("a tensor has more than 4 dimensions");
                }
                c.skip(dims * if c.wide { 8 } else { 4 } + 12)?;
                self.pos = c.at;
                self.done += 1;
            }
            TENSORS if self.done == self.count => return Ok(Some(self.end(cx, step))),
            TENSORS => self.tensor(cx, step, c)?,
            ITEMS => {
                if self.done == 0 && self.walk.is_none() {
                    let v = vec![("element_type", PV::Str(type_name(self.elem).unwrap_or(""))), ("count", PV::int(self.count))];
                    cx.ops.push(POp::Set { node: NodeTarget::SelfNode, path: Vec::new(), value: PV::map(v) });
                }
                if self.done == self.count {
                    return Ok(Some(Flow::Done(self.pos - step.input.span.offset)));
                }
                self.item(cx, step, c)?;
            }
            _ => return Err(Stop::Fail(ErrorCode::Internal, "unknown state")),
        }
        Ok(None)
    }

    fn header(&mut self, cx: &mut Cx, step: &mut Step, c: &mut Cur) -> Result<(), Stop> {
        if c.take(4)? != b"GGUF" {
            return Err(Stop::Fail(ErrorCode::Unsupported, "not a GGUF file"));
        }
        // The byte order is not stored: a version read the wrong way round has its low half zero.
        let v = c.take(4)?;
        (self.version, self.big) = match (number(v, false), number(v, true)) {
            (n @ 1..=3, _) => (n, false),
            (_, n @ 2..=3) => (n, true),
            _ => return Err(Stop::Fail(ErrorCode::Unsupported, "the version is not 1, 2 or 3")),
        };
        (c.big, c.wide) = (self.big, self.version > 1);
        (self.tensors, self.count) = (c.size()?, c.size()?);
        if self.tensors > MAX_COUNT || self.count > MAX_COUNT {
            return bad("more than 2^32 tensors or metadata keys");
        }
        let value = PV::map(vec![
            ("version", PV::int(self.version)),
            ("byte_order", PV::Str(if self.big { "big" } else { "little" })),
            ("tensor_count", PV::int(self.tensors)),
            ("metadata_count", PV::int(self.count)),
        ]);
        cx.ops.push(POp::Set { node: NodeTarget::SelfNode, path: Vec::new(), value });
        let local = cx.ops.len() as u64;
        cx.ops.push(POp::Add { local, parent: NodeTarget::SelfNode, kind: "array", span: None, value: PV::Str("metadata") });
        step.metadata = Some(NodeTarget::Local(local));
        self.phase = METADATA;
        self.pos = c.at;
        Ok(())
    }

    fn metadata(&mut self, cx: &mut Cx, step: &mut Step, c: &mut Cur) -> Result<(), Stop> {
        if let Some(mut w) = self.walk.take() {
            if let Err(stop) = w.run(c, &mut self.pos) {
                self.walk = Some(w);
                return Err(stop);
            }
            let length = self.pos - w.start;
            let v = vec![("type", PV::Str("array")), ("element_type", PV::Str(type_name(w.elem).unwrap_or(""))), ("count", PV::int(w.count))];
            let node = step.key(cx, &w.name, w.duplicate, v, w.start, length);
            if w.count > 0 {
                step.items(cx, self, node, w.elem, w.count, w.start, length);
            }
            self.done += 1;
            return Ok(());
        }
        let name = c.name("a metadata key is longer than 65535 bytes")?;
        let t = c.u32()?;
        let duplicate = self.seen.contains(&hash(name));
        let Some(type_name) = type_name(t) else { return Err(Stop::Fail(ErrorCode::Unsupported, "a metadata value has an unknown type")) };
        let mut value = vec![("type", PV::Str(type_name))];
        let (at, length) = match (t, scalar_size(t)) {
            (_, Some(size)) => {
                let at = c.at;
                let b = c.take(size)?;
                if name == b"general.alignment" && !duplicate {
                    let n = number(b, c.big);
                    if t == U32 && n.is_power_of_two() {
                        self.alignment = n;
                    } else {
                        cx.ops.push(POp::Error { node: NodeTarget::SelfNode, code: ErrorCode::Malformed, message: "general.alignment is not a u32 that is a power of two" });
                    }
                }
                value.push(("value", scalar(t, b, c.big)));
                (at, size)
            }
            (STRING, _) => {
                let (v, at, length) = text(cx, c)?;
                value.push(v);
                (at, length)
            }
            _ => {
                let (elem, count) = c.array()?;
                let Some(size) = scalar_size(elem) else {
                    self.seen.insert(hash(name));
                    self.pos = c.at;
                    self.walk = Some(Walk { stack: vec![(elem, count)], start: c.at, elem, count, name: name.to_vec(), duplicate });
                    return Ok(());
                };
                let (v, at, length) = scalars(c, elem, size, count)?;
                value.extend(v);
                (at, length)
            }
        };
        self.seen.insert(hash(name));
        step.key(cx, name, duplicate, value, at, length);
        self.pos = c.at;
        self.done += 1;
        Ok(())
    }

    /// The table has been read once, or as much of it as there is.
    fn tensors_from_start(&mut self) {
        (self.phase, self.count, self.done, self.pos) = (TENSORS, self.done, 0, self.table);
        self.seen.clear();
    }

    fn tensor(&mut self, cx: &mut Cx, step: &mut Step, c: &mut Cur) -> Result<(), Stop> {
        let name = c.name("")?;
        let n = c.u32()?.min(MAX_DIMS);
        let mut dims = Vec::new();
        for _ in 0..n {
            dims.push(c.size()?);
        }
        let (id, offset) = (c.u32()?, c.u64()?);
        let dtype = ggml(id);
        let mut error = None;
        let mut nbytes = None;
        match dtype {
            None => error = Some("the size of this ggml type is not known"),
            Some(_) if dims.is_empty() => error = Some("the tensor has no dimensions"),
            Some(t) if dims[0] % t.elements != 0 => error = Some("the first dimension is not a multiple of the block size"),
            Some(t) => {
                let blocks = if dims.contains(&0) { Some(0) } else { dims[1..].iter().try_fold(dims[0] / t.elements, |n, d| n.checked_mul(*d)) };
                nbytes = blocks.and_then(|n| n.checked_mul(t.bytes));
                if nbytes.is_none() {
                    error = Some("the tensor is too large");
                }
            }
        }
        let end = nbytes.and_then(|n| offset.checked_add(n)).filter(|e| self.data.checked_add(*e).is_some());
        if nbytes.is_some() && end.is_none() {
            error = Some("the tensor's offset is too large");
        } else if offset % self.alignment != 0 {
            error.get_or_insert("the offset is not a multiple of the alignment");
        } else if self.next != u64::MAX && offset != self.next {
            error.get_or_insert("the data does not begin where that of the tensor before it ends");
        }
        if name.len() as u64 > MAX_NAME {
            error.get_or_insert("the name is longer than 63 bytes");
        }
        if !self.seen.insert(hash(name)) {
            error.get_or_insert("the name is there more than once");
        }
        self.next = end.and_then(|e| round_up(e, self.alignment)).unwrap_or(u64::MAX);
        self.top = end.map_or(u64::MAX, |e| self.top.max(e));

        let list = |d: &mut dyn Iterator<Item = &u64>| PV::List(d.map(|d| PV::int(*d)).collect());
        let mut v = vec![("name", cx.pool.text(name))];
        if let Some(t) = dtype {
            v.push(("dtype", PV::Str(t.name)));
        }
        v.push(("ggml_type", PV::int(id)));
        v.push(("dims", list(&mut dims.iter())));
        v.push(("shape", list(&mut dims.iter().rev())));
        v.push(("offset", PV::int(offset)));
        v.push(("nbytes", nbytes.map_or(PV::Null, PV::int)));
        if let Some(e) = error {
            v.push(("error", PV::Str(e)));
        }
        let span = end.zip(nbytes).filter(|_| !self.cut).map(|(_, n)| step.span(self.data + offset, n));
        let local = cx.ops.len() as u64;
        cx.ops.push(POp::Add { local, parent: NodeTarget::SelfNode, kind: "tensor", span, value: PV::map(v) });
        if self.cut {
            cx.ops.push(POp::Error { node: NodeTarget::Local(local), code: ErrorCode::Truncated, message: "the file ends before the tensor data" });
        }
        self.pos = c.at;
        self.done += 1;
        Ok(())
    }

    /// All the tensors are there: does the file end where their data does?
    fn end(&self, cx: &mut Cx, step: &Step) -> Flow {
        if self.cut {
            return Flow::Fail(ErrorCode::Truncated, "the file ends inside the table of tensors");
        }
        let span = step.input.span;
        let mut error = |code, message| cx.ops.push(POp::Error { node: NodeTarget::SelfNode, code, message });
        // Writers disagree on whether padding follows the last tensor, or a table without tensors.
        let top = if self.top == u64::MAX { None } else { self.data.checked_add(self.top) };
        let padded = top.and_then(|t| round_up(t - span.offset, self.alignment)).map(|n| n.saturating_add(span.offset));
        if let (Some(end), Some(top)) = (known_end(step.input), top) {
            if top > end {
                error(ErrorCode::Truncated, "tensor data extends past the end of the file");
            } else if padded.is_some_and(|p| p < end) {
                error(ErrorCode::Malformed, "bytes after the last tensor");
            }
        }
        Flow::Done(top.map_or(span.length, |t| (t - span.offset).min(span.length)))
    }

    /// An item of an array of strings or arrays.
    fn item(&mut self, cx: &mut Cx, step: &mut Step, c: &mut Cur) -> Result<(), Stop> {
        if let Some(mut w) = self.walk.take() {
            if let Err(stop) = w.run(c, &mut self.pos) {
                self.walk = Some(w);
                return Err(stop);
            }
            step.items(cx, self, NodeTarget::SelfNode, w.elem, w.count, w.start, self.pos - w.start);
            self.done += 1;
            return Ok(());
        }
        let (kind, value, at, length) = if self.elem == STRING {
            let (v, at, length) = text(cx, c)?;
            ("string", if v.0 == "value" { v.1 } else { PV::map(vec![v]) }, at, length)
        } else {
            let (elem, count) = c.array()?;
            let Some(size) = scalar_size(elem) else {
                self.pos = c.at;
                self.walk = Some(Walk { stack: vec![(elem, count)], start: c.at, elem, count, name: Vec::new(), duplicate: false });
                return Ok(());
            };
            let (v, at, length) = scalars(c, elem, size, count)?;
            ("scalars", PV::map(v), at, length)
        };
        let local = cx.ops.len() as u64;
        cx.ops.push(POp::Add { local, parent: NodeTarget::SelfNode, kind, span: Some(step.span(at, length)), value });
        self.pos = c.at;
        self.done += 1;
        Ok(())
    }

    /// The node ends inside a record.
    fn cut(&mut self) -> Option<Flow> {
        let message = match self.phase {
            HEADER => "the file ends inside the header",
            METADATA => "the file ends inside the metadata",
            TABLE => {
                self.cut = true;
                self.tensors_from_start();
                return None;
            }
            _ => "the array ends inside an item",
        };
        Some(Flow::Fail(ErrorCode::Truncated, message))
    }
}

impl Gguf {
    fn advance(cx: &mut Cx, st: &mut St, input: &Input) -> Flow {
        let span = input.span;
        let end = span.offset + span.length;
        let ask = |st: &St| Flow::Wait(vec![PReq::Bytes { id: R_BYTES, ranges: vec![Range { source: span.source, offset: st.pos, length: st.win.min(end - st.pos) }] }]);
        let (data, base, short) = match input.windows.first() {
            Some(w) => (w.data, w.range.offset, (w.data.len() as u64) < w.range.length),
            None if st.pos < end => return ask(st),
            None => (&[][..], st.pos, false),
        };
        // The source can end before the node does.
        let end_here = if short { base + data.len() as u64 } else { end };
        let mut step = Step { input, metadata: None };
        for _ in 0..input.budget.substeps.clamp(1, RECORDS_PER_STEP) {
            if st.pos < base {
                return ask(st); // the table, once more
            }
            let mut c = Cur { data, base, at: st.pos, end: end_here.max(st.pos), big: st.big, wide: st.version != 1 };
            let stop = match st.record(cx, &mut step, &mut c) {
                Ok(None) => continue,
                Ok(Some(flow)) => return flow,
                Err(stop) => stop,
            };
            match stop {
                Stop::More => {
                    // A record that does not fit needs a larger window; the others are read in larger steps too.
                    let limit = if st.pos == base { MAX_WINDOW } else { WINDOW };
                    st.win = (st.win * 2).min(limit).max(st.win);
                    return ask(st);
                }
                Stop::Cut => {
                    if let Some(flow) = st.cut() {
                        return flow;
                    }
                }
                Stop::Fail(code, message) => return Flow::Fail(code, message),
            }
        }
        Flow::Again
    }
}

impl Plugin for Gguf {
    fn manifest() -> Manifest<'static> {
        Manifest {
            id: "gguf",
            version: "0.1.0",
            kind: Kind::Native,
            abi_version: 1,
            architecture: None,
            roles: vec![Role::Parser],
            identification: Identification {
                extensions: vec![".gguf"],
                magic: vec![(0, b"GGUF")],
                rank: Rank::Magic,
                supersedes: vec![],
                load_policy: LoadPolicy::Full,
                claims: vec![Claim {
                    anchor: "*.gguf",
                    members: vec![],
                    required: vec![],
                    parts: Some(Parts { name: "-#####-of-#####.gguf", number: "split.no", first: 0, count: "split.count" }),
                    tree: None,
                }],
                container: None,
            },
            profiles: vec![],
            unipath_drivers: vec!["ns+gguf"],
            value_layout_cddl: None,
            runtime_requirements: vec![],
            inputs: 1,
            takes: vec![],
        }
    }

    fn new() -> Self {
        Gguf::default()
    }

    fn step<'a>(&'a mut self, input: &'a Input<'a>) -> Output<'a> {
        self.live.step(input, |cx, st| Self::advance(cx, st, input))
    }
}

export_plugin!(pparse_plugin_v1_gguf, Gguf);
