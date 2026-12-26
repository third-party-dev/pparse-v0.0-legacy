//! The parser for files of Lua Torch (`.t7`): objects that contain and point to each other, in binary of either byte order or as text.
//! Format notes: `packages/thirdparty_pparse/docs/formats/FORMAT-torch.md`.
//!
//! The root is `{encoding, byte_order, value}`. Each object is a child of the root, in the order of the file, with the `id` that the file gives it and a `name`, the way to it (`modules.1.weight`):
//! `table` and `list` `{count}`, `object` `{class, version, fields}`, `tensor` `{class, version, dtype, shape, strides, storage_offset, storage}`, `storage` `{class, version, dtype, size, nbytes}` and `function`
//! `{size, upvalues}`; the spans of the last two are their data. What a table or a list has is in its `item` children, `{key, value}`. A value that is an object is `{ref: id}`.
//! The numbers of a storage in a text file are text, but for bytes; its value has `text: true` then, and it has an `array` of the numbers, a thunk of
//! this parser: `int` and `float` leaves, each with its word as its span. Whether a word is an integer is what it looks like, not the type of the storage.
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

const NIL: i64 = 0;
const NUMBER: i64 = 1;
const STRING: i64 = 2;
const TABLE: i64 = 3;
const TORCH: i64 = 4;
const BOOLEAN: i64 = 5;
/// The last of the three tags of functions.
const FUNCTION: i64 = 8;
const MAX_NAME: i64 = 1024;
const MAX_RANK: i64 = 255;
/// A longer text is not in the value of an item.
const MAX_STRING: u64 = 1 << 20;
const MAX_DEPTH: usize = 1 << 16;
/// What is deeper has no name.
const MAX_PATH: usize = 512;
const SCAN: u64 = 1 << 20;
/// The elements of `torch.<name>Tensor`, but for `Long`, which is as wide as in the program that wrote the file.
const TYPES: [(&[u8], &str, u64); 9] =
    [(b"Byte", "U8", 1), (b"Char", "I8", 1), (b"Short", "I16", 2), (b"Int", "I32", 4), (b"Long", "I64", 8), (b"Half", "F16", 2), (b"Float", "F32", 4), (b"Double", "F64", 8), (b"", "F32", 4)];

/// What is open. `left`: how many values; `node`: which child of the root it is; `key`: the object that is the key of the next value, or how many values of a list there were.
struct Frame {
    how: u64,
    left: u64,
    node: u64,
    key: u64,
    path: Vec<u8>,
}

/// A value of its own, as the fields of an object.
const ONE: u64 = 0;
const PAIRS: u64 = 1;
const ITEMS: u64 = 2;
/// The table with the fields of an object, which has the name already.
const FIELDS: u64 = 3;

/// `order`: 0 not known yet, 1 text, 2 little endian, 3 big endian. `long`: 0 as long as nothing has said how many bytes one has. `seen`: the highest id. `scan`: where the parser looks for the end of a line.
#[derive(Default)]
struct St {
    at: u64,
    order: u64,
    long: u64,
    seen: u64,
    nodes: u64,
    scan: u64,
    stack: Vec<Frame>,
}

impl State for St {
    fn decode(v: &Value, _: Span) -> Option<St> {
        if *v == Value::Null {
            return Some(St::default());
        }
        let mut r = StateReader::new(v, "t")?;
        let mut st = St { at: r.u64()?, order: r.u64()?, long: r.u64()?, seen: r.u64()?, nodes: r.u64()?, scan: r.u64()?, stack: Vec::new() };
        for v in r.list()? {
            let mut r = StateReader::new(v, "f")?;
            st.stack.push(Frame { how: r.u64()?, left: r.u64()?, node: r.u64()?, key: r.u64()?, path: r.bytes()?.to_vec() });
        }
        Some(st)
    }
    fn encode(&self, pool: &mut Pool) -> PV {
        let stack = self.stack.iter().map(|f| PV::List(vec![PV::Str("f"), PV::int(f.how), PV::int(f.left), PV::int(f.node), PV::int(f.key), pool.bytes(&f.path)])).collect();
        PV::List(vec![PV::Str("t"), PV::int(self.at), PV::int(self.order), PV::int(self.long), PV::int(self.seen), PV::int(self.nodes), PV::int(self.scan), PV::List(stack)])
    }
}

/// Reads one thing after another.
struct Cur<'f, 'r> {
    f: &'f File<'r>,
    at: u64,
    order: u64,
    long: u64,
}

enum Val {
    Plain(PV),
    /// A text: where it is, and how long.
    Text(u64, u64),
    /// The tag and the id.
    Object(i64, u64),
}

impl<'f> Cur<'f, '_> {
    fn ascii(&self) -> bool {
        self.order == 1
    }
    /// A number on a line of its own.
    fn word(&mut self) -> Result<&'f str, Stop> {
        let Some(b) = self.f.until(self.at, b'\n', 64)? else {
            return bad("a number is too long");
        };
        self.at += b.len() as u64 + 1;
        Ok(core::str::from_utf8(b).unwrap_or("").trim())
    }
    fn wide(&mut self, width: u64) -> Result<i64, Stop> {
        let b = self.f.get(self.at, width)?;
        let n = if self.order == 3 { b.iter().fold(0, |n, c| n << 8 | u64::from(*c)) } else { b.iter().rfold(0, |n, c| n << 8 | u64::from(*c)) };
        self.at += width;
        Ok(if width == 4 { (n as u32 as i32).into() } else { n as i64 })
    }
    fn int(&mut self) -> Result<i64, Stop> {
        if self.ascii() { self.word()?.parse().or_else(|_| bad("a word is not a number")) } else { self.wide(4) }
    }
    fn number(&mut self) -> Result<PV, Stop> {
        let x = if self.ascii() {
            match self.word()? {
                s if s.ends_with("nan") => f64::NAN,
                s => s.parse().or_else(|_| bad("a word is not a number"))?,
            }
        } else {
            f64::from_bits(self.wide(8)? as u64)
        };
        // Lua has only one type of numbers.
        let whole = x as i64;
        Ok(if whole as f64 == x && whole.unsigned_abs() < 1 << 53 { PV::Int(whole.into()) } else { PV::Float64(x.to_bits()) })
    }
    fn longs(&mut self, n: u64) -> Result<Vec<i64>, Stop> {
        if n == 0 {
            return Ok(Vec::new());
        }
        if !self.ascii() {
            let width = if self.long == 4 { 4 } else { 8 };
            return (0..n).map(|_| self.wide(width)).collect();
        }
        let Some(b) = self.f.until(self.at, b'\n', 24 * n + 2)? else {
            return bad("a line of numbers is too long");
        };
        self.at += b.len() as u64 + 1;
        match core::str::from_utf8(b).ok().and_then(|s| s.split_ascii_whitespace().map(|w| w.parse().ok()).collect::<Option<Vec<i64>>>()) {
            Some(v) if v.len() as u64 == n => Ok(v),
            _ => bad("a line does not have as many numbers as it should"),
        }
    }
    /// Passes over `n` bytes, which have a line end after them in a text file. Returns where they are.
    fn skip(&mut self, n: u64) -> Result<u64, Stop> {
        let at = self.at;
        let all = n.saturating_add((self.ascii() && n > 0).into());
        self.f.has(at, all)?;
        if all > n && self.f.get(at + n, 1)? != b"\n" {
            return bad("something is not as long as it says");
        }
        self.at += all;
        Ok(at)
    }
    fn name(&mut self) -> Result<&'f [u8], Stop> {
        let n = self.int()?;
        if !(1..=MAX_NAME).contains(&n) {
            return bad("the name of a class cannot be right");
        }
        let at = self.skip(n as u64)?;
        Ok(self.f.get(at, n as u64)?)
    }
    fn value(&mut self) -> Result<Val, Stop> {
        Ok(match self.int()? {
            NIL => Val::Plain(PV::Null),
            NUMBER => Val::Plain(self.number()?),
            BOOLEAN => Val::Plain(PV::Bool(self.int()? != 0)),
            STRING => {
                let n = self.int()?;
                if n < 0 {
                    return bad("the length of a text is negative");
                }
                let at = self.skip(n as u64)?;
                Val::Text(at, n as u64)
            }
            tag @ TABLE..=FUNCTION => match u64::try_from(self.int()?) {
                Ok(id) if id > 0 => Val::Object(tag, id),
                _ => bad("the number of an object cannot be right")?,
            },
            _ => bad("nothing begins with this number")?,
        })
    }
    /// A file does not say how long a `long` is. What comes after those of a tensor has to be its storage, and a storage has to be in the file. `extra`: the dimensions of the tensor, or the
    /// size of an element.
    fn settle(&mut self, tensor: bool, extra: u64, seen: u64) -> Result<(), Stop> {
        if self.ascii() || self.long != 0 {
            return Ok(());
        }
        if !tensor {
            if self.f.end().saturating_sub(self.at) >= 8 {
                let (narrow, wide) = (Cur { ..*self }.wide(4)?, Cur { ..*self }.wide(8)?);
                let left = (self.f.end() - self.at - 8) as i64;
                let fits = |n: i64, left: i64| n.checked_mul(extra as i64).is_some_and(|n| (0..=left).contains(&n));
                if !fits(wide, left) && narrow > 0 && narrow != wide && fits(narrow, left + 4) {
                    self.long = 4;
                }
            }
            return Ok(());
        }
        for width in [8, 4] {
            let at = self.at + width * (2 * extra + 1);
            let mut c = Cur { at, ..*self };
            let b = self.f.up_to(at, 16)?;
            if b.len() < 8 {
                continue;
            }
            let (tag, id) = (c.wide(4)?, c.wide(4)?);
            if tag == TORCH && ((id > 0 && id as u64 <= seen) || (b.len() == 16 && &b[12..14] == b"V ")) {
                self.long = width;
                return Ok(());
            }
        }
        // It can be nil that ends the file.
        let last = self.at + 8 * (2 * extra + 1);
        let b = self.f.up_to(last, 16)?;
        if b.len() < 16 && !b.starts_with(&[0; 4]) { Err(Stop::Miss(Miss::Cut)) } else { Ok(()) }
    }
}

impl Val {
    fn show(&self, f: &File, out: &mut Out) -> Result<PV, Stop> {
        Ok(match self {
            Val::Plain(v) => v.clone(),
            Val::Text(_, n) if *n > MAX_STRING => PV::map(vec![("length", PV::int(*n))]),
            Val::Text(at, n) => out.text(f.get(*at, *n)?),
            Val::Object(_, id) => PV::map(vec![("ref", PV::int(*id))]),
        })
    }
    /// What a key adds to the names.
    fn label(&self, f: &File) -> Result<Vec<u8>, Stop> {
        Ok(match self {
            Val::Plain(PV::Int(n)) => [if *n < 0 { &b"-"[..] } else { b"" }, &digits(n.unsigned_abs() as u64)].concat(),
            Val::Plain(PV::Bool(b)) => if *b { b"true".to_vec() } else { b"false".to_vec() },
            Val::Plain(_) => b"?".to_vec(),
            Val::Text(at, n) => f.get(*at, (*n).min(MAX_PATH as u64 + 1))?.to_vec(),
            Val::Object(_, id) => [b"[", &digits(*id)[..], b"]"].concat(),
        })
    }
}

/// `torch.CudaIntStorage` is (true, "I32", 4). A plain `torch.Tensor` is in no file.
fn array(class: &[u8]) -> Option<(bool, &'static str, u64)> {
    let name = class.strip_prefix(b"torch.")?;
    let (name, storage) = match name.strip_suffix(b"Tensor") {
        Some(name) => (name, false),
        None => (name.strip_suffix(b"Storage")?, true),
    };
    let kind = name.strip_prefix(b"Cuda").or(name.strip_prefix(b"Cl")).unwrap_or(name);
    let t = TYPES.iter().find(|t| t.0 == kind)?;
    (!name.is_empty()).then_some((storage, t.1, t.2))
}

/// Names with points between them.
fn class(b: &[u8]) -> bool {
    b.split(|c| *c == b'.').all(|w| w.first().is_some_and(|c| c.is_ascii_alphabetic() || *c == b'_') && w.iter().all(|c| c.is_ascii_alphanumeric() || matches!(c, b'_' | b'-')))
}

fn join(path: &[u8], label: &[u8]) -> Vec<u8> {
    if path.len() + label.len() > MAX_PATH { vec![0; MAX_PATH + 1] } else if path.is_empty() { label.to_vec() } else { [path, b".", label].concat() }
}

impl St {
    fn begin(&mut self, f: &File, out: &mut Out) -> Result<(), Stop> {
        let head = f.get(0, 2)?;
        let order = if head[0].is_ascii_digit() && head[1] == b'\n' {
            1
        } else if f.u32(0)? <= FUNCTION as u64 {
            2
        } else if f.get(0, 4)?.starts_with(&[0; 3]) && f.get(3, 1)?[0] <= FUNCTION as u8 {
            3
        } else {
            return bad("it does not begin as a file of Lua Torch");
        };
        let v = Cur { f, at: 0, order, long: 0 }.value()?;
        let mut value = vec![("encoding", PV::Str(if order == 1 { "text" } else { "binary" }))];
        if order > 1 {
            value.push(("byte_order", PV::Str(if order == 2 { "little" } else { "big" })));
        }
        value.push(("value", v.show(f, out)?));
        out.root(PV::map(value));
        self.order = order;
        self.stack.push(Frame { how: ONE, left: 1, node: 0, key: 0, path: Vec::new() });
        Ok(())
    }

    /// The object that begins after its id: a node for it, and what is open then. None: it is not known yet how long it is.
    fn object(&mut self, c: &mut Cur, out: &mut Out, start: u64, tag: i64, id: u64, path: Vec<u8>, named: bool) -> Result<Option<Frame>, Stop> {
        let mut value = vec![("id", PV::int(id))];
        if named && !path.is_empty() && path.len() <= MAX_PATH {
            value.push(("name", out.text(&path)));
        }
        let mut open = Frame { how: ONE, left: 1, node: self.nodes, key: 0, path };
        let (mut place, mut words) = (None, None);
        let kind = match tag {
            TABLE => {
                let n = c.int()?;
                if n < 0 {
                    return bad("the size of a table is negative");
                }
                value.push(("count", PV::Int(n.into())));
                (open.how, open.left) = (PAIRS, n as u64);
                "table"
            }
            TORCH => {
                let (mut version, mut name) = (0, c.name()?);
                if let Some(n) = name.strip_prefix(b"V ") {
                    let Some(n) = core::str::from_utf8(n).ok().and_then(|n| n.trim().parse::<i32>().ok()) else {
                        return bad("the version of an object is not a number");
                    };
                    (version, name) = (n, c.name()?);
                }
                if !class(name) {
                    return bad("the name of a class cannot be right");
                }
                value.extend([("class", out.text(name)), ("version", PV::Int(version.into()))]);
                match array(name) {
                    None if name == b"tds.Hash" || name == b"tds.Vec" => {
                        c.settle(false, 1, self.seen)?;
                        let n = c.longs(1)?[0];
                        if n < 0 {
                            return bad("the size of a table is negative");
                        }
                        value.push(("count", PV::Int(n.into())));
                        (open.how, open.left) = (if name == b"tds.Hash" { PAIRS } else { ITEMS }, n as u64);
                        if open.how == PAIRS { "table" } else { "list" }
                    }
                    None => {
                        value.push(("fields", Cur { ..*c }.value()?.show(c.f, out)?));
                        open.how = FIELDS;
                        "object"
                    }
                    Some((true, mut dtype, mut width)) => {
                        c.settle(false, width, self.seen)?;
                        if c.long == 4 && name.ends_with(b"LongStorage") {
                            (dtype, width) = ("I32", 4);
                        }
                        let Some(size) = u64::try_from(c.longs(1)?[0]).ok().filter(|n| n.checked_mul(width).is_some()) else {
                            return bad("the size of a storage cannot be right");
                        };
                        // Bytes are the same in a text file.
                        let text = c.ascii() && width > 1;
                        let nbytes = match text && size > 0 {
                            true => match self.line(c.f, c.at, size)? {
                                Some(n) => n,
                                None => return Ok(None),
                            },
                            false => size * width,
                        };
                        place = Some((c.skip(nbytes)?, nbytes));
                        value.extend([("dtype", PV::Str(dtype)), ("size", PV::int(size)), ("nbytes", PV::int(nbytes))]);
                        if text {
                            value.push(("text", PV::Bool(true)));
                            words = place;
                        }
                        open.left = 0;
                        "storage"
                    }
                    Some((false, dtype, _)) => {
                        let rank = c.int()?;
                        if !(0..=MAX_RANK).contains(&rank) {
                            return bad("the number of dimensions cannot be right");
                        }
                        c.settle(true, rank as u64, self.seen)?;
                        let (shape, strides, first) = (c.longs(rank as u64)?, c.longs(rank as u64)?, c.longs(1)?[0]);
                        if shape.iter().any(|n| *n < 0) {
                            return bad("the dimensions of a tensor cannot be right");
                        }
                        let ints = |v: Vec<i64>| PV::List(v.into_iter().map(|n| PV::Int(n.into())).collect());
                        // The first element has the number 1 in Lua.
                        value.extend([("dtype", PV::Str(dtype)), ("shape", ints(shape)), ("strides", ints(strides)), ("storage_offset", PV::Int(i128::from(first) - 1))]);
                        value.push(("storage", Cur { ..*c }.value()?.show(c.f, out)?));
                        open.path = join(&open.path, b"storage");
                        "tensor"
                    }
                }
            }
            _ => {
                let Ok(n) = u64::try_from(c.int()?) else {
                    return bad("the size of a function is negative");
                };
                place = Some((c.skip(n)?, n));
                value.push(("size", PV::int(n)));
                value.push(("upvalues", Cur { ..*c }.value()?.show(c.f, out)?));
                open.path = join(&open.path, b"upvalues");
                "function"
            }
        };
        let node = out.add(NodeTarget::SelfNode, kind, Some(place.unwrap_or((start, c.at - start))), PV::map(value));
        if let Some((at, n)) = words {
            let local = out.cx.ops.len() as u64;
            let span = out.place(at, n);
            out.cx.ops.push(POp::Thunk { local, parent: node, parser: "torch7".into(), fixed: PFixed::Value(PV::Str(NUMBERS)), init: PV::Null, span, required: false, kind: Some("array") });
        }
        Ok(Some(open))
    }

    /// The child of the root with this number. Only one of an earlier output has to be named in this one. `more`: one was added that `nodes` does not count yet.
    fn child(&self, out: &mut Out, node: u64, more: bool) -> NodeTarget {
        let added = |op: &&POp| matches!(op, POp::Add { parent: NodeTarget::SelfNode, .. });
        let before = self.nodes + u64::from(more) - out.cx.ops.iter().filter(added).count() as u64;
        if let Some(POp::Add { local, .. }) = node.checked_sub(before).and_then(|n| out.cx.ops.iter().filter(added).nth(n as usize)) {
            return NodeTarget::Local(*local);
        }
        let local = out.cx.ops.len() as u64;
        out.cx.ops.push(POp::At { local, parent: NodeTarget::SelfNode, ordinal: node });
        NodeTarget::Local(local)
    }

    /// How long the line with these numbers is. Each has a digit and something after it.
    fn line(&mut self, f: &File, at: u64, numbers: u64) -> Result<Option<u64>, Stop> {
        let from = self.scan.max(at.saturating_add(2 * numbers - 1));
        let b = f.up_to(from, SCAN)?;
        if let Some(n) = b.iter().position(|c| *c == b'\n') {
            return Ok(Some(from + n as u64 - at));
        }
        if (b.len() as u64) < SCAN {
            return Err(Stop::Miss(Miss::Cut));
        }
        self.scan = from + SCAN;
        Ok(None)
    }
}

impl Walk for St {
    const CUT: &'static str = "the file ends inside an object";

    fn next(&mut self, f: &File, out: &mut Out) -> Result<bool, Stop> {
        if self.order == 0 {
            return self.begin(f, out).map(|()| false);
        }
        while self.stack.last().is_some_and(|t| t.left == 0) {
            self.stack.pop();
        }
        let Some(top) = self.stack.last() else {
            let left = f.end().saturating_sub(self.at);
            if left > 0 {
                out.add(NodeTarget::SelfNode, "rest", Some((self.at, left)), PV::Null);
            }
            return Ok(true);
        };
        f.near(self.at, 1, 4096)?;
        let mut c = Cur { f, at: self.at, order: self.order, long: self.long };
        let (how, node, before) = (top.how, top.node, top.key);
        let (mut item, mut label, mut opened, mut start) = (Vec::new(), Vec::new(), None, c.at);
        let first = start;
        if how == PAIRS {
            let key = if before == 0 { c.value()? } else { Val::Object(TABLE, before) };
            label = key.label(f)?;
            item.push(("key", key.show(f, out)?));
            if let Val::Object(tag, id) = key {
                if id > self.seen {
                    label.splice(0..0, *b"key");
                    opened = Some((tag, id));
                }
            }
        } else if how == ITEMS {
            label = digits(before + 1);
        }
        let is_key = opened.is_some();
        if !is_key {
            start = c.at;
            let value = c.value()?;
            item.push(("value", value.show(f, out)?));
            opened = if let Val::Object(tag, id) = value { Some((tag, id)).filter(|v| v.1 > self.seen) } else { None };
        }
        let path = if matches!(how, PAIRS | ITEMS) { join(&top.path, &label) } else { top.path.clone() };
        let (head, mut open) = (c.at, None);
        if let Some((tag, id)) = opened {
            if self.stack.len() >= MAX_DEPTH {
                return Err(Stop::Bad(ErrorCode::Limit, "the objects are too deep in each other"));
            }
            open = self.object(&mut c, out, start, tag, id, path, how != FIELDS)?;
            if open.is_none() {
                return Ok(false);
            }
            self.seen = id;
        }
        if !is_key && matches!(how, PAIRS | ITEMS) {
            let parent = self.child(out, node, open.is_some());
            out.add(parent, "item", Some((first, head - first)), PV::map(item));
        }
        if let Some(top) = self.stack.last_mut() {
            top.left -= u64::from(!is_key);
            top.key = match how {
                PAIRS if is_key => opened.map_or(0, |v| v.1),
                ITEMS => before + 1,
                _ => 0,
            };
        }
        self.nodes += u64::from(open.is_some());
        self.stack.extend(open);
        (self.at, self.long, self.scan) = (c.at, c.long, 0);
        Ok(false)
    }
}

/// The fixed state of the numbers of a storage in a text file.
const NUMBERS: &str = "numbers";
/// The words of numbers that one record reads.
const WORDS: u64 = 1024;
const MAX_WORD: u64 = 64;

/// The numbers of a storage in a text file: where the next word is.
#[derive(Default)]
struct Numbers {
    at: u64,
}

impl State for Numbers {
    fn decode(v: &Value, _: Span) -> Option<Numbers> {
        match v {
            Value::Null => Some(Numbers::default()),
            Value::Int(n) => Some(Numbers { at: u64::try_from(*n).ok()? }),
            _ => None,
        }
    }
    fn encode(&self, _: &mut Pool) -> PV {
        PV::int(self.at)
    }
}

impl Walk for Numbers {
    const CUT: &'static str = "the file ends inside the numbers of a storage";

    fn next(&mut self, f: &File, out: &mut Out) -> Result<bool, Stop> {
        let length = out.span.length;
        let b = f.get(self.at, (WORDS * MAX_WORD).min(length - self.at))?;
        let (mut i, mut words, mut done) = (0, 0, 0);
        while words < WORDS {
            while b.get(i).is_some_and(u8::is_ascii_whitespace) {
                i += 1;
            }
            done = i;
            let first = i;
            while b.get(i).is_some_and(|c| !c.is_ascii_whitespace()) {
                i += 1;
            }
            if i - first > MAX_WORD as usize {
                return bad("a number is too long");
            }
            if i == first || i == b.len() && self.at + (i as u64) < length {
                break; // the end, or a word that goes on in the next record
            }
            let word = core::str::from_utf8(&b[first..i]).unwrap_or("");
            let (value, kind) = match word.parse::<i64>() {
                Ok(n) => (PV::Int(n.into()), "int"),
                Err(_) => match word.parse::<f64>() {
                    Ok(x) => (PV::Float64(x.to_bits()), "float"),
                    Err(_) if word.ends_with("nan") => (PV::Float64(f64::NAN.to_bits()), "float"),
                    Err(_) => return bad("a word is not a number"),
                },
            };
            out.add(NodeTarget::SelfNode, kind, Some((self.at + first as u64, (i - first) as u64)), value);
            (words, done) = (words + 1, i);
        }
        self.at += done as u64;
        Ok(self.at >= length)
    }
}

const CLASSES: [&[u8]; 7] = [b"torch.", b"nn.", b"cudnn.", b"nngraph.", b"graph.", b"tds.", b"V "];

/// The first object: a class whose name is known or in a package, or a table with a key that a table begins with. A table alone says little, so the name of the file has to agree.
fn is(b: &[u8], name: &str) -> bool {
    let named = [".t7", ".th7", ".net", ".dat", ".t7b"].iter().any(|e| name.ends_with(e));
    if b.first().is_some_and(u8::is_ascii_digit) {
        let mut lines = b.split(|c| *c == b'\n');
        let head = [lines.next(), lines.next(), lines.next(), lines.next()].map(Option::unwrap_or_default);
        return head[1] == b"1" && ((head[0] == b"4" && CLASSES.iter().any(|c| head[3].starts_with(c))) || (head[0] == b"3" && named && !head[2].is_empty() && head[2].iter().all(u8::is_ascii_digit)));
    }
    [false, true].iter().any(|big| {
        let word = |at: usize| b.get(at..).and_then(|b| b.first_chunk::<4>()).map_or(0, |c| if *big { u32::from_be_bytes(*c) } else { u32::from_le_bytes(*c) });
        let (tag, id, size) = (word(0), word(4), word(8));
        id == 1 && ((tag == 4 && size <= 256 && b.len() > 12 && CLASSES.iter().any(|c| b[12..].starts_with(c))) || (tag == 3 && named && (1..1 << 28).contains(&size) && (1..=5).contains(&word(12))))
    })
}

#[derive(Default)]
pub struct Torch7 {
    walker: Walker<St>,
    /// Of the numbers of a storage in a text file, when the fixed state says so.
    numbers: Option<Walker<Numbers>>,
}

impl Plugin for Torch7 {
    fn manifest() -> Manifest<'static> {
        Manifest {
            id: "torch7",
            version: "0.1.0",
            kind: Kind::Native,
            abi_version: 1,
            architecture: None,
            roles: vec![Role::Parser],
            identification: Identification {
                extensions: vec![".t7", ".th7"],
                magic: vec![],
                rank: Rank::Structure,
                supersedes: vec![],
                load_policy: LoadPolicy::Full,
                claims: vec![],
                container: Some(Container { enumerates: true, random_access: false }),
            },
            profiles: vec![],
            unipath_drivers: vec!["ns+torch7"],
            value_layout_cddl: None,
            runtime_requirements: vec![],
            inputs: 1,
            takes: vec![],
        }
    }

    fn new() -> Self {
        Torch7::default()
    }

    fn probe(&mut self, name: &str, input: &Input) -> Probe {
        probe_head(input, 256, |b| Probe::Is(is(b, name)))
    }

    /// Fixed state: null for a file, `"numbers"` for the numbers of a storage.
    fn fixed(&mut self, value: &Value<'_>) -> Result<(), StepError<'static>> {
        self.numbers = matches!(value, Value::Text(t) if *t == NUMBERS).then(Walker::default);
        Ok(())
    }

    fn step<'a>(&'a mut self, input: &'a Input<'a>) -> Output<'a> {
        match &mut self.numbers {
            Some(w) => w.step(input),
            None => self.walker.step(input),
        }
    }
}

export_plugin!(pparse_plugin_v1_torch7, Torch7);
