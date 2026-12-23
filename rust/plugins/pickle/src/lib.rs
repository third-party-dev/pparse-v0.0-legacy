//! The pickle parser plugin (M3 stage 4): protocols 0 to 5, nothing is imported or executed.
//!
//! Two views of one stream, built in one pass:
//! * `op` children of the root, one per opcode in file order (value: `{op, pos, arg}`; `arg` is the decoded
//!   argument: integers, floats, text or bytes up to 4 KiB; larger payloads have `{len}` and no `arg`), with
//!   exact spans.
//! * a final `value` child, whose one child is the object the stream builds, computed by a symbolic stack
//!   machine over the opcodes. The root's value is `{protocol}`.
//!
//! The object is a tree that `deref` reads (spec/step-contract.md, "Reading trees"):
//! * a dict is an `object`: its `member` nodes have the key as their value (a tuple key as a list);
//! * everything else that has parts is an `array`. The node's value says what it is: null for a list, or
//!   `"tuple"`, `"set"`, `"frozenset"`, `"call"` (REDUCE/INST/OBJ: function, arguments), `"newobj"` (NEWOBJ
//!   and NEWOBJ_EX: class, arguments, keyword arguments), `"build"` (object, state), `"persid"` (the
//!   persistent id). When parts are missing it is `{type, elided: count}`;
//! * the leaves are `none bool int float string bytes bytearray`, `global {module, name}` and `ext`. Text and
//!   bytes over 1 KiB stay in the file: their value is a span. `elided` stands for an item that was dropped.
//!
//! A parent that wants the object only gives the fixed state `{ops: false}`: then the root has the object as its one child, so it is
//! the content of the node the pickle was read from, and there are no `op` nodes. `max_items`, `max_children` and
//! `max_nodes` set how many items the machine keeps, how many of them in one container, and how many nodes
//! the object may have (an item that is shared is there once for each place it is used).
//!
//! The machine lives in the plugin until STOP, since later opcodes change earlier items; then the tree is
//! sent over as many steps as it takes. A stream that ends before STOP has no object and the root gets a
//! `truncated` error.
#![cfg_attr(target_arch = "wasm32", no_std)]
#![deny(unsafe_code)]

extern crate alloc;

mod state;
mod tree;

use alloc::vec;
use alloc::vec::Vec;
use pparse_sdk::cbor::Value;
use pparse_sdk::live::{Cx, Flow, Live};
use pparse_sdk::msg::*;
use pparse_sdk::pool::*;
use pparse_sdk::{Plugin, Probe, export_plugin};
use state::{ELIDED, It, Limits, MARK, St};
use tree::{At, Emit, Frame};

const MAX_TEXT: usize = 1024;
const ARG_KEEP: usize = 4096;
pub(crate) const WINDOW: u64 = 8192;
const MAX_WINDOW: u64 = 1 << 20;
/// Windows grow to this when the stream goes on.
const READ: u64 = 1 << 16;
const OPS_PER_STEP: usize = 16384;
const NODES_PER_STEP: usize = 4096;
const R_BYTES: u64 = 1;
const PROBE_WINDOW: u64 = 4096;

#[derive(Default)]
pub struct Pickle {
    live: Live<St>,
    limits: Limits,
}

/// A decoded opcode argument.
#[derive(Clone, Debug)]
enum Arg {
    None,
    Int(i128),
    Big(Vec<u8>),
    Float(f64),
    Bool(bool),
    Text(Vec<u8>),
    Bytes(Vec<u8>),
    Two(Vec<u8>, Vec<u8>),
    /// A payload not read: its length.
    Long(u64),
}

struct Op {
    code: u8,
    name: &'static str,
    arg: Arg,
    /// Bytes of the opcode with its argument (inline payload included).
    len: usize,
    /// Payload bytes past `len` that are skipped, not read.
    skip: u64,
}

enum Parsed {
    Op(Op),
    /// More bytes are needed: at least this many in all from the opcode's start.
    More(usize),
    Bad(&'static str),
}

fn line(b: &[u8], from: usize) -> Option<(&[u8], usize)> {
    let rel = b.get(from..)?.iter().position(|c| *c == b'\n')?;
    Some((&b[from..from + rel], from + rel + 1))
}

fn le_int(b: &[u8]) -> Arg {
    if b.is_empty() {
        return Arg::Int(0);
    }
    if b.len() <= 16 {
        let neg = b[b.len() - 1] & 0x80 != 0;
        let mut x: i128 = if neg { -1 } else { 0 };
        for (i, v) in b.iter().enumerate() {
            let sh = 8 * i as u32;
            x = (x & !(0xffi128 << sh)) | ((*v as i128) << sh);
        }
        return Arg::Int(x);
    }
    Arg::Big(b.to_vec())
}

fn parse_int_text(t: &[u8]) -> Option<i128> {
    let s = core::str::from_utf8(t).ok()?.trim();
    let s = s.strip_suffix('L').unwrap_or(s);
    s.parse::<i128>().ok()
}

/// The inside of a Python `repr` of a str/bytes (protocol 0 STRING).
fn unquote(t: &[u8]) -> Option<Vec<u8>> {
    let t = t.strip_suffix(b"\r").unwrap_or(t);
    let q = *t.first()?;
    if (q != b'\'' && q != b'"') || t.len() < 2 || t[t.len() - 1] != q {
        return None;
    }
    let body = &t[1..t.len() - 1];
    let mut out = Vec::new();
    let mut i = 0;
    while i < body.len() {
        if body[i] != b'\\' {
            out.push(body[i]);
            i += 1;
            continue;
        }
        i += 1;
        match *body.get(i)? {
            b'\\' => out.push(b'\\'),
            b'\'' => out.push(b'\''),
            b'"' => out.push(b'"'),
            b'n' => out.push(b'\n'),
            b'r' => out.push(b'\r'),
            b't' => out.push(b'\t'),
            b'x' => {
                let h = core::str::from_utf8(body.get(i + 1..i + 3)?).ok()?;
                out.push(u8::from_str_radix(h, 16).ok()?);
                i += 2;
            }
            c => {
                out.push(b'\\');
                out.push(c);
            }
        }
        i += 1;
    }
    Some(out)
}

/// A UNICODE argument: raw-unicode-escape (only `\uXXXX` and `\UXXXXXXXX` are escapes).
fn raw_unicode(t: &[u8]) -> Vec<u8> {
    let mut out = Vec::new();
    let mut i = 0;
    while i < t.len() {
        if t[i] == b'\\' && matches!(t.get(i + 1), Some(b'u')) && i + 6 <= t.len() {
            if let Some(c) = core::str::from_utf8(&t[i + 2..i + 6]).ok().and_then(|h| u32::from_str_radix(h, 16).ok()).and_then(char::from_u32) {
                let mut b = [0u8; 4];
                out.extend_from_slice(c.encode_utf8(&mut b).as_bytes());
                i += 6;
                continue;
            }
        }
        if t[i] == b'\\' && matches!(t.get(i + 1), Some(b'U')) && i + 10 <= t.len() {
            if let Some(c) = core::str::from_utf8(&t[i + 2..i + 10]).ok().and_then(|h| u32::from_str_radix(h, 16).ok()).and_then(char::from_u32) {
                let mut b = [0u8; 4];
                out.extend_from_slice(c.encode_utf8(&mut b).as_bytes());
                i += 10;
                continue;
            }
        }
        if t[i] >= 0x80 {
            // raw-unicode-escape writes code points below 256 as one latin-1 byte.
            let mut b = [0u8; 4];
            out.extend_from_slice(char::from(t[i]).encode_utf8(&mut b).as_bytes());
        } else {
            out.push(t[i]);
        }
        i += 1;
    }
    out
}

/// Decodes the opcode at the start of `b`.
fn parse_op(b: &[u8]) -> Parsed {
    let Some(&code) = b.first() else { return Parsed::More(1) };
    let simple = |name: &'static str| Parsed::Op(Op { code, name, arg: Arg::None, len: 1, skip: 0 });
    // A fixed-size argument of `n` bytes.
    let fixed = |name: &'static str, n: usize, f: &dyn Fn(&[u8]) -> Arg| -> Parsed {
        match b.get(1..1 + n) {
            Some(a) => Parsed::Op(Op { code, name, arg: f(a), len: 1 + n, skip: 0 }),
            None => Parsed::More(1 + n),
        }
    };
    // A payload with a length prefix of `lb` bytes.
    let sized = |name: &'static str, lb: usize, kind: u8| -> Parsed {
        let Some(h) = b.get(1..1 + lb) else { return Parsed::More(1 + lb) };
        let mut n = 0u64;
        for (i, v) in h.iter().enumerate() {
            n |= (*v as u64) << (8 * i);
        }
        // kind: 0 text, 1 bytes, 2 long integer
        if n as usize > ARG_KEEP || n > (1 << 40) {
            return Parsed::Op(Op { code, name, arg: Arg::Long(n), len: 1 + lb, skip: n });
        }
        let end = 1 + lb + n as usize;
        let Some(p) = b.get(1 + lb..end) else { return Parsed::More(end) };
        let arg = match kind {
            0 => Arg::Text(p.to_vec()),
            1 => Arg::Bytes(p.to_vec()),
            _ => le_int(p),
        };
        Parsed::Op(Op { code, name, arg, len: end, skip: 0 })
    };
    let line_op = |name: &'static str, f: &dyn Fn(&[u8]) -> Option<Arg>| -> Parsed {
        match line(b, 1) {
            Some((l, next)) => match f(l) {
                Some(a) => Parsed::Op(Op { code, name, arg: a, len: next, skip: 0 }),
                None => Parsed::Bad("a line argument is malformed"),
            },
            None => Parsed::More(b.len() + 1),
        }
    };
    let two_lines = |name: &'static str| -> Parsed {
        let Some((m, n1)) = line(b, 1) else { return Parsed::More(b.len() + 1) };
        let Some((n, n2)) = line(b, n1) else { return Parsed::More(b.len() + 1) };
        Parsed::Op(Op { code, name, arg: Arg::Two(m.to_vec(), n.to_vec()), len: n2, skip: 0 })
    };
    let be64 = |a: &[u8]| Arg::Float(f64::from_be_bytes(a.try_into().unwrap_or([0; 8])));
    match code {
        b'(' => simple("MARK"),
        b'.' => simple("STOP"),
        b'0' => simple("POP"),
        b'1' => simple("POP_MARK"),
        b'2' => simple("DUP"),
        b'F' => line_op("FLOAT", &|l| core::str::from_utf8(l).ok()?.trim().parse::<f64>().ok().map(Arg::Float)),
        b'I' => line_op("INT", &|l| match l {
            b"00" => Some(Arg::Bool(false)),
            b"01" => Some(Arg::Bool(true)),
            _ => parse_int_text(l).map(Arg::Int),
        }),
        b'J' => fixed("BININT", 4, &|a| Arg::Int(i32::from_le_bytes(a.try_into().unwrap_or([0; 4])) as i128)),
        b'K' => fixed("BININT1", 1, &|a| Arg::Int(a[0] as i128)),
        b'L' => line_op("LONG", &|l| parse_int_text(l).map(Arg::Int)),
        b'M' => fixed("BININT2", 2, &|a| Arg::Int(u16::from_le_bytes(a.try_into().unwrap_or([0; 2])) as i128)),
        b'N' => simple("NONE"),
        b'P' => line_op("PERSID", &|l| Some(Arg::Text(l.to_vec()))),
        b'Q' => simple("BINPERSID"),
        b'R' => simple("REDUCE"),
        b'S' => line_op("STRING", &|l| unquote(l).map(Arg::Text)),
        b'T' => sized("BINSTRING", 4, 0),
        b'U' => sized("SHORT_BINSTRING", 1, 0),
        b'V' => line_op("UNICODE", &|l| Some(Arg::Text(raw_unicode(l)))),
        b'X' => sized("BINUNICODE", 4, 0),
        b'a' => simple("APPEND"),
        b'b' => simple("BUILD"),
        b'c' => two_lines("GLOBAL"),
        b'd' => simple("DICT"),
        b'}' => simple("EMPTY_DICT"),
        b'e' => simple("APPENDS"),
        b'g' => line_op("GET", &|l| parse_int_text(l).map(Arg::Int)),
        b'h' => fixed("BINGET", 1, &|a| Arg::Int(a[0] as i128)),
        b'i' => two_lines("INST"),
        b'j' => fixed("LONG_BINGET", 4, &|a| Arg::Int(u32::from_le_bytes(a.try_into().unwrap_or([0; 4])) as i128)),
        b'l' => simple("LIST"),
        b']' => simple("EMPTY_LIST"),
        b'o' => simple("OBJ"),
        b'p' => line_op("PUT", &|l| parse_int_text(l).map(Arg::Int)),
        b'q' => fixed("BINPUT", 1, &|a| Arg::Int(a[0] as i128)),
        b'r' => fixed("LONG_BINPUT", 4, &|a| Arg::Int(u32::from_le_bytes(a.try_into().unwrap_or([0; 4])) as i128)),
        b's' => simple("SETITEM"),
        b't' => simple("TUPLE"),
        b')' => simple("EMPTY_TUPLE"),
        b'u' => simple("SETITEMS"),
        b'G' => fixed("BINFLOAT", 8, &be64),
        0x80 => fixed("PROTO", 1, &|a| Arg::Int(a[0] as i128)),
        0x81 => simple("NEWOBJ"),
        0x82 => fixed("EXT1", 1, &|a| Arg::Int(a[0] as i128)),
        0x83 => fixed("EXT2", 2, &|a| Arg::Int(u16::from_le_bytes(a.try_into().unwrap_or([0; 2])) as i128)),
        0x84 => fixed("EXT4", 4, &|a| Arg::Int(i32::from_le_bytes(a.try_into().unwrap_or([0; 4])) as i128)),
        0x85 => simple("TUPLE1"),
        0x86 => simple("TUPLE2"),
        0x87 => simple("TUPLE3"),
        0x88 => simple("NEWTRUE"),
        0x89 => simple("NEWFALSE"),
        0x8a => sized("LONG1", 1, 2),
        0x8b => sized("LONG4", 4, 2),
        b'B' => sized("BINBYTES", 4, 1),
        b'C' => sized("SHORT_BINBYTES", 1, 1),
        0x8c => sized("SHORT_BINUNICODE", 1, 0),
        0x8d => sized("BINUNICODE8", 8, 0),
        0x8e => sized("BINBYTES8", 8, 1),
        0x8f => simple("EMPTY_SET"),
        0x90 => simple("ADDITEMS"),
        0x91 => simple("FROZENSET"),
        0x92 => simple("NEWOBJ_EX"),
        0x93 => simple("STACK_GLOBAL"),
        0x94 => simple("MEMOIZE"),
        0x95 => fixed("FRAME", 8, &|a| Arg::Int(u64::from_le_bytes(a.try_into().unwrap_or([0; 8])) as i128)),
        0x96 => sized("BYTEARRAY8", 8, 1),
        0x97 => simple("NEXT_BUFFER"),
        0x98 => simple("READONLY_BUFFER"),
        _ => Parsed::Bad("an unknown opcode"),
    }
}

fn text_item(st: &mut St, bytes: &[u8], is_bytes: bool, at: u64) -> u32 {
    let it = if bytes.len() > MAX_TEXT {
        It::Long(is_bytes as u8, bytes.len() as u64, at)
    } else if is_bytes {
        It::Bytes(bytes.to_vec())
    } else {
        It::Str(bytes.to_vec())
    };
    st.alloc(it)
}

/// Applies one opcode to the symbolic machine; true for STOP. `at`: where the argument's bytes are in the
/// source, 0 when they are not there as they are.
fn apply(st: &mut St, op: &Op, at: u64) -> Result<bool, &'static str> {
    let bad = "the opcode does not fit the stack";
    macro_rules! pop {
        () => {
            st.stack.pop().ok_or(bad)?
        };
    }
    // Everything above the last mark, bottom first (the mark is removed).
    macro_rules! to_mark {
        () => {{
            let m = st.stack.iter().rposition(|i| *i == MARK).ok_or(bad)?;
            let v: Vec<u32> = st.stack.split_off(m + 1);
            st.stack.pop();
            v
        }};
    }
    let max_children = st.limits.max_children;
    let clip = move |v: Vec<u32>| -> (Vec<u32>, u64) {
        let total = v.len() as u64;
        (v.into_iter().take(max_children).collect(), total)
    };
    let text = |arg: &Arg| -> Vec<u8> {
        match arg {
            Arg::Text(t) | Arg::Bytes(t) => t.clone(),
            _ => Vec::new(),
        }
    };
    match op.name {
        "MARK" => {
            let i = st.alloc(It::Mark);
            st.stack.push(i);
        }
        "STOP" => return Ok(true),
        "POP" => {
            let _ = pop!();
        }
        "POP_MARK" => {
            let _ = to_mark!();
        }
        "DUP" => {
            let t = *st.stack.last().ok_or(bad)?;
            st.stack.push(t);
        }
        "NONE" => {
            let i = st.alloc(It::None);
            st.stack.push(i);
        }
        "NEWTRUE" | "NEWFALSE" => {
            let i = st.alloc(It::Bool(op.name == "NEWTRUE"));
            st.stack.push(i);
        }
        "FLOAT" | "BINFLOAT" => {
            let Arg::Float(f) = op.arg else { return Err(bad) };
            let i = st.alloc(It::Float(f.to_bits()));
            st.stack.push(i);
        }
        "INT" | "BININT" | "BININT1" | "BININT2" | "LONG" | "LONG1" | "LONG4" => {
            let it = match &op.arg {
                Arg::Int(n) => It::Int(*n),
                Arg::Bool(b) => It::Bool(*b),
                Arg::Big(b) => It::Big(b.clone()),
                Arg::Long(n) => It::Long(2, *n, at),
                _ => return Err(bad),
            };
            let i = st.alloc(it);
            st.stack.push(i);
        }
        "STRING" | "BINSTRING" | "SHORT_BINSTRING" | "UNICODE" | "BINUNICODE" | "SHORT_BINUNICODE" | "BINUNICODE8" => {
            let i = match &op.arg {
                Arg::Long(n) => st.alloc(It::Long(0, *n, at)),
                a => text_item(st, &text(a), false, at),
            };
            st.stack.push(i);
        }
        "BINBYTES" | "SHORT_BINBYTES" | "BINBYTES8" | "BYTEARRAY8" => {
            let i = match &op.arg {
                Arg::Long(n) => st.alloc(It::Long(1, *n, at)),
                a if op.name == "BYTEARRAY8" => {
                    let b = text(a);
                    st.alloc(if b.len() > MAX_TEXT { It::Long(1, b.len() as u64, at) } else { It::ByteArray(b) })
                }
                a => text_item(st, &text(a), true, at),
            };
            st.stack.push(i);
        }
        "EMPTY_LIST" => {
            let i = st.alloc(It::List(Vec::new(), 0));
            st.stack.push(i);
        }
        "EMPTY_TUPLE" => {
            let i = st.alloc(It::Tuple(Vec::new(), 0));
            st.stack.push(i);
        }
        "EMPTY_DICT" => {
            let i = st.alloc(It::Dict(Vec::new(), 0));
            st.stack.push(i);
        }
        "EMPTY_SET" => {
            let i = st.alloc(It::Set(Vec::new(), 0));
            st.stack.push(i);
        }
        "LIST" | "TUPLE" | "FROZENSET" => {
            let v = to_mark!();
            let (c, t) = clip(v);
            let i = st.alloc(match op.name {
                "LIST" => It::List(c, t),
                "TUPLE" => It::Tuple(c, t),
                _ => It::Frozen(c, t),
            });
            st.stack.push(i);
        }
        "DICT" => {
            let v = to_mark!();
            let total = (v.len() / 2) as u64;
            let pairs: Vec<(u32, u32)> = v.chunks(2).filter(|p| p.len() == 2).map(|p| (p[0], p[1])).take(max_children).collect();
            let i = st.alloc(It::Dict(pairs, total));
            st.stack.push(i);
        }
        "TUPLE1" | "TUPLE2" | "TUPLE3" => {
            let n = (op.code - 0x84) as usize;
            if st.stack.len() < n {
                return Err(bad);
            }
            let v = st.stack.split_off(st.stack.len() - n);
            let i = st.alloc(It::Tuple(v, n as u64));
            st.stack.push(i);
        }
        "APPEND" | "APPENDS" | "ADDITEMS" => {
            let vals = if op.name == "APPEND" { vec![pop!()] } else { to_mark!() };
            let target = *st.stack.last().ok_or(bad)? as usize;
            match &mut st.items[target] {
                It::List(c, t) | It::Set(c, t) => {
                    *t += vals.len() as u64;
                    for v in vals {
                        if c.len() < max_children {
                            c.push(v);
                        }
                    }
                }
                // Appending to something that is not a container the machine knows (an unresolved call).
                _ => {}
            }
        }
        "SETITEM" | "SETITEMS" => {
            let vals = if op.name == "SETITEM" {
                let v = pop!();
                let k = pop!();
                vec![k, v]
            } else {
                to_mark!()
            };
            let target = *st.stack.last().ok_or(bad)? as usize;
            // `OrderedDict()` is a call; SETITEM(S) on it makes it a dict (the call's identity is not kept).
            let dict_call = match &st.items[target] {
                It::Call(f, _) => matches!(&st.items[*f as usize], It::Global(_, n) if n == b"OrderedDict" || n == b"dict"),
                _ => false,
            };
            if dict_call {
                st.items[target] = It::Dict(Vec::new(), 0);
            }
            if let It::Dict(c, t) = &mut st.items[target] {
                for p in vals.chunks(2).filter(|p| p.len() == 2) {
                    *t += 1;
                    if c.len() < max_children {
                        c.push((p[0], p[1]));
                    }
                }
            }
        }
        "GLOBAL" => {
            let Arg::Two(m, n) = &op.arg else { return Err(bad) };
            let i = st.alloc(It::Global(m.clone(), n.clone()));
            st.stack.push(i);
        }
        "STACK_GLOBAL" => {
            let n = pop!();
            let m = pop!();
            let get = |st: &St, i: u32| match &st.items[i as usize] {
                It::Str(b) | It::Bytes(b) => b.clone(),
                _ => Vec::new(),
            };
            let (mm, nn) = (get(st, m), get(st, n));
            let i = st.alloc(It::Global(mm, nn));
            st.stack.push(i);
        }
        "INST" => {
            let Arg::Two(m, n) = &op.arg else { return Err(bad) };
            let args = to_mark!();
            let g = st.alloc(It::Global(m.clone(), n.clone()));
            let (c, t) = clip(args);
            let a = st.alloc(It::Tuple(c, t));
            let i = st.alloc(It::Call(g, a));
            st.stack.push(i);
        }
        "OBJ" => {
            let mut v = to_mark!();
            if v.is_empty() {
                return Err(bad);
            }
            let cls = v.remove(0);
            let (c, t) = clip(v);
            let a = st.alloc(It::Tuple(c, t));
            let i = st.alloc(It::Call(cls, a));
            st.stack.push(i);
        }
        "REDUCE" => {
            let args = pop!();
            let f = pop!();
            let i = st.alloc(It::Call(f, args));
            st.stack.push(i);
        }
        "NEWOBJ" => {
            let args = pop!();
            let cls = pop!();
            let i = st.alloc(It::NewObj(cls, args, 0));
            st.stack.push(i);
        }
        "NEWOBJ_EX" => {
            let kw = pop!();
            let args = pop!();
            let cls = pop!();
            let i = st.alloc(It::NewObj(cls, args, kw));
            st.stack.push(i);
        }
        "BUILD" => {
            let s = pop!();
            let o = pop!();
            let i = st.alloc(It::Build(o, s));
            st.stack.push(i);
        }
        "PERSID" => {
            let t = text_item(st, &text(&op.arg), false, 0);
            let i = st.alloc(It::Persid(t));
            st.stack.push(i);
        }
        "BINPERSID" => {
            let p = pop!();
            let i = st.alloc(It::Persid(p));
            st.stack.push(i);
        }
        "EXT1" | "EXT2" | "EXT4" => {
            let Arg::Int(n) = op.arg else { return Err(bad) };
            let i = st.alloc(It::Ext(n as u64));
            st.stack.push(i);
        }
        "PUT" | "BINPUT" | "LONG_BINPUT" => {
            let Arg::Int(n) = op.arg else { return Err(bad) };
            let t = *st.stack.last().ok_or(bad)?;
            st.memo_set(usize::try_from(n).unwrap_or(usize::MAX), t);
        }
        "MEMOIZE" => {
            let t = *st.stack.last().ok_or(bad)?;
            let n = st.memo.len();
            st.memo_set(n, t);
        }
        "GET" | "BINGET" | "LONG_BINGET" => {
            let Arg::Int(n) = op.arg else { return Err(bad) };
            let i = usize::try_from(n).ok().and_then(|n| st.memo.get(n)).copied().unwrap_or(ELIDED);
            st.stack.push(i);
        }
        // Protocol, framing and out-of-band buffers do not touch the stack in a way the machine tracks.
        "PROTO" | "FRAME" | "NEXT_BUFFER" | "READONLY_BUFFER" => {
            if op.name == "PROTO" {
                if let Arg::Int(n) = op.arg {
                    st.proto = n as u64;
                }
            }
            if op.name == "NEXT_BUFFER" {
                let i = st.alloc(It::Elided(1));
                st.stack.push(i);
            }
        }
        _ => {}
    }
    Ok(false)
}

fn arg_value(pool: &mut Pool, arg: &Arg) -> Option<PV> {
    Some(match arg {
        Arg::None => return None,
        Arg::Int(n) => PV::Int(*n),
        Arg::Big(b) | Arg::Bytes(b) => pool.bytes(b),
        Arg::Float(f) => PV::Float64(f.to_bits()),
        Arg::Bool(b) => PV::Bool(*b),
        Arg::Text(t) => pool.text(t),
        Arg::Two(m, n) => PV::List(vec![pool.text(m), pool.text(n)]),
        Arg::Long(_) => return None,
    })
}

impl Pickle {
    fn advance(cx: &mut Cx, st: &mut St, input: &Input) -> Flow {
        let span = input.span;
        let end = span.offset + span.length;
        if st.emit.is_some() {
            return Self::send(cx, st, span);
        }
        if st.pos >= end {
            cx.ops.push(POp::Error { node: NodeTarget::SelfNode, code: ErrorCode::Truncated, message: "the pickle ends before STOP" });
            return Flow::Fail(ErrorCode::Truncated, "the pickle ends before STOP");
        }
        let want = st.win.min(end - st.pos);
        let Some(w) = input.windows.iter().find(|w| w.request == R_BYTES && w.range.offset == st.pos) else {
            return Flow::Wait(vec![PReq::Bytes { id: R_BYTES, ranges: vec![Range { source: span.source, offset: st.pos, length: want }] }]);
        };
        let buf = w.data;
        let mut at = 0usize;
        let mut done = false;
        let mut emitted = 0;
        let mut need: Option<usize> = None;
        while at < buf.len() && emitted < OPS_PER_STEP && !done {
            match parse_op(&buf[at..]) {
                Parsed::Bad(m) => {
                    cx.ops.push(POp::Error { node: NodeTarget::SelfNode, code: ErrorCode::Malformed, message: m });
                    return Flow::Fail(ErrorCode::Malformed, m);
                }
                Parsed::More(n) => {
                    need = Some(n);
                    break;
                }
                Parsed::Op(op) => {
                    let o_start = st.pos + at as u64;
                    let length = op.len as u64 + op.skip;
                    if o_start + length > end {
                        cx.ops.push(POp::Error { node: NodeTarget::SelfNode, code: ErrorCode::Truncated, message: "the pickle ends inside an opcode" });
                        return Flow::Fail(ErrorCode::Truncated, "the pickle ends inside an opcode");
                    }
                    let mut node = NodeTarget::SelfNode;
                    if st.limits.ops {
                        let mut v: Vec<(&'static str, PV)> = vec![("op", PV::Str(op.name)), ("pos", PV::int(o_start - span.offset))];
                        match &op.arg {
                            Arg::Long(n) => v.push(("len", PV::int(*n))),
                            a => {
                                if let Some(x) = arg_value(cx.pool, a) {
                                    v.push(("arg", x));
                                }
                            }
                        }
                        let local = cx.ops.len() as u64;
                        cx.ops.push(POp::Add { local, parent: node, kind: "op", span: Some(Span { source: span.source, offset: o_start, length }), value: PV::map(v) });
                        node = NodeTarget::Local(local);
                    }
                    let payload = match &op.arg {
                        Arg::Long(_) => o_start + op.len as u64,
                        // The other arguments are text lines, which can have escapes.
                        Arg::Text(b) | Arg::Bytes(b) if !matches!(op.code, b'S' | b'V' | b'P') => o_start + (op.len - b.len()) as u64,
                        _ => 0,
                    };
                    emitted += 1;
                    st.ops += 1;
                    match apply(st, &op, payload) {
                        Ok(stop) => done = stop,
                        Err(m) => {
                            cx.ops.push(POp::Error { node, code: ErrorCode::Malformed, message: m });
                            return Flow::Fail(ErrorCode::Malformed, m);
                        }
                    }
                    at += op.len;
                    if op.skip > 0 {
                        // The payload is not in the window: continue after it.
                        st.pos = o_start + length;
                        return if done { Self::finish(cx, st, span) } else { Flow::Again };
                    }
                }
            }
        }
        st.pos += at as u64;
        if done {
            return Self::finish(cx, st, span);
        }
        if let Some(n) = need {
            if at == 0 {
                if (buf.len() as u64) >= end - st.pos {
                    // The file ends inside this opcode.
                    cx.ops.push(POp::Error { node: NodeTarget::SelfNode, code: ErrorCode::Truncated, message: "the pickle ends inside an opcode" });
                    return Flow::Fail(ErrorCode::Truncated, "the pickle ends inside an opcode");
                }
                st.win = (n as u64).max(st.win * 2).min(MAX_WINDOW);
            }
        }
        if at > 0 {
            st.win = (st.win * 2).min(READ);
        }
        Flow::Again
    }

    /// STOP was applied: send the object.
    fn finish(cx: &mut Cx, st: &mut St, span: Span) -> Flow {
        cx.ops.push(POp::Set { node: NodeTarget::SelfNode, path: vec![], value: PV::map(vec![("protocol", PV::int(st.proto))]) });
        if st.stack.is_empty() {
            return Flow::Done(st.pos - span.offset);
        }
        // Only the object is needed from here on.
        st.memo = Vec::new();
        if st.limits.ops {
            let local = cx.ops.len() as u64;
            cx.ops.push(POp::Add { local, parent: NodeTarget::SelfNode, kind: "value", span: None, value: PV::Null });
        }
        st.emit = Some(Emit { nodes: 0, frames: vec![Frame { at: At::Base, ordinal: st.ops, next: 0 }] });
        Flow::Again
    }

    fn send(cx: &mut Cx, st: &mut St, span: Span) -> Flow {
        if tree::send(cx, st, span.source, NODES_PER_STEP) { Flow::Done(st.pos - span.offset) } else { Flow::Again }
    }
}

impl Plugin for Pickle {
    fn manifest() -> Manifest<'static> {
        Manifest {
            id: "pickle",
            version: "0.1.0",
            kind: Kind::Native,
            abi_version: 1,
            architecture: None,
            roles: vec![Role::Parser],
            identification: Identification {
                extensions: vec![".pkl", ".pickle"],
                // Protocol 2 and later start with PROTO; older streams are found by name. One byte says
                // little, so the probe decodes the first opcodes.
                magic: vec![(0, &[0x80])],
                rank: Rank::Structure,
                supersedes: vec![],
                load_policy: LoadPolicy::Full,
                claims: vec![],
                container: None,
            },
            profiles: vec![],
            unipath_drivers: vec!["ns+pickle"],
            value_layout_cddl: None,
            runtime_requirements: vec![],
        }
    }

    fn new() -> Self {
        Pickle::default()
    }

    /// Fixed state: null (the defaults) or some of `{max_items, max_children, max_nodes, ops}`.
    fn fixed(&mut self, value: &Value<'_>) -> Result<(), StepError<'static>> {
        if let Value::Map(pairs) = value {
            for (k, v) in pairs {
                match (k, v) {
                    (Value::Text("max_items"), Value::Int(n)) => self.limits.max_items = (*n).clamp(16, 1 << 26) as usize,
                    (Value::Text("max_children"), Value::Int(n)) => self.limits.max_children = (*n).clamp(16, 1 << 26) as usize,
                    (Value::Text("max_nodes"), Value::Int(n)) => self.limits.max_nodes = (*n).clamp(16, 1 << 32) as u64,
                    (Value::Text("ops"), Value::Bool(b)) => self.limits.ops = *b,
                    _ => {}
                }
            }
        }
        Ok(())
    }

    /// Runs the machine over the first window: opcodes that decode and find what they need on the stack.
    fn probe(&mut self, name: &str, input: &Input) -> Probe {
        let span = input.span;
        let Some(w) = input.windows.first() else {
            if span.length == 0 {
                return Probe::Unknown;
            }
            return Probe::Read(vec![(R_BYTES, Range { source: span.source, offset: span.offset, length: PROBE_WINDOW.min(span.length) })]);
        };
        let named = [".pkl", ".pickle"].iter().any(|x| name.len() >= x.len() && name.as_bytes()[name.len() - x.len()..].eq_ignore_ascii_case(x.as_bytes()));
        if !named && !matches!(w.data, [0x80, 2..=5, ..]) {
            return Probe::Is(false);
        }
        let mut st = St::new(span.offset, PROBE_WINDOW);
        st.limits.ops = false;
        let mut pool = Pool::default();
        match Self::advance(&mut Cx { pool: &mut pool, ops: Vec::new() }, &mut st, input) {
            Flow::Fail(ErrorCode::Malformed, _) if !named => Probe::Is(false),
            Flow::Fail(..) | Flow::Wait(_) => Probe::Unknown,
            _ => Probe::Is(true),
        }
    }

    fn step<'a>(&'a mut self, input: &'a Input<'a>) -> Output<'a> {
        let limits = self.limits;
        self.live.step(input, |cx, st| {
            st.limits = limits;
            Self::advance(cx, st, input)
        })
    }
}

export_plugin!(pparse_plugin_v1_pickle, Pickle);

#[cfg(test)]
mod tests {
    use super::*;
    use pparse_sdk::live::State;
    use pparse_sdk::pool::Pool;

    fn op(name: &'static str, code: u8, arg: Arg) -> Op {
        Op { code, name, arg, len: 1, skip: 0 }
    }

    fn long_list(st: &mut St, n: usize) {
        apply(st, &op("EMPTY_LIST", b']', Arg::None), 0).unwrap();
        apply(st, &op("MARK", b'(', Arg::None), 0).unwrap();
        for i in 0..n {
            apply(st, &op("BININT", b'J', Arg::Int(1000 + i as i128)), 0).unwrap();
        }
        apply(st, &op("APPENDS", b'e', Arg::None), 0).unwrap();
    }

    #[test]
    fn a_saved_machine_goes_on_the_same() {
        let mut st = St::new(7, WINDOW);
        long_list(&mut st, 1000);
        for it in [
            It::Big(vec![1; 40]), It::Int(-5), It::Int(i128::MIN), It::Int(i128::MAX), It::Float(f64::NAN.to_bits()), It::Str(b"a".to_vec()),
            It::Bytes(vec![0, 255]), It::ByteArray(vec![]), It::Long(1, 1 << 40, 9), It::Tuple(vec![1, 2], 3), It::Set(vec![], 0),
            It::Frozen(vec![5], 1), It::Dict(vec![(2, 3), (4, 5)], 9), It::Global(b"m".to_vec(), b"n".to_vec()), It::Call(1, 2),
            It::NewObj(1, 2, 0), It::Build(3, 4), It::Persid(5), It::Ext(6), It::Elided(8),
        ] {
            let i = st.alloc(it);
            st.memo_set(st.memo.len(), i);
        }
        st.emit = Some(Emit { nodes: 5, frames: vec![Frame { at: At::Base, ordinal: 1, next: 1 }, Frame { at: At::Member(270, 2), ordinal: 3, next: 0 }] });
        let mut pool = Pool::default();
        let pv = st.encode(&mut pool);
        let span = Span { source: 1, offset: 0, length: 9 };
        let back = St::decode(&pv.build(&pool), span).unwrap();
        assert_eq!((&back.items, &back.stack, &back.memo, back.pos), (&st.items, &st.stack, &st.memo, 7));
        let mut again = Pool::default();
        let pv2 = back.encode(&mut again);
        assert_eq!(pv.build(&pool), pv2.build(&again));
    }

    #[test]
    fn limits_drop_items_and_count_them() {
        let mut st = St::new(0, WINDOW);
        st.limits.max_children = 100;
        long_list(&mut st, 1000);
        assert!(matches!(&st.items[st.stack[0] as usize], It::List(c, 1000) if c.len() == 100));
        // Full: the list is there, the items past the limit are not.
        let mut st = St::new(0, WINDOW);
        st.limits.max_items = 500;
        long_list(&mut st, 1000);
        let It::List(c, 1000) = &st.items[st.stack[0] as usize] else { panic!() };
        assert_eq!(c.iter().filter(|x| **x == ELIDED).count(), 501);
        // Unreachable items make room.
        let mut st = St::new(0, WINDOW);
        st.limits.max_items = 500;
        for _ in 0..10 {
            long_list(&mut st, 400);
            st.stack.pop();
        }
        long_list(&mut st, 400);
        assert!(matches!(&st.items[st.stack[0] as usize], It::List(c, 400) if !c.contains(&ELIDED)));
    }
}
