//! The parser for the three files of a model in NNEF: the graph, `graph.nnef`, how it is quantized, `graph.quant`, both text, and a tensor, `.dat`.
//! Format notes: `packages/thirdparty_pparse/docs/formats/FORMAT-nnef.md`.
//!
//! The root of a graph is `{form: "graph", version, extensions, name, inputs, outputs}` with an `operation` child for each assignment, `{op, dtype, arguments, outputs}`. An argument is `{name, value}`, without a name if
//! it has none; a name in a value is `{ref: name}`. `results` is what is on the left side, if it is not only names.
//! The root of the second is `{form: "quantization"}` with an `entry` child for each tensor, `{name, op, dtype, arguments}`.
//! The root of a tensor is `{form: "tensor", version}` with a `tensor` child, `{name, dtype, shape, bits, vendor, item_type, quantized, parameters, nbytes}`, whose span is the data.
//! A graph can define operations of its own: a `fragment` child for each, `{name, generic, parameters: [{name, type, default}], results: [{name, type}]}`, with an `assignment` child `{value, outputs}` for each of its
//! statements. There, and in a graph with the extension for it, a value can be an expression: `{operator, operands}`, `{op, dtype, arguments}`, `{if, then, else}`, `{for: [{name, in}], if, yield}`, `{of, index}`
//! and `{of, from, to}`. An `operation` whose right side is no call has it as `value`.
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

const HEADER: u64 = 128;
/// Of one statement.
const MAX_STATEMENT: u64 = 1 << 20;
const MAX_DEPTH: u64 = 64;
const DEEP: &str = "lists or expressions are too deep in each other";
/// Of one operation that the file defines.
const MAX_FRAGMENT: u64 = 1 << 20;

/// `form`: 0 not known yet, 1 before the graph, 2 in it, 3 after it, 4 quantization.
#[derive(Default)]
struct St {
    at: u64,
    form: u64,
    /// The names of the extensions, with spaces between them.
    extensions: Vec<u8>,
}

impl State for St {
    fn decode(v: &Value, _: Span) -> Option<St> {
        if *v == Value::Null {
            return Some(St::default());
        }
        let mut r = StateReader::new(v, "n")?;
        Some(St { at: r.u64()?, form: r.u64()?, extensions: r.bytes()?.to_vec() })
    }
    fn encode(&self, pool: &mut Pool) -> PV {
        PV::List(vec![PV::Str("n"), PV::int(self.at), PV::int(self.form), pool.bytes(&self.extensions)])
    }
}

/// How long the token at the start is. 0: it does not end here.
fn token(b: &[u8]) -> usize {
    let run = |from: usize, is: fn(&u8) -> bool| from + b[from..].iter().take_while(|c| is(c)).count();
    let digits = |from| run(from, u8::is_ascii_digit);
    match b[0] {
        b' ' | b'\t' | b'\r' | b'\n' => run(0, |c| matches!(c, b' ' | b'\t' | b'\r' | b'\n')),
        b'#' => run(0, |c| !matches!(c, b'\r' | b'\n')),
        q @ (b'"' | b'\'') => {
            let mut i = 1;
            while i < b.len() && b[i] != q {
                if matches!(b[i], b'\r' | b'\n') {
                    return 1;
                }
                i += if b[i] == b'\\' { 2 } else { 1 };
            }
            if i < b.len() { i + 1 } else { 0 }
        }
        b'-' if b.get(1) == Some(&b'>') => 2,
        b'<' | b'>' | b'=' | b'!' if b.get(1) == Some(&b'=') => 2,
        b'&' | b'|' if b.get(1) == Some(&b[0]) => 2,
        c if c.is_ascii_alphabetic() || c == b'_' => run(0, |c| c.is_ascii_alphanumeric() || *c == b'_'),
        c => {
            let sign = usize::from(matches!(c, b'+' | b'-'));
            let mut end = digits(sign);
            let whole = end > sign;
            if b.get(end) == Some(&b'.') && (whole || b.get(end + 1).is_some_and(u8::is_ascii_digit)) {
                end = digits(end + 1);
            } else if !whole {
                return 1;
            }
            if matches!(b.get(end), Some(b'e' | b'E')) {
                let from = end + 1 + usize::from(matches!(b.get(end + 1), Some(b'+' | b'-')));
                if from <= b.len() && digits(from) > from {
                    end = digits(from);
                }
            }
            end
        }
    }
}

fn blank(t: &[u8]) -> bool {
    matches!(t[0], b' ' | b'\t' | b'\r' | b'\n' | b'#')
}

/// The tokens up to one of these, that one, and where the next statement begins. At the end of the file there can be none.
struct Statement<'f> {
    tokens: Vec<&'f [u8]>,
    stop: u8,
    start: u64,
    end: u64,
}

fn statement<'f>(f: &'f File, at: u64, stops: &[u8]) -> Result<Option<Statement<'f>>, Stop> {
    let mut size = 4096;
    loop {
        let b = f.up_to(at, size)?;
        let (mut tokens, mut i, mut start) = (Vec::new(), 0, None);
        while i < b.len() {
            let n = token(&b[i..]);
            // What touches the end of what is read can go on after it.
            if n == 0 || (i + n >= b.len() && b.len() as u64 == size) {
                break;
            }
            let t = &b[i..i + n];
            if n == 1 && stops.contains(&t[0]) {
                return Ok(Some(Statement { tokens, stop: t[0], start: start.unwrap_or(at + i as u64), end: at + (i + n) as u64 }));
            }
            if !blank(t) {
                start = start.or(Some(at + i as u64));
                tokens.push(t);
            }
            i += n;
        }
        if (b.len() as u64) < size {
            return if tokens.is_empty() && i == b.len() { Ok(None) } else { Err(Stop::Miss(Miss::Cut)) };
        }
        if size == MAX_STATEMENT {
            return bad("a statement is too long");
        }
        size = (size * 4).min(MAX_STATEMENT);
    }
}

/// The tokens of a statement, one after another.
struct Cur<'t> {
    tokens: &'t [&'t [u8]],
    at: usize,
    /// The sign of a number has been read as an operator: `a-1`.
    cut: bool,
}

/// How strongly an operator binds.
fn binds(t: &[u8]) -> Option<(&'static str, u64)> {
    Some(match t {
        b"in" => ("in", 1),
        b"&&" => ("&&", 2),
        b"||" => ("||", 2),
        b"<" => ("<", 3),
        b"<=" => ("<=", 3),
        b">" => (">", 3),
        b">=" => (">=", 3),
        b"==" => ("==", 3),
        b"!=" => ("!=", 3),
        b"+" => ("+", 4),
        b"-" => ("-", 4),
        b"*" => ("*", 5),
        b"/" => ("/", 5),
        b"^" => ("^", 6),
        _ => return None,
    })
}

fn is_name(t: &[u8]) -> bool {
    t.first().is_some_and(|c| c.is_ascii_alphabetic() || *c == b'_')
}

impl<'t> Cur<'t> {
    fn new(tokens: &'t [&'t [u8]]) -> Self {
        Cur { tokens, at: 0, cut: false }
    }
    fn ahead(&self, n: usize) -> &'t [u8] {
        self.tokens.get(self.at + n).copied().unwrap_or(b"")
    }
    fn peek(&self) -> &'t [u8] {
        &self.ahead(0)[usize::from(self.cut)..]
    }
    fn step(&mut self) {
        (self.at, self.cut) = (self.at + 1, false);
    }
    fn is(&mut self, t: &[u8]) -> bool {
        let is = self.peek() == t;
        if is {
            self.step();
        }
        is
    }
    fn take(&mut self, t: &[u8]) -> Result<(), Stop> {
        if self.is(t) { Ok(()) } else { bad("a statement is not written as it has to be") }
    }
    fn name(&mut self) -> Result<&'t [u8], Stop> {
        let t = self.peek();
        if !is_name(t) {
            return bad("a name is missing in a statement");
        }
        self.step();
        Ok(t)
    }
    /// Things with commas between them, up to `end`.
    fn list<T>(&mut self, end: &[u8], mut one: impl FnMut(&mut Self) -> Result<T, Stop>) -> Result<Vec<T>, Stop> {
        let mut out = Vec::new();
        while self.peek() != end {
            out.push(one(self)?);
            if !self.is(b",") {
                break;
            }
        }
        self.take(end)?;
        Ok(out)
    }
    fn string(&mut self) -> Result<&'t [u8], Stop> {
        match self.peek() {
            [q @ (b'"' | b'\''), text @ .., last] if q == last => {
                self.step();
                Ok(text)
            }
            _ => bad("a text is missing in a statement"),
        }
    }
    /// `names`: where to put the names in it.
    fn value(&mut self, out: &mut Out, depth: u64, names: &mut Vec<&'t [u8]>) -> Result<PV, Stop> {
        let v = self.binary(out, depth, 1, names)?;
        if !self.is(b"if") {
            return Ok(v);
        }
        let condition = self.binary(out, depth + 1, 1, names)?;
        self.take(b"else")?;
        let other = self.value(out, depth + 1, names)?;
        Ok(PV::map(vec![("if", condition), ("then", v), ("else", other)]))
    }
    /// Operators that bind at least so strongly, those of the same strength from the left.
    fn binary(&mut self, out: &mut Out, depth: u64, least: u64, names: &mut Vec<&'t [u8]>) -> Result<PV, Stop> {
        let mut v = self.unary(out, depth, names)?;
        let mut long = 0;
        loop {
            let t = self.peek();
            // A sign is taken with the number after it, unless there is something before it.
            let signed = t.len() > 1 && matches!(t[0], b'+' | b'-') && t != b"->";
            let Some((operator, strength)) = binds(if signed { &t[..1] } else { t }).filter(|b| b.1 >= least) else {
                return Ok(v);
            };
            long += 1;
            if depth + long > MAX_DEPTH {
                return bad(DEEP);
            }
            if signed {
                self.cut = true;
            } else {
                self.step();
            }
            let right = self.binary(out, depth + 1, strength + 1, names)?;
            v = PV::map(vec![("operator", PV::Str(operator)), ("operands", PV::List(vec![v, right]))]);
        }
    }
    fn unary(&mut self, out: &mut Out, depth: u64, names: &mut Vec<&'t [u8]>) -> Result<PV, Stop> {
        if depth >= MAX_DEPTH {
            return bad(DEEP);
        }
        let operator = match self.peek() {
            b"+" => "+",
            b"-" => "-",
            b"!" => "!",
            _ => {
                let mut v = self.one(out, depth, names)?;
                let mut long = 0;
                while self.is(b"[") {
                    long += 1;
                    if depth + long > MAX_DEPTH {
                        return bad(DEEP);
                    }
                    let mut range = vec![("of", v)];
                    let from = if self.peek() == b":" { None } else { Some(self.value(out, depth + 1, names)?) };
                    if self.is(b":") {
                        range.push(("from", from.unwrap_or(PV::Null)));
                        range.push(("to", if self.peek() == b"]" { PV::Null } else { self.value(out, depth + 1, names)? }));
                    } else if let Some(i) = from {
                        range.push(("index", i));
                    }
                    self.take(b"]")?;
                    v = PV::map(range);
                }
                return Ok(v);
            }
        };
        self.step();
        let v = self.unary(out, depth + 1, names)?;
        Ok(PV::map(vec![("operator", PV::Str(operator)), ("operands", PV::List(vec![v]))]))
    }
    fn one(&mut self, out: &mut Out, depth: u64, names: &mut Vec<&'t [u8]>) -> Result<PV, Stop> {
        let t = self.peek();
        Ok(match t.first() {
            Some(b'[') if self.ahead(1) == b"for" => {
                self.step();
                self.step();
                let mut loops = Vec::new();
                loop {
                    let name = self.name()?;
                    self.take(b"in")?;
                    // An `if` after it is that of the comprehension.
                    let over = self.binary(out, depth + 1, 1, names)?;
                    loops.push(PV::map(vec![("name", out.text(name)), ("in", over)]));
                    if !self.is(b",") {
                        break;
                    }
                }
                let mut v = vec![("for", PV::List(loops))];
                if self.is(b"if") {
                    v.push(("if", self.value(out, depth + 1, names)?));
                }
                self.take(b"yield")?;
                v.push(("yield", self.value(out, depth + 1, names)?));
                self.take(b"]")?;
                PV::map(v)
            }
            Some(b'[') => {
                self.step();
                PV::List(self.list(b"]", |c| c.value(out, depth + 1, names))?)
            }
            Some(b'(') => {
                self.step();
                let mut list = self.list(b")", |c| c.value(out, depth + 1, names))?;
                // One thing in parentheses is not a list of it.
                if list.len() == 1 { list.remove(0) } else { PV::List(list) }
            }
            Some(b'"' | b'\'') => {
                let text = self.string()?;
                out.text(text)
            }
            Some(b'+' | b'-' | b'.' | b'0'..=b'9') => {
                self.step();
                let s = core::str::from_utf8(t).unwrap_or("");
                match (s.parse::<i64>(), s.parse::<f64>()) {
                    (Ok(n), _) => PV::Int(n.into()),
                    (_, Ok(x)) if x.is_finite() => PV::Float64(x.to_bits()),
                    _ => return bad("a number is not written as one"),
                }
            }
            _ if self.is_call() => PV::map(self.call(out, depth + 1, names)?),
            _ => match self.name()? {
                b"true" => PV::Bool(true),
                b"false" => PV::Bool(false),
                name => {
                    names.push(name);
                    PV::map(vec![("ref", out.text(name))])
                }
            },
        })
    }
    fn is_call(&self) -> bool {
        is_name(self.peek()) && (self.ahead(1) == b"(" || self.ahead(1) == b"<" && self.ahead(3) == b">" && self.ahead(4) == b"(")
    }
    /// `op<type>(argument, name = argument)`.
    fn call(&mut self, out: &mut Out, depth: u64, names: &mut Vec<&'t [u8]>) -> Result<Vec<(&'static str, PV)>, Stop> {
        let op = self.name()?;
        let mut value = vec![("op", out.text(op))];
        if self.is(b"<") {
            let t = if self.is(b"?") { b"?" } else { self.name()? };
            value.push(("dtype", out.text(t)));
            self.take(b">")?;
        }
        self.take(b"(")?;
        let arguments = self.list(b")", |c| {
            let mut one = Vec::new();
            if c.ahead(1) == b"=" {
                let name = c.name()?;
                one.push(("name", out.text(name)));
                c.step();
            }
            one.push(("value", c.value(out, depth, names)?));
            Ok(PV::map(one))
        })?;
        value.push(("arguments", PV::List(arguments)));
        Ok(value)
    }
    fn end(&self) -> Result<(), Stop> {
        if self.at == self.tokens.len() { Ok(()) } else { bad("there is more in a statement than there can be") }
    }
    /// `result = value`: what is said of the value, the names on the left, and the left side if it is not only names.
    fn assignment(&mut self, out: &mut Out) -> Result<Vec<(&'static str, PV)>, Stop> {
        let (mut found, mut results, mut plain) = (Vec::new(), Vec::new(), true);
        loop {
            plain &= !matches!(self.peek().first(), Some(b'[' | b'('));
            results.push(self.left(out, 0, &mut found)?);
            if !self.is(b",") {
                break;
            }
        }
        self.take(b"=")?;
        let from = self.at;
        let mut value = Vec::new();
        if self.is_call() {
            value = self.call(out, 0, &mut Vec::new())?;
        }
        if value.is_empty() || self.at < self.tokens.len() {
            // Not a call, or one inside an expression.
            (self.at, self.cut) = (from, false);
            value = vec![("value", self.value(out, 0, &mut Vec::new())?)];
        }
        self.end()?;
        value.push(("outputs", names(out, &found)));
        if !plain {
            value.push(("results", PV::List(results)));
        }
        Ok(value)
    }
    /// The left side has names and lists of them.
    fn left(&mut self, out: &mut Out, depth: u64, names: &mut Vec<&'t [u8]>) -> Result<PV, Stop> {
        if depth == MAX_DEPTH {
            return bad(DEEP);
        }
        let end: &[u8] = match self.peek() {
            b"[" => b"]",
            b"(" => b")",
            _ => {
                let name = self.name()?;
                names.push(name);
                return Ok(PV::map(vec![("ref", out.text(name))]));
            }
        };
        self.step();
        Ok(PV::List(self.list(end, |c| c.left(out, depth + 1, names))?))
    }
    /// The type of a parameter as it is written, without spaces.
    fn kind(&mut self, text: &mut Vec<u8>, depth: u64) -> Result<(), Stop> {
        if depth == MAX_DEPTH {
            return bad(DEEP);
        }
        if self.is(b"(") {
            text.push(b'(');
            loop {
                self.kind(text, depth + 1)?;
                if !self.is(b",") {
                    break;
                }
                text.push(b',');
            }
            self.take(b")")?;
            text.push(b')');
        } else if self.is(b"?") {
            text.push(b'?');
        } else {
            let name = self.name()?;
            text.extend_from_slice(name);
            if name == b"tensor" {
                self.take(b"<")?;
                text.push(b'<');
                if self.peek() != b">" {
                    text.extend_from_slice(if self.is(b"?") { b"?" } else { self.name()? });
                }
                self.take(b">")?;
                text.push(b'>');
            }
        }
        while self.peek() == b"[" && self.ahead(1) == b"]" {
            self.step();
            self.step();
            text.extend_from_slice(b"[]");
        }
        Ok(())
    }
    /// `name: type = default`
    fn parameter(&mut self, out: &mut Out) -> Result<PV, Stop> {
        let name = self.name()?;
        self.take(b":")?;
        let mut text = Vec::new();
        self.kind(&mut text, 0)?;
        let mut v = vec![("name", out.text(name)), ("type", out.text(&text))];
        if self.is(b"=") {
            v.push(("default", self.value(out, 0, &mut Vec::new())?));
        }
        Ok(PV::map(v))
    }
}

fn names(out: &mut Out, list: &[&[u8]]) -> PV {
    PV::List(list.iter().map(|n| out.text(n)).collect())
}

/// The dtype by the kind of item and its bits.
fn dtype(item: u64, bits: u64) -> Option<&'static str> {
    Some(match (item, bits) {
        (0, 16) => "F16",
        (0, 32) => "F32",
        (0, 64) => "F64",
        (1 | 2, 8) => "U8",
        (1 | 2, 16) => "U16",
        (1 | 2, 32) => "U32",
        (1 | 2, 64) => "U64",
        (3 | 4, 8) => "I8",
        (3 | 4, 16) => "I16",
        (3 | 4, 32) => "I32",
        (3 | 4, 64) => "I64",
        (5, 1 | 8) => "BOOL",
        _ => return None,
    })
}

impl St {
    fn tensor(&self, f: &File, out: &mut Out) -> Result<(), Stop> {
        let b = f.get(0, 4)?;
        let version = [&digits(b[2].into())[..], b".", &digits(b[3].into())].concat();
        let text = out.text(&version);
        out.root(PV::map(vec![("form", PV::Str("tensor")), ("version", text)]));
        if version != b"1.0" {
            return unsupported("the version of the tensor is not 1.0");
        }
        f.get(0, HEADER)?;
        let (length, rank, bits, code) = (f.u32(4)?, f.u32(8)?, f.u32(44)?, f.u32(48)?);
        let dims = (0..8).map(|i| f.u32(12 + 4 * i)).collect::<Result<Vec<_>, _>>()?;
        if rank > 8 || !(1..=64).contains(&bits) || dims[rank as usize..].iter().any(|n| *n != 0) {
            return bad("the shape or the type of the tensor cannot be right");
        }
        let shape = &dims[..rank as usize];
        let need = shape.iter().try_fold(1u64, |n, d| n.checked_mul(*d)).and_then(|n| n.checked_mul(bits));
        if need.map(|n| n.div_ceil(8)) != Some(length) {
            return bad("the tensor does not have as many bytes as its shape and type need");
        }
        // Older tools had four zeros more.
        let old = f.end() == HEADER + 4 + length;
        if old && f.u32(HEADER)? != 0 {
            return bad("there is something after the tensor");
        }
        let (vendor, mut item, at) = (code >> 16, code & 0xFFFF, HEADER + 4 * u64::from(old));
        if vendor == 0 && item == 1 && f.u32(52)? != 0 {
            item = 4;
        }
        f.has(at, length)?;
        if f.end() > at + length {
            return bad("there is something after the tensor");
        }
        let mut value = vec![("name", PV::Str("tensor"))];
        value.extend(dtype(item, bits).filter(|_| vendor == 0).map(|t| ("dtype", PV::Str(t))));
        value.extend([
            ("shape", PV::List(shape.iter().map(|n| PV::int(*n)).collect())),
            ("bits", PV::int(bits)),
            ("vendor", PV::int(vendor)),
            ("item_type", PV::int(code & 0xFFFF)),
            ("quantized", PV::Bool(vendor == 0 && matches!(item, 2 | 3))),
            ("parameters", PV::List((0..8).map(|i| Ok(PV::int(f.u32(52 + 4 * i)?))).collect::<Result<_, Stop>>()?)),
            ("nbytes", PV::int(length)),
        ]);
        out.add(NodeTarget::SelfNode, "tensor", Some((at, length)), PV::map(value));
        Ok(())
    }

    fn begin(&mut self, f: &File, out: &mut Out) -> Result<bool, Stop> {
        if f.get(0, 2)? == b"\x4E\xEF" {
            return self.tensor(f, out).map(|()| true);
        }
        let Some(s) = statement(f, 0, b";")? else {
            return Err(Stop::Miss(Miss::Cut));
        };
        match s.tokens[..] {
            [b"version", version] if version.contains(&b'.') && version.iter().all(|c| c.is_ascii_digit() || *c == b'.') => {
                if version != b"1.0" {
                    let text = out.text(version);
                    out.root(PV::map(vec![("form", PV::Str("graph")), ("version", text)]));
                    return unsupported("the version of the graph is not 1.0");
                }
                (self.at, self.form) = (s.end, 1);
            }
            [first, ..] if matches!(first[0], b'"' | b'\'') => {
                out.root(PV::map(vec![("form", PV::Str("quantization"))]));
                self.form = 4;
            }
            _ => return bad("it does not begin as a file of NNEF"),
        }
        Ok(false)
    }

    fn graph(&mut self, f: &File, out: &mut Out) -> Result<(), Stop> {
        let Some(s) = statement(f, self.at, b";{")? else {
            return Err(Stop::Miss(Miss::Cut));
        };
        let mut c = Cur::new(&s.tokens);
        let kind = c.name()?;
        if kind == b"extension" && s.stop == b';' {
            let mut found = self.extensions.clone();
            while c.at < s.tokens.len() {
                if !found.is_empty() {
                    found.push(b' ');
                }
                found.extend_from_slice(c.name()?);
            }
            if found.len() as u64 > 1 << 16 {
                return bad("there are too many extensions");
            }
            (self.extensions, self.at) = (found, s.end);
            return Ok(());
        }
        if kind == b"fragment" {
            return self.fragment(f, out, &s, c);
        }
        if kind != b"graph" || s.stop != b'{' {
            return bad("something else is where the graph has to begin");
        }
        let name = c.name()?;
        c.take(b"(")?;
        let inputs = c.list(b")", Cur::name)?;
        c.take(b"->")?;
        c.take(b"(")?;
        let outputs = c.list(b")", Cur::name)?;
        c.end()?;
        let mut value = vec![("form", PV::Str("graph")), ("version", PV::Str("1.0"))];
        if !self.extensions.is_empty() {
            let list: Vec<&[u8]> = self.extensions.split(|c| *c == b' ').collect();
            value.push(("extensions", names(out, &list)));
        }
        value.extend([("name", out.text(name)), ("inputs", names(out, &inputs)), ("outputs", names(out, &outputs))]);
        out.root(PV::map(value));
        (self.at, self.form) = (s.end, 2);
        Ok(())
    }

    /// An operation that the file defines: all of it at once.
    fn fragment(&mut self, f: &File, out: &mut Out, head: &Statement, mut c: Cur) -> Result<(), Stop> {
        let name = c.name()?;
        let mut value = vec![("name", out.text(name))];
        if c.is(b"<") {
            c.take(b"?")?;
            let default = if c.is(b"=") { Some(c.name()?) } else { None };
            c.take(b">")?;
            value.push(("generic", default.map_or(PV::Bool(true), |t| out.text(t))));
        }
        c.take(b"(")?;
        let parameters = c.list(b")", |c| c.parameter(out))?;
        c.take(b"->")?;
        c.take(b"(")?;
        let results = c.list(b")", |c| c.parameter(out))?;
        c.end()?;
        value.extend([("parameters", PV::List(parameters)), ("results", PV::List(results))]);
        let (mut at, mut inside) = (head.end, Vec::new());
        while head.stop == b'{' {
            let Some(s) = statement(f, at, b";}")? else {
                return Err(Stop::Miss(Miss::Cut));
            };
            at = s.end;
            if at - head.start > MAX_FRAGMENT {
                return bad("an operation that the file defines is too long");
            }
            if s.stop == b'}' {
                if !s.tokens.is_empty() {
                    return bad("the graph ends inside a statement");
                }
                break;
            }
            inside.push(((s.start, s.end - s.start), Cur::new(&s.tokens).assignment(out)?));
        }
        let node = out.add(NodeTarget::SelfNode, "fragment", Some((head.start, at - head.start)), PV::map(value));
        for (span, v) in inside {
            out.add(node, "assignment", Some(span), PV::map(v));
        }
        self.at = at;
        Ok(())
    }

    fn operation(&mut self, f: &File, out: &mut Out) -> Result<(), Stop> {
        let Some(s) = statement(f, self.at, b";}")? else {
            return Err(Stop::Miss(Miss::Cut));
        };
        if s.stop == b'}' {
            if !s.tokens.is_empty() {
                return bad("the graph ends inside a statement");
            }
            (self.at, self.form) = (s.end, 3);
            return Ok(());
        }
        let value = Cur::new(&s.tokens).assignment(out)?;
        out.add(NodeTarget::SelfNode, "operation", Some((s.start, s.end - s.start)), PV::map(value));
        self.at = s.end;
        Ok(())
    }

    fn entry(&mut self, f: &File, out: &mut Out) -> Result<bool, Stop> {
        let Some(s) = statement(f, self.at, b";")? else {
            return Ok(true);
        };
        let mut c = Cur::new(&s.tokens);
        let name = c.string()?;
        c.take(b":")?;
        let mut value = vec![("name", out.text(name))];
        value.extend(c.call(out, 0, &mut Vec::new())?);
        c.end()?;
        out.add(NodeTarget::SelfNode, "entry", Some((s.start, s.end - s.start)), PV::map(value));
        self.at = s.end;
        Ok(false)
    }
}

impl Walk for St {
    const CUT: &'static str = "the file ends inside a statement or the tensor";

    fn next(&mut self, f: &File, out: &mut Out) -> Result<bool, Stop> {
        match self.form {
            0 => return self.begin(f, out),
            1 => self.graph(f, out)?,
            2 => self.operation(f, out)?,
            4 => return self.entry(f, out),
            _ => {
                if !matches!(statement(f, self.at, b""), Ok(None)) {
                    let left = f.end().saturating_sub(self.at);
                    f.up_to(self.at, left.min(MAX_STATEMENT))?;
                    out.add(NodeTarget::SelfNode, "rest", Some((self.at, left)), PV::Null);
                }
                return Ok(true);
            }
        }
        Ok(false)
    }
}

/// The version and a graph, an entry in a file named `graph.quant`, or a tensor.
fn is(b: &[u8], name: &str) -> bool {
    if b.starts_with(b"\x4E\xEF") {
        return b.len() >= 12 && b[2] == 1 && b[3] == 0 && b[8] <= 8 && b[9..12] == [0; 3];
    }
    let (mut i, mut found) = (0, Vec::new());
    while i < b.len() {
        let n = token(&b[i..]);
        if n == 0 {
            break;
        }
        if !blank(&b[i..]) {
            found.push(&b[i..i + n]);
        }
        i += n;
    }
    match found[..] {
        [b"version", _, b";", ref rest @ ..] => rest.windows(3).any(|w| w[0] == b"graph" && w[2] == b"("),
        [text, b":", _, b"(", ..] => name.ends_with("graph.quant") && matches!(text[0], b'"' | b'\''),
        _ => false,
    }
}

#[derive(Default)]
pub struct Nnef(Walker<St>);

impl Plugin for Nnef {
    fn manifest() -> Manifest<'static> {
        Manifest {
            id: "nnef",
            version: "0.2.0",
            kind: Kind::Native,
            abi_version: 1,
            architecture: None,
            roles: vec![Role::Parser],
            identification: Identification {
                extensions: vec![".nnef", ".quant"],
                magic: vec![(0, b"\x4E\xEF")],
                rank: Rank::Structure,
                supersedes: vec![],
                load_policy: LoadPolicy::Full,
                claims: vec![],
                container: Some(Container { enumerates: true, random_access: false }),
            },
            profiles: vec![],
            unipath_drivers: vec!["ns+nnef"],
            value_layout_cddl: None,
            runtime_requirements: vec![],
            inputs: 1,
            takes: vec![],
        }
    }

    fn new() -> Self {
        Nnef::default()
    }

    fn probe(&mut self, name: &str, input: &Input) -> Probe {
        probe_head(input, 4096, |b| Probe::Is(is(b, name)))
    }

    fn step<'a>(&'a mut self, input: &'a Input<'a>) -> Output<'a> {
        self.0.step(input)
    }
}

export_plugin!(pparse_plugin_v1_nnef, Nnef);
