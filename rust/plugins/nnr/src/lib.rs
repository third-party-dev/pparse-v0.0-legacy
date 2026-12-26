//! The parser for NNR, the neural network coding of MPEG (ISO/IEC 15938-17), profiles 0 and 1.
//! Format notes: `packages/thirdparty_pparse/docs/formats/FORMAT-nnr.md`.
//!
//! A file is a row of units. The root's value is `{profile, units}` and, from the model's parameter set, `{qp_density,
//! quantization_parameter, base_model, metric, performance}` where it has them. The children, in the order of the file:
//!
//! * `tensor` `{name, dtype, shape, payload, unit}`, one for each name of a data unit. Its span is in a source that the codec
//!   `deepcabac` makes of the unit, or in the file for values that are not packed. If `update` is true, the values are to be
//!   added to those of an earlier file. A tensor whose values cannot be read has an error that says why, and no span.
//! * `unit` `{type, unit}` for the others; the model's topology has `{format, compression, names}`, and what it is identified as.
//!
//! A data unit in several parts is one again. What an update leaves out because the receiver has it is read from the files that the
//! user names: the levels of the updates before (`earlier`) and the shapes of the model (`shapes`). Not read: decomposed tensors, local
//! parameter sets.
#![cfg_attr(target_arch = "wasm32", no_std)]
#![deny(unsafe_code)]

extern crate alloc;

mod bits;
mod chain;
mod header;

use alloc::vec;
use alloc::vec::Vec;
use alloc::collections::BTreeMap;
use bits::{Bits, Res, Stop};
use chain::{Ask, Chain, File, Given, Key, Needs, R_FILE};
use header::{Data, Shapes, Stream, Unit};
use pparse_sdk::cbor::Value;
use pparse_sdk::live::{Cx, Flow, Live, State};
use pparse_sdk::msg::*;
use pparse_sdk::pool::*;
use pparse_sdk::reads::{Miss, Reads};
use pparse_sdk::{Plugin, Probe, export_plugin};

/// How each file begins: a unit of four bytes, then the profile.
const START: [u8; 3] = [0, 4, 2];
/// The long form of a length is only for these.
const LONG: u64 = 32768;
/// Length, kind and part.
const MAX_COMMON: u64 = 6;
const FIRST: u64 = 4096;
const MAX_HEADER: u64 = 4 << 20;
const PROBED: u64 = 4096;
const OPS: usize = 512;
const TOPOLOGIES: [&str; 7] = ["unrecognized", "NNEF", "ONNX", "PyTorch", "TensorFlow", "pruning", "names"];
const REFERENCES: u64 = 6;

const R_BYTES: u64 = 1;
const R_JOIN: u64 = 2;
const R_DERIVE: u64 = 3;
const R_IDENT: u64 = 4;
const R_LEVELS: u64 = 5;

#[derive(Default)]
struct St {
    /// The next unit, from the start of the file, and its number.
    at: u64,
    units: u64,
    stream: Stream,
    /// There is a local parameter set.
    local: bool,
    step: Option<(u64, i64)>,
    /// A data unit that is not reported yet: where its first part is, and the payload of each.
    first: Option<(u64, u64)>,
    parts: Vec<u64>,
    /// How many parts are still to come.
    left: u64,
    joined: Option<u64>,
    reads: Reads,
    /// The file with the shapes, the updates before this one, and at the end this file if it is needed (`own`). Not in a saved state.
    files: Vec<File>,
    /// What was read of them, in a state that was saved.
    kept: Vec<Reads>,
    own: bool,
    /// Where the updates begin.
    updates: usize,
    shapes: Shapes,
    /// The sources made of earlier updates, and the one that was asked for.
    made: BTreeMap<Key, Option<u64>>,
    asked: Option<Key>,
}

impl State for St {
    fn decode(v: &Value, _: Span) -> Option<St> {
        if *v == Value::Null {
            return Some(St::default());
        }
        let mut r = StateReader::new(v, "n")?;
        let mut st = St { at: r.u64()?, units: r.u64()?, left: r.u64()?, ..St::default() };
        st.stream = Stream { profile: r.u64()?, indexed: r.u64()? == 1, parents: r.u64()? == 1 };
        st.local = r.u64()? == 1;
        let (set, density, parameter) = (r.u64()? == 1, r.u64()?, r.u64()? as i64 - (1 << 13));
        st.step = set.then_some((density, parameter));
        let (set, at, number) = (r.u64()? == 1, r.u64()?, r.u64()?);
        st.first = set.then_some((at, number));
        st.joined = r.u64()?.checked_sub(1);
        for v in r.list()? {
            let Value::Int(n) = v else { return None };
            st.parts.push(u64::try_from(*n).ok()?);
        }
        st.reads = Reads::read(&mut r)?;
        st.own = r.u64()? == 1;
        let key = |k: &[u64]| (k[0], k[1], k[2] == 1);
        let mut numbers = Vec::new();
        for v in r.list()? {
            let Value::Int(n) = v else { return None };
            numbers.push(u64::try_from(*n).ok()?);
        }
        st.made = numbers.chunks_exact(4).map(|k| (key(k), k[3].checked_sub(1))).collect();
        st.asked = numbers.chunks_exact(4).remainder().get(..3).map(key);
        for _ in 0..r.u64()? {
            st.kept.push(Reads::read(&mut r)?);
        }
        Some(st)
    }

    fn encode(&self, pool: &mut Pool) -> PV {
        let (s, (density, parameter), (at, number)) = (&self.stream, self.step.unwrap_or_default(), self.first.unwrap_or_default());
        let mut out = vec![PV::Str("n")];
        let parameter = (parameter + (1 << 13)) as u64;
        let numbers = [self.at, self.units, self.left, s.profile, s.indexed.into(), s.parents.into(), self.local.into(), self.step.is_some().into(), density, parameter];
        out.extend(numbers.map(PV::int));
        out.extend([self.first.is_some().into(), at, number, self.joined.map_or(0, |n| n + 1)].map(PV::int));
        out.push(PV::List(self.parts.iter().copied().map(PV::int).collect()));
        out.push(self.reads.encode(pool));
        out.push(PV::int(self.own.into()));
        let key = |k: &Key| [k.0, k.1, k.2.into()];
        let made = self.made.iter().flat_map(|(k, s)| key(k).into_iter().chain([s.map_or(0, |s| s + 1)]));
        out.push(PV::List(made.chain(self.asked.iter().flat_map(key)).map(PV::int).collect()));
        out.push(PV::int((self.files.len() + self.kept.len()) as u64));
        out.extend(self.kept.iter().chain(self.files.iter().map(|f| &f.reads)).map(|r| r.encode(pool)));
        PV::List(out)
    }
}

enum Body {
    Start(u64),
    Set(header::Set),
    Topology { format: u64, compression: u64, names: Vec<Vec<u8>> },
    Data(Data),
    Other,
}

/// The header of the unit at the beginning of `data`, and what is wrong with it. The error is `More`, or the length cannot be right.
fn header(data: &[u8], s: Stream, shapes: &Shapes) -> Res<(Unit, Body, Option<Stop>)> {
    let mut b = Bits { data, at: 0 };
    let mut u = header::unit(&mut b)?;
    let (body, end) = match u.kind {
        header::STR => (Body::Start(b.u(8)?), Ok(())),
        header::MPS => {
            let mut set = header::Set::default();
            let end = header::set(&mut b, &mut set, s.profile);
            (Body::Set(set), end)
        }
        header::TPL => {
            let (format, compression) = (b.u(8)?, b.u(8)?);
            let names = if format == REFERENCES && compression == 0 { header::names(&mut b) } else { Ok(Vec::new()) };
            let end = names.as_ref().map(drop).map_err(|e| *e);
            (Body::Topology { format, compression, names: names.unwrap_or_default() }, end)
        }
        header::NDU => {
            let mut d = Data::default();
            let end = header::data(&mut b, &mut d, s, shapes);
            (Body::Data(d), end)
        }
        _ => (Body::Other, Ok(())),
    };
    if end == Err(Stop::More) {
        return Err(Stop::More);
    }
    if end.is_ok() {
        u.header = b.at.div_ceil(8);
    }
    Ok((u, body, end.err()))
}

impl St {
    /// The header of the unit at an offset.
    fn unit(&self, input: &Input, at: u64) -> Result<Res<(Unit, Body, Option<Stop>)>, Miss> {
        let offset = input.span.offset + at;
        let left = input.span.length - at;
        let mut want = FIRST.min(left);
        loop {
            let data = self.reads.near(offset, want, FIRST)?;
            let size = header::unit(&mut Bits { data, at: 0 }).map(|u| u.length);
            let most = size.unwrap_or(left).min(left).min(MAX_HEADER);
            // A header does not go on in the next unit.
            let own = &data[..data.len().min(size.unwrap_or(u64::MAX) as usize)];
            match header(own, self.stream, &self.shapes) {
                Err(Stop::More) if want < most => want = (want * 8).min(most),
                r => return Ok(r),
            }
        }
    }

    fn walk(&mut self, cx: &mut Cx, input: &Input) -> Result<Flow, Miss> {
        let span = input.span;
        let me = NodeTarget::SelfNode;
        loop {
            if cx.ops.len() >= OPS {
                return Ok(Flow::Again);
            }
            if self.first.is_some() && self.left == 0 {
                match self.tensors(cx, input, None)? {
                    Some(flow) => return Ok(flow),
                    None => continue,
                }
            }
            let left = span.length - self.at;
            if left == 0 && self.units > 0 {
                if self.first.is_some() {
                    self.tensors(cx, input, Some("the last parts of the data unit are missing"))?;
                }
                return Ok(Flow::Done(span.length));
            }
            let offset = span.offset + self.at;
            let b = self.reads.near(offset, MAX_COMMON.min(left), FIRST)?;
            let cut = Flow::Fail(ErrorCode::Truncated, "the file ends inside a unit");
            if self.units == 0 && !b.iter().zip(&START).all(|(a, b)| a == b) {
                return Ok(Flow::Fail(ErrorCode::Malformed, "this is no NNR file"));
            }
            let Ok(size) = header::unit(&mut Bits { data: b, at: 0 }).map(|u| u.length) else {
                if left >= MAX_COMMON {
                    return Ok(self.lost(cx));
                }
                return Ok(cut);
            };
            if size < if b[0] & 128 == 0 { 3 } else { 5 } {
                return Ok(self.lost(cx));
            }
            if size > left {
                return Ok(cut);
            }
            // All of it has to be there, not only the header.
            let (u, body, wrong) = match self.unit(input, self.at)? {
                Ok(x) => x,
                Err(_) => (Unit { length: size, kind: u64::from(b[if size >= LONG { 4 } else { 2 }] >> 2), ..Unit::default() }, Body::Other, Some(Stop::Bad("the header is longer than the unit"))),
            };
            if self.units == 0 {
                let Body::Start(profile) = body else { return Ok(Flow::Fail(ErrorCode::Malformed, "this is no NNR file")) };
                if profile > 1 {
                    return Ok(Flow::Fail(ErrorCode::Unsupported, "the profile is not known"));
                }
                self.stream.profile = profile;
                cx.ops.push(POp::Set { node: me, path: Vec::new(), value: PV::map(vec![("profile", PV::int(profile))]) });
            }
            // The parts of a data unit have the same header, but for what counts them.
            if let Some((first, _)) = self.first {
                let same = u.kind == header::NDU && u.part == Some(self.left) && self.unit(input, first)?.is_ok_and(|(f, ..)| {
                    let read = |at: u64, u: &Unit| self.reads.get(span.offset + at + u.common as u64, (u.header - u.common) as u64);
                    f.header == u.header && matches!((read(first, &f), read(self.at, &u)), (Ok(a), Ok(b)) if a == b)
                });
                if !same {
                    self.tensors(cx, input, Some("parts of the data unit are missing"))?;
                    continue;
                }
                self.parts.extend([self.at + u.header as u64, size - u.header as u64]);
                self.left -= 1;
                self.passed(cx, size);
                continue;
            }
            let mut value = vec![("type", PV::Str(header::KINDS.get(u.kind as usize).unwrap_or(&"unknown"))), ("unit", PV::int(self.units))];
            let payload = Range { source: span.source, offset: offset + u.header as u64, length: size - u.header as u64 };
            let mut found = None;
            match body {
                Body::Data(d) if !d.names.is_empty() => {
                    self.first = Some((self.at, self.units));
                    self.parts = vec![self.at + u.header as u64, payload.length];
                    self.left = u.part.unwrap_or(1).saturating_sub(1);
                    self.passed(cx, size);
                    if u.part.is_some() && u.independent {
                        self.tensors(cx, input, Some("parts of a data unit that can be decoded alone are not supported"))?;
                    }
                    continue;
                }
                Body::Set(s) => {
                    self.stream.indexed |= s.indexed;
                    self.stream.parents |= s.parents;
                    self.step = self.step.or(s.step);
                    let mut more = Vec::new();
                    if let Some((density, parameter)) = s.step {
                        more.extend([("qp_density", PV::int(density)), ("quantization_parameter", PV::Int(parameter.into()))]);
                    }
                    for (k, v) in [("base_model", &s.base_model), ("metric", &s.metric)] {
                        if let Some(v) = v {
                            more.push((k, cx.pool.text(v)));
                        }
                    }
                    if let Some(p) = s.performance {
                        more.push(("performance", PV::Float64(f64::from(p).to_bits())));
                    }
                    cx.ops.extend(more.into_iter().map(|(k, value)| POp::Set { node: me, path: vec![PV::Str(k)], value }));
                }
                Body::Topology { format, compression, names } => {
                    if compression == 0 && (1..5).contains(&format) && payload.length > 0 {
                        if !input.replies.iter().any(|r| r.id == R_IDENT) {
                            let name = cx.pool.file_name([&b"model.nnef"[..], b"model.onnx", b"model.pt", b"model.pb"][format as usize - 1]);
                            return Ok(Flow::Wait(vec![PReq::Identify { id: R_IDENT, name, range: payload }]));
                        }
                        found = cx.pool.identified(input, R_IDENT);
                    }
                    value.push(("format", PV::Str(TOPOLOGIES.get(format as usize).unwrap_or(&"unknown"))));
                    value.push(("compression", PV::int(compression)));
                    if !names.is_empty() {
                        let names = names.iter().map(|n| cx.pool.text(n)).collect();
                        value.push(("names", PV::List(names)));
                    }
                }
                _ => self.local |= u.kind == header::LPS,
            }
            let local = cx.ops.len() as u64;
            cx.ops.push(POp::Add { local, parent: me, kind: "unit", span: Some(Span { source: span.source, offset, length: size }), value: PV::map(value) });
            if let Some((parser, fixed)) = found {
                let inner = Span { source: payload.source, offset: payload.offset, length: payload.length };
                cx.ops.push(POp::Thunk { local: local + 1, parent: NodeTarget::Local(local), parser, fixed, init: PV::Null, span: inner, required: false, kind: None });
            }
            if let Some(w) = wrong {
                error(cx, NodeTarget::Local(local), w);
            }
            self.passed(cx, size);
            if self.units == 1 || !input.replies.is_empty() {
                return Ok(Flow::Again);
            }
        }
    }

    /// The unit is done.
    fn passed(&mut self, cx: &mut Cx, size: u64) {
        self.at += size;
        self.units += 1;
        cx.ops.push(POp::Set { node: NodeTarget::SelfNode, path: vec![PV::Str("units")], value: PV::int(self.units) });
        if self.reads.size() > MAX_HEADER {
            self.reads.clear();
        }
    }

    /// The length of a unit cannot be right, so nothing behind it can be found.
    fn lost(&self, cx: &mut Cx) -> Flow {
        cx.ops.push(POp::Error { node: NodeTarget::SelfNode, code: ErrorCode::Malformed, message: "a unit has a length that cannot be right; the rest is not read" });
        Flow::Done(self.at)
    }

    /// Report the tensors of the data unit in `first`. `Some` if there is something to wait for.
    fn tensors(&mut self, cx: &mut Cx, input: &Input, why: Option<&'static str>) -> Result<Option<Flow>, Miss> {
        let Some((first, number)) = self.first else { return Ok(None) };
        let Ok((_, Body::Data(d), wrong)) = self.unit(input, first)? else { return Ok(Some(Flow::Fail(ErrorCode::Internal, "the data unit cannot be read again"))) };
        let source = match why.map(Stop::Bad).or(wrong) {
            Some(w) => Err(w),
            None => match self.source(input, &d) {
                Ok(Ok(source)) => Ok(source),
                Ok(Err(request)) => return Ok(Some(Flow::Wait(vec![request]))),
                Err(w) => Err(w),
            },
        };
        let dims = d.dims.as_deref();
        let mut at = [0; 6];
        if let (Ok((_, start)), Some(order), Some(dims)) = (&source, d.coded(), dims) {
            let mut offset = *start;
            for i in order {
                at[i] = offset;
                offset += 4 * count(&d, dims, i);
            }
        }
        for (i, name) in d.names.iter().enumerate() {
            let mut value = vec![("name", cx.pool.text(name)), ("dtype", PV::Str(if d.payload == header::INT { "I32" } else { "F32" }))];
            // All but the first are vectors.
            let shape = dims.map(|s| if i == 0 { s } else { &s[..1.min(s.len())] });
            value.push(("shape", shape.map_or(PV::Null, |s| PV::List(s.iter().copied().map(PV::int).collect()))));
            value.extend([("payload", PV::Str(header::PAYLOADS.get(d.payload as usize).unwrap_or(&"unknown"))), ("unit", PV::int(number))]);
            if d.parent {
                value.push(("update", PV::Bool(true)));
            }
            let span = match (&source, dims) {
                (Ok((source, _)), Some(dims)) => Some(Span { source: *source, offset: at[i], length: 4 * count(&d, dims, i) }),
                _ => None,
            };
            let local = cx.ops.len() as u64;
            cx.ops.push(POp::Add { local, parent: NodeTarget::SelfNode, kind: "tensor", span, value: PV::map(value) });
            if let Err(w) = source {
                error(cx, NodeTarget::Local(local), w);
            }
        }
        (self.first, self.joined, self.left) = (None, None, 0);
        self.parts.clear();
        Ok(if input.replies.is_empty() { None } else { Some(Flow::Again) })
    }

    /// The source with the values of a data unit and where they begin, or what to ask for first.
    fn source(&mut self, input: &Input, d: &Data) -> Res<Result<(u64, u64), PReq>> {
        let bad = |w| Err(Stop::Unsupported(w));
        let total = d.total()?;
        let reply = |id| input.replies.iter().find(|r| r.id == id).map(|r| &r.result);
        // One span with the payload.
        let span = match (&self.parts[..], self.joined) {
            ([at, length], _) => Span { source: input.span.source, offset: input.span.offset + at, length: *length },
            (parts, joined) => {
                let length = parts.chunks(2).map(|p| p[1]).sum();
                match (joined, reply(R_JOIN)) {
                    (Some(source), _) | (None, Some(&ReplyResult::Source(source))) => {
                        self.joined = Some(source);
                        Span { source, offset: 0, length }
                    }
                    (None, None) => {
                        let inputs = parts.chunks(2).map(|p| Span { source: input.span.source, offset: input.span.offset + p[0], length: p[1] }).collect();
                        return Ok(Err(PReq::Derive { id: R_JOIN, codec: "join", params: PV::Null, inputs }));
                    }
                    _ => return bad("the parts of the unit cannot be joined"),
                }
            }
        };
        if d.payload == header::RAW {
            return if span.length == total { Ok(Ok((span.source, span.offset))) } else { Err(Stop::Bad("the values do not have the length that the shape says")) };
        }
        match reply(R_DERIVE) {
            Some(ReplyResult::Source(s)) => return Ok(Ok((*s, 0))),
            Some(_) => return bad("the deepcabac codec is not available"),
            None => {}
        }
        // What it needs may be in this file as well.
        if d.parent && d.node.is_some_and(|n| n.2 > 0) && !self.own {
            self.own = true;
            self.files.push(File::new(input.span, Reads::default()));
        }
        if let Some(request) = self.index(input)? {
            return Ok(Err(request));
        }
        let from = self.updates.min(self.files.len());
        match (Chain { files: &self.files[from..], made: &self.made }).needs(d, self.stream.profile) {
            Ok(needs) => Ok(Err(derive(R_DERIVE, d, self.stream.profile, self.step.filter(|_| !self.local), span, needs, false)?)),
            Err(Ask::No(w)) => Err(w),
            Err(Ask::For(key, request)) => {
                self.asked = Some(key);
                Ok(Err(request))
            }
        }
    }

    /// Read the headers of the other files, as far as that was not done: the bytes that are needed, if some are.
    fn index(&mut self, input: &Input) -> Res<Option<PReq>> {
        for (i, f) in self.files.iter_mut().enumerate().filter(|(_, f)| !f.done) {
            match f.index(&self.shapes) {
                Ok(end) => end?,
                Err(Miss::Need) => return Ok(Some(f.reads.request_from(input, R_FILE + i as u64, f.span.source))),
                Err(Miss::Cut) => return Err(Stop::Bad("a file that was given (--earlier, --shapes) is not whole")),
            }
            if i < self.updates {
                self.shapes = f.shapes();
            }
        }
        Ok(None)
    }

    /// Take what was asked for of the other files, and read their headers before anything else.
    fn prepare(&mut self, input: &Input, given: &Given) -> Option<Flow> {
        if self.files.is_empty() {
            self.updates = given.shapes.iter().len();
            let mut kept = core::mem::take(&mut self.kept).into_iter();
            let own = self.own.then_some(input.span);
            self.files = given.shapes.iter().chain(&given.earlier).copied().chain(own).map(|s| File::new(s, kept.next().unwrap_or_default())).collect();
        }
        for (i, f) in self.files.iter_mut().enumerate() {
            f.reads.take_from(input, R_FILE + i as u64, f.span.offset + f.span.length, f.span.source);
        }
        if let (Some(r), Some(key)) = (input.replies.iter().find(|r| r.id == R_LEVELS), self.asked) {
            self.asked = None;
            self.made.insert(key, if let ReplyResult::Source(s) = r.result { Some(s) } else { None });
        }
        match self.index(input) {
            Ok(None) => None,
            Ok(Some(request)) => Some(Flow::Wait(vec![request])),
            Err(Stop::Bad(m) | Stop::Unsupported(m)) => Some(Flow::Fail(ErrorCode::Malformed, m)),
            Err(Stop::More) => Some(Flow::Fail(ErrorCode::Malformed, "a file that was given is not whole")),
        }
    }
}

/// The request for the values of a data unit, or for its levels.
fn derive(id: u64, d: &Data, profile: u64, step: Option<(u64, i64)>, payload: Span, needs: Needs, levels: bool) -> Res<PReq> {
    let bad = |w| Err(Stop::Unsupported(w));
    let (dims, order) = (d.dims.as_deref().unwrap_or(&[]), d.coded().unwrap_or_default());
    let quantized = d.payload != header::INT;
    // A unit that leaves it out means 9: a stream of the standard's test model whose values another one has too is read so, bit for bit.
    let flags = d.flags.unwrap_or(9);
    let matrix = |i: &usize| {
        let n = |v: &[u64]| v.iter().product::<u64>();
        PV::List(vec![PV::int(dims.first().copied().unwrap_or(1)), PV::int(if *i == 0 { n(dims.get(1..).unwrap_or(&[])) } else { 1 })])
    };
    let mut params = vec![
        ("name", PV::Str("nnr")),
        ("tensors", PV::List(order.iter().map(matrix).collect())),
        ("quantized", PV::Bool(quantized)),
        ("dependent", PV::Bool(d.dependent)),
        ("scan_order", PV::int(d.order)),
        ("profile", PV::int(profile)),
    ];
    params.extend(if profile == 0 { [("unary_flags", PV::int(flags)), ("writer", PV::Null)] } else { [("unary_flags", PV::int(flags + 1)), ("prefix_shifts", PV::int(31))] });
    if d.parent {
        params.push(("parent", PV::Bool(true)));
    }
    if quantized {
        let Some((density, parameter)) = step else { return bad("the step size of the values is not known") };
        params.extend([("qp_density", PV::int(density)), ("quantization_parameter", PV::Int(parameter.into()))]);
    }
    if let Some((book, zero)) = &d.book {
        params.extend([("codebook", PV::List(book.iter().map(|n| PV::Int((*n).into())).collect())), ("codebook_zero", PV::int(*zero))]);
    }
    params.extend(needs.below.map(|v| ("below", v)));
    params.extend(needs.history.map(|v| ("history", v)));
    if levels {
        params.push(("levels", PV::Bool(true)));
    }
    let mut inputs = vec![payload];
    inputs.extend(needs.inputs);
    Ok(PReq::Derive { id, codec: "deepcabac", params: PV::map(params), inputs })
}

/// How many values a tensor has; that they are not too many was checked.
fn count(d: &Data, dims: &[u64], i: usize) -> u64 {
    if i == 0 || d.names.len() == 1 { dims.iter().product() } else { dims.first().copied().unwrap_or(1) }
}

fn error(cx: &mut Cx, node: NodeTarget, w: Stop) {
    let (code, message) = match w {
        Stop::More => (ErrorCode::Malformed, "the header is longer than the unit"),
        Stop::Bad(m) => (ErrorCode::Malformed, m),
        Stop::Unsupported(m) => (ErrorCode::Unsupported, m),
    };
    cx.ops.push(POp::Error { node, code, message });
}

#[derive(Default)]
pub struct Nnr {
    live: Live<St>,
    given: Given,
}

impl Plugin for Nnr {
    fn manifest() -> Manifest<'static> {
        Manifest {
            id: "nnr",
            version: "0.2.0",
            kind: Kind::Native,
            abi_version: 1,
            architecture: None,
            roles: vec![Role::Parser],
            identification: Identification {
                extensions: vec![".nnc", ".nctm"],
                magic: vec![(0, &[0, 4, 2, 0]), (0, &[0, 4, 2, 1])],
                rank: Rank::Structure,
                supersedes: vec![],
                load_policy: LoadPolicy::Full,
                claims: vec![],
                container: None,
            },
            profiles: vec![],
            unipath_drivers: vec!["ns+nnr"],
            value_layout_cddl: None,
            runtime_requirements: vec![],
            inputs: 1,
            takes: vec!["earlier", "shapes"],
        }
    }

    fn new() -> Self {
        Nnr::default()
    }

    fn fixed(&mut self, value: &Value<'_>) -> Result<(), StepError<'static>> {
        self.given = Given::read(value).ok_or(StepError { code: ErrorCode::Unsupported, message: "the fixed state must be null or {earlier: [span], shapes: [span]}" })?;
        Ok(())
    }

    /// Four bytes are not much of a signature: the units have to follow each other, and the parameter set is the second.
    fn probe(&mut self, _name: &str, input: &Input) -> Probe {
        let span = input.span;
        let Some(w) = input.windows.first() else {
            return Probe::Read(vec![(R_BYTES, Range { source: span.source, offset: span.offset, length: PROBED.min(span.length) })]);
        };
        let (mut at, mut n) = (0, 0);
        while let Some(rest) = w.data.get(at..).filter(|r| !r.is_empty()) {
            let Ok(u) = header::unit(&mut Bits { data: rest, at: 0 }) else { break };
            let long = rest[0] & 128 != 0;
            let place = match n {
                0 => u.kind == header::STR && u.length == 4,
                1 => u.kind == header::MPS,
                _ => u.kind < 7,
            };
            if !place || u.length < 3 || long && u.length < LONG {
                return Probe::Is(false);
            }
            n += 1;
            at = at.saturating_add(u.length as usize);
        }
        if n >= 3 { Probe::Is(true) } else { Probe::Unknown }
    }

    fn step<'a>(&'a mut self, input: &'a Input<'a>) -> Output<'a> {
        let given = &self.given;
        self.live.step(input, |cx, st| {
            let span = input.span;
            if let Some(flow) = st.prepare(input, given) {
                return flow;
            }
            st.reads.take(input, R_BYTES, span.offset + span.length);
            match st.walk(cx, input) {
                Ok(flow) => flow,
                Err(Miss::Need) => st.reads.ask(input, R_BYTES),
                Err(Miss::Cut) => Flow::Fail(ErrorCode::Truncated, "the file ends inside a unit"),
            }
        })
    }
}

export_plugin!(pparse_plugin_v1_nnr, Nnr);
