//! The safetensors parser plugin (M3 stage 1). Format notes: `packages/thirdparty_pparse/docs/formats/FORMAT-safetensors.md`.
//!
//! * Root node: value `{header_length, data_offset, tensor_count}`.
//! * `metadata` child: the `__metadata__` string map (no span: `deref` does not report one).
//! * One `tensor` child per descriptor, in header order. Its span is the tensor's bytes in the
//!   file (never read, never copied); its value is `{name, dtype, shape, data_offsets, nbytes}`,
//!   plus `error` when the descriptor is wrong in itself. The unipath name of a tensor is
//!   `ns+safetensors:/<name>` (the plugin declares the `ns+safetensors` driver).
//! * Extents of all tensors are checked once the header ends: overlaps, gaps and a data region that
//!   does not end where the last tensor ends become errors on the root node (the tensors stay).
//!
//! This plugin has no JSON code. It reads the 8-byte length, asks the host for a `json` child of kind
//! `object` over the header, and reads the decoded tree with `deref` a page of keys at a time (a
//! header of 100 000 tensors is never held whole in a message). Tensor data is never read.
#![cfg_attr(target_arch = "wasm32", no_std)]
#![deny(unsafe_code)]

extern crate alloc;

use alloc::vec;
use alloc::vec::Vec;
use pparse_sdk::cbor::Value;
use pparse_sdk::dtype::safetensors_bits;
use pparse_sdk::live::{Cx, Flow, Live, State};
use pparse_sdk::msg::*;
use pparse_sdk::pool::*;
use pparse_sdk::{Plugin, Probe, export_plugin};

/// The reference reader caps the header at 100 decimal MB.
const MAX_HEADER: u64 = 100_000_000;
const MAX_META: u64 = 1 << 20;
/// Keys read per page, and metadata entries per page.
const PAGE: u64 = 64;
const META_PAGE: u64 = 128;
const MAX_DIMS: u64 = 64;
const META: &[u8] = b"__metadata__";

#[derive(Default)]
pub struct Safetensors {
    live: Live<St>,
}

const PREFIX: u8 = 0;
const CHILD: u8 = 1;
const KEYS: u8 = 2;
const FIELDS: u8 = 3;
const METADATA: u8 = 4;
/// What follows the object in the header: `idx` is how much of it was read.
const PADDING: u8 = 5;

struct St {
    ph: u8,
    hlen: u64,
    header: NodeRef,
    /// Index of the next key to page in.
    idx: u64,
    /// The current page of keys: (readable as a path, bytes), and the next one to process.
    names: Vec<(bool, Vec<u8>)>,
    pos: usize,
    /// Metadata entries read so far, the next entry to ask for, and whether something was wrong.
    meta: Vec<(Vec<u8>, Vec<u8>)>,
    mfrom: u64,
    meta_bytes: u64,
    meta_bad: bool,
    /// Tensors with a name that cannot be a path: their extents are unknown.
    unread: u64,
    /// begin, end of the tensors (flat), once one is out of order; until then the tensors are
    /// contiguous from 0 to `run`, and nothing is stored per tensor.
    extents: Vec<u64>,
    run: u64,
    ordered: bool,
    count: u64,
}

fn int(v: &Value) -> Option<u64> {
    match v {
        Value::Int(i) if *i >= 0 && *i <= u64::MAX as i128 => Some(*i as u64),
        _ => None,
    }
}

fn bytes<'a>(v: &Value<'a>) -> Option<&'a [u8]> {
    match v {
        Value::Bytes(b) => Some(b),
        _ => None,
    }
}

impl St {
    fn new() -> St {
        St {
            ph: PREFIX,
            hlen: 0,
            header: NodeRef { id: 0, generation: 0 },
            idx: 0,
            names: Vec::new(),
            pos: 0,
            meta: Vec::new(),
            mfrom: 0,
            meta_bytes: 0,
            meta_bad: false,
            unread: 0,
            extents: Vec::new(),
            run: 0,
            ordered: true,
            count: 0,
        }
    }

}

impl State for St {
    fn decode(v: &Value, _: Span) -> Option<St> {
        if *v == Value::Null {
            return Some(St::new());
        }
        let Value::List(items) = v else { return None };
        if items.first()? != &Value::Text("s") {
            return None;
        }
        let mut st = St::new();
        st.ph = int(items.get(1)?)? as u8;
        st.hlen = int(items.get(2)?)?;
        st.header = NodeRef { id: int(items.get(3)?)?, generation: int(items.get(4)?)? };
        st.idx = int(items.get(5)?)?;
        st.pos = int(items.get(6)?)? as usize;
        st.mfrom = int(items.get(7)?)?;
        st.meta_bytes = int(items.get(8)?)?;
        let flags = int(items.get(9)?)?;
        st.meta_bad = flags & 1 != 0;
        st.unread = int(items.get(10)?)?;
        let mut r = StateReader::new(v, "s")?;
        for _ in 1..11 {
            r.u64()?;
        }
        st.extents = r.chunks()?.chunks_exact(8).map(|c| c.try_into().ok().map(u64::from_le_bytes)).collect::<Option<_>>()?;
        st.run = int(items.get(14)?)?;
        st.ordered = int(items.get(15)?)? != 0;
        st.count = int(items.get(16)?)?;
        let Value::List(names) = items.get(12)? else { return None };
        for n in names {
            let Value::List(n) = n else { return None };
            st.names.push((int(n.first()?)? != 0, bytes(n.get(1)?)?.to_vec()));
        }
        let Value::List(meta) = items.get(13)? else { return None };
        for m in meta {
            let Value::List(m) = m else { return None };
            st.meta.push((bytes(m.first()?)?.to_vec(), bytes(m.get(1)?)?.to_vec()));
        }
        Some(st)
    }

    fn encode(&self, pool: &mut Pool) -> PV {
        let n = |x: u64| PV::Int(x as i128);
        let names = self.names.iter().map(|(ok, b)| PV::List(vec![n(*ok as u64), PV::Bytes(pool.add_slice(b))])).collect();
        let meta = self.meta.iter().map(|(k, v)| PV::List(vec![PV::Bytes(pool.add_slice(k)), PV::Bytes(pool.add_slice(v))])).collect();
        let extents: Vec<u8> = self.extents.iter().flat_map(|x| x.to_le_bytes()).collect();
        let extents = pool.chunks(&extents);
        PV::List(vec![
            PV::Str("s"),
            n(self.ph as u64),
            n(self.hlen),
            n(self.header.id),
            n(self.header.generation),
            n(self.idx),
            n(self.pos as u64),
            n(self.mfrom),
            n(self.meta_bytes),
            n(self.meta_bad as u64),
            n(self.unread),
            extents,
            PV::List(names),
            PV::List(meta),
            n(self.run),
            n(self.ordered as u64),
            n(self.count),
        ])
    }
}

/// The bytes of a key or a string value, if it is text (valid or not).
fn text_bytes<'a>(v: &Value<'a>) -> Option<&'a [u8]> {
    match v {
        Value::Text(s) => Some(s.as_bytes()),
        Value::EncodedText { raw, .. } => Some(raw),
        _ => None,
    }
}

fn reply<'a, 'b>(input: &'b Input<'a>, id: u64) -> Option<&'b ReplyResult<'a>> {
    input.replies.iter().find(|r| r.id == id).map(|r| &r.result)
}

/// A page: every item must be a scalar.
fn scalars<'a, 'b>(r: Option<&'b ReplyResult<'a>>) -> Option<Vec<&'b Value<'a>>> {
    let Some(ReplyResult::Deref(DerefResult::List(items))) = r else { return None };
    items.iter().map(|i| if let DerefItem::Scalar(v) = i { Some(v) } else { None }).collect()
}

fn is_kind(r: Option<&ReplyResult>, object: bool) -> bool {
    match r {
        Some(ReplyResult::Deref(DerefResult::Item(DerefItem::Object { .. }))) => object,
        Some(ReplyResult::Deref(DerefResult::Item(DerefItem::Array { .. }))) => !object,
        _ => false,
    }
}

const FIELD_IDS: u64 = 5;

impl St {
    /// The names this step's batch covers: from `pos` up to `META` or `max` names.
    fn batch(&self, max: u64) -> (usize, usize) {
        let mut end = self.pos;
        while end < self.names.len() && (end - self.pos) < max as usize && !(self.names[end].0 && self.names[end].1 == META) {
            end += 1;
        }
        (self.pos, end)
    }

    fn name_path(&self, cx: &mut Cx, i: usize) -> P {
        cx.pool.add_slice(&self.names[i].1)
    }

    fn tensor(&mut self, cx: &mut Cx, i: usize, input: &Input, base: u64) {
        let name = self.names[i].1.clone();
        let mut error: Option<&'static str> = None;
        let dtype: Option<Vec<u8>> = match reply(input, base) {
            Some(ReplyResult::Deref(DerefResult::Item(DerefItem::Scalar(Value::Text(s))))) => Some(s.as_bytes().to_vec()),
            _ => None,
        };
        if dtype.is_none() {
            error = Some("dtype is missing or not a string");
        }
        // Shape: an array of at most 64 non-negative integers.
        let mut shape: Vec<u64> = Vec::new();
        let mut shape_ok = is_kind(reply(input, base + 1), false);
        match scalars(reply(input, base + 2)) {
            Some(v) if shape_ok && v.len() as u64 <= MAX_DIMS => {
                for x in v {
                    match int(x) {
                        Some(d) => shape.push(d),
                        None => shape_ok = false,
                    }
                }
            }
            _ => shape_ok = false,
        }
        if !shape_ok {
            error.get_or_insert("shape must be an array of non-negative integers");
        }
        let mut offsets: Option<(u64, u64)> = None;
        let offs = if is_kind(reply(input, base + 3), false) { scalars(reply(input, base + 4)) } else { None };
        match offs.map(|v| v.iter().map(|x| int(x)).collect::<Vec<_>>()) {
            Some(v) if v.len() == 2 && v.iter().all(|x| x.is_some()) => {
                let (b, e) = (v[0].unwrap_or(0), v[1].unwrap_or(0));
                if b > e {
                    error.get_or_insert("data_offsets are reversed");
                } else {
                    offsets = Some((b, e));
                }
            }
            _ => {
                error.get_or_insert("data_offsets must be two non-negative integers");
            }
        }
        // The number of bytes the dtype and shape imply.
        let mut nbytes: Option<u64> = None;
        if error.is_none() {
            let bits = dtype.as_deref().and_then(safetensors_bits);
            let mut elems: Option<u128> = Some(1);
            for d in &shape {
                elems = elems.and_then(|e| e.checked_mul(*d as u128)).filter(|e| *e <= u64::MAX as u128);
            }
            match (bits, elems) {
                (_, None) => error = Some("the shape has too many elements"),
                (Some(b), Some(e)) => {
                    let total = e * b as u128;
                    if total % 8 != 0 {
                        error = Some("tensor data must be a whole number of bytes");
                    } else if total / 8 > u64::MAX as u128 {
                        error = Some("the tensor is too large");
                    } else {
                        nbytes = Some((total / 8) as u64);
                    }
                }
                _ => {}
            }
        }
        let data = self.data_start(input.span);
        let mut span = None;
        if let Some((b, e)) = offsets {
            self.count += 1;
            if self.ordered && b == self.run {
                self.run = e;
            } else {
                if self.ordered {
                    self.ordered = false;
                    self.extents.push(0);
                    self.extents.push(self.run);
                }
                self.extents.push(b);
                self.extents.push(e);
            }
            if let Some(start) = data.checked_add(b) {
                if start.checked_add(e - b).is_some() {
                    span = Some(Span { source: input.span.source, offset: start, length: e - b });
                }
            }
            if let Some(n) = nbytes {
                if n != e - b {
                    error.get_or_insert("shape and dtype imply a different length than data_offsets");
                }
            }
        }
        let name = cx.pool.add(name);
        let mut map = vec![(PV::Str("name"), PV::TextOrRaw(name))];
        if let Some(d) = dtype {
            map.push((PV::Str("dtype"), PV::TextOrRaw(cx.pool.add(d))));
        }
        map.push((PV::Str("shape"), PV::List(shape.iter().map(|d| PV::Int(*d as i128)).collect())));
        if let Some((b, e)) = offsets {
            map.push((PV::Str("data_offsets"), PV::List(vec![PV::Int(b as i128), PV::Int(e as i128)])));
        }
        map.push((PV::Str("nbytes"), nbytes.map_or(PV::Null, |n| PV::Int(n as i128))));
        if let Some(e) = error {
            map.push((PV::Str("error"), PV::Str(e)));
        }
        let local = cx.ops.len() as u64;
        cx.ops.push(POp::Add { local, parent: NodeTarget::SelfNode, kind: "tensor", span, value: PV::Map(map) });
    }

    fn data_start(&self, span: Span) -> u64 {
        span.offset + 8 + self.hlen
    }

    /// Checks across all tensors once the header has been read. Returns where the data ends.
    fn finish(&self, cx: &mut Cx, span: Span, final_end: Option<u64>) -> u64 {
        let mut ext: Vec<(u64, u64)> = self.extents.chunks(2).map(|c| (c[0], c[1])).collect();
        if self.ordered {
            ext.push((0, self.run));
        }
        ext.sort();
        let mut at = 0u64;
        let mut overlap = false;
        let mut gap = false;
        for (b, e) in &ext {
            if *b < at {
                overlap = true;
            } else if *b > at {
                gap = true;
            }
            at = at.max(*e);
        }
        if overlap {
            cx.ops.push(POp::Error { node: NodeTarget::SelfNode, code: ErrorCode::Malformed, message: "tensor data offsets overlap" });
        }
        // A tensor whose extent is unknown could fill any gap.
        if gap && self.unread == 0 {
            cx.ops.push(POp::Error { node: NodeTarget::SelfNode, code: ErrorCode::Malformed, message: "tensor data offsets leave a gap" });
        }
        let data = self.data_start(span);
        if let Some(n) = final_end {
            let have = n.saturating_sub(data);
            if have < at {
                cx.ops.push(POp::Error { node: NodeTarget::SelfNode, code: ErrorCode::Truncated, message: "tensor data extends past the end of the file" });
            } else if have > at && self.unread == 0 && span.offset + span.length >= n {
                cx.ops.push(POp::Error { node: NodeTarget::SelfNode, code: ErrorCode::Malformed, message: "bytes after the last tensor" });
            }
        }
        let count = self.count as i128 + self.unread as i128;
        cx.ops.push(POp::Set { node: NodeTarget::SelfNode, path: vec![PV::Str("tensor_count")], value: PV::Int(count) });
        let end = (data - span.offset).saturating_add(at);
        end.min(span.length)
    }
}

impl Safetensors {
    fn advance(cx: &mut Cx, st: &mut St, input: &Input) -> Flow {
        let span = input.span;
        let final_end = input.ends.iter().find(|e| e.source == span.source).and_then(|e| match e.end {
            EndState::Final(n) => Some(n),
            _ => None,
        });
        let err = input.replies.iter().find_map(|r| if let ReplyResult::Error(e) = &r.result { Some(e.code) } else { None });
        match st.ph {
            PREFIX => {
                let Some(w) = input.windows.first() else {
                    return Flow::Wait(vec![PReq::Bytes { id: 1, ranges: vec![Range { source: span.source, offset: span.offset, length: 8 }] }]);
                };
                if w.data.len() < 8 {
                    return Flow::Fail(ErrorCode::Truncated, "the file ends inside the header length");
                }
                let n = u64::from_le_bytes([w.data[0], w.data[1], w.data[2], w.data[3], w.data[4], w.data[5], w.data[6], w.data[7]]);
                if !(2..=MAX_HEADER).contains(&n) {
                    return Flow::Fail(ErrorCode::Unsupported, "not a safetensors header length");
                }
                if 8 + n > span.length {
                    return Flow::Fail(ErrorCode::Truncated, "the header is longer than the node");
                }
                st.hlen = n;
                st.ph = CHILD;
                cx.ops.push(POp::Set {
                    node: NodeTarget::SelfNode,
                    path: Vec::new(),
                    value: PV::Map(vec![(PV::Str("header_length"), PV::Int(n as i128)), (PV::Str("data_offset"), PV::Int((8 + n) as i128))]),
                });
                Flow::Again
            }
            CHILD => {
                let Some(r) = input.replies.first() else {
                    let child = Span { source: span.source, offset: span.offset + 8, length: st.hlen };
                    return Flow::Wait(vec![PReq::Child {
                        id: 1,
                        parser: "json",
                        fixed: PFixed::Empty,
                        init: PV::List(vec![PV::Str("init"), PV::Str("object"), PV::Bool(false)]),
                        span: child,
                        required: true,
                        // Null, but a parent that asks for the value is told of a failure.
                        want_value: true,
                        kind: Some("object"),
                    }]);
                };
                match &r.result {
                    ReplyResult::Child { node, consumed, .. } => {
                        st.header = *node;
                        (st.ph, st.idx) = (PADDING, *consumed);
                        Flow::Again
                    }
                    ReplyResult::Error(e) if e.code == ErrorCode::Unsupported => Flow::Fail(ErrorCode::Unsupported, "the header could not be parsed"),
                    ReplyResult::Error(e) => Flow::Fail(
                        if e.code == ErrorCode::Truncated { ErrorCode::Truncated } else { ErrorCode::Malformed },
                        "the header is not a valid JSON object",
                    ),
                    _ => Flow::Fail(ErrorCode::Internal, "unexpected reply"),
                }
            }
            PADDING => {
                if let Some(w) = input.windows.first() {
                    st.idx += w.data.len() as u64;
                    if w.data.iter().any(|b| !b.is_ascii_whitespace()) {
                        cx.ops.push(POp::Error { node: NodeTarget::SelfNode, code: ErrorCode::Malformed, message: "bytes that are not spaces follow the JSON object in the header" });
                        st.idx = st.hlen;
                    } else if w.data.is_empty() {
                        st.idx = st.hlen;
                    }
                }
                if st.idx < st.hlen {
                    let rest = Range { source: span.source, offset: span.offset + 8 + st.idx, length: (st.hlen - st.idx).min(1 << 16) };
                    return Flow::Wait(vec![PReq::Bytes { id: 1, ranges: vec![rest] }]);
                }
                (st.ph, st.idx) = (KEYS, 0);
                Flow::Again
            }
            KEYS => {
                let Some(r) = input.replies.first() else {
                    let req = PReq::Deref { id: 1, node: st.header, path: Vec::new(), op: DerefOp::Keys { from: st.idx, count: PAGE }, load: false };
                    return Flow::Wait(vec![req]);
                };
                if err.is_some() {
                    return Flow::Fail(ErrorCode::Internal, "the header could not be read");
                }
                let Some(keys) = scalars(Some(&r.result)) else { return Flow::Fail(ErrorCode::Internal, "unexpected reply") };
                if keys.is_empty() {
                    let consumed = st.finish(cx, span, final_end);
                    return Flow::Done(consumed);
                }
                st.names = keys
                    .iter()
                    .map(|k| match k {
                        Value::Text(s) => (true, s.as_bytes().to_vec()),
                        other => (false, text_bytes(other).unwrap_or(&[]).to_vec()),
                    })
                    .collect();
                st.idx += keys.len() as u64;
                st.pos = 0;
                st.ph = FIELDS;
                Flow::Again
            }
            FIELDS => {
                if st.pos >= st.names.len() {
                    st.ph = KEYS;
                    return Flow::Again;
                }
                let max = input.budget.substeps.clamp(1, 8);
                let (from, end) = st.batch(max);
                if from == end {
                    // The next name is `__metadata__`.
                    st.ph = METADATA;
                    st.mfrom = 0;
                    st.meta.clear();
                    st.meta_bytes = 0;
                    st.meta_bad = false;
                    return Flow::Again;
                }
                let base = |i: usize| 100 + (i - from) as u64 * FIELD_IDS;
                if input.replies.is_empty() {
                    let mut reqs = Vec::new();
                    for i in from..end {
                        if !st.names[i].0 {
                            continue;
                        }
                        let name = st.name_path(cx, i);
                        let field = |cx: &mut Cx, f: &[u8]| vec![PStep::Key(name), PStep::Key(cx.pool.add_slice(f))];
                        let b = base(i);
                        let ops = [
                            (field(cx, b"dtype"), DerefOp::Value),
                            (field(cx, b"shape"), DerefOp::Value),
                            (field(cx, b"shape"), DerefOp::Values { from: 0, count: MAX_DIMS + 1 }),
                            (field(cx, b"data_offsets"), DerefOp::Value),
                            (field(cx, b"data_offsets"), DerefOp::Values { from: 0, count: 3 }),
                        ];
                        for (k, (path, op)) in ops.into_iter().enumerate() {
                            reqs.push(PReq::Deref { id: b + k as u64, node: st.header, path, op, load: false });
                        }
                    }
                    if reqs.is_empty() {
                        // Only names that cannot be read: nothing to ask.
                        st.unread += (end - from) as u64;
                        st.pos = end;
                        cx.ops.push(POp::Error { node: NodeTarget::SelfNode, code: ErrorCode::Unsupported, message: "a tensor name that is not valid UTF-8 text cannot be read" });
                        return Flow::Again;
                    }
                    return Flow::Wait(reqs);
                }
                for i in from..end {
                    if st.names[i].0 {
                        st.tensor(cx, i, input, base(i));
                    } else {
                        st.unread += 1;
                        cx.ops.push(POp::Error { node: NodeTarget::SelfNode, code: ErrorCode::Unsupported, message: "a tensor name that is not valid UTF-8 text cannot be read" });
                    }
                }
                st.pos = end;
                Flow::Again
            }
            METADATA => {
                let path = |cx: &mut Cx| vec![PStep::Key(cx.pool.add_slice(META))];
                if input.replies.is_empty() {
                    let mut reqs = vec![
                        PReq::Deref { id: 2, node: st.header, path: path(cx), op: DerefOp::Keys { from: st.mfrom, count: META_PAGE }, load: false },
                        PReq::Deref { id: 3, node: st.header, path: path(cx), op: DerefOp::Values { from: st.mfrom, count: META_PAGE }, load: false },
                    ];
                    if st.mfrom == 0 {
                        reqs.push(PReq::Deref { id: 4, node: st.header, path: path(cx), op: DerefOp::Value, load: false });
                    }
                    return Flow::Wait(reqs);
                }
                if st.mfrom == 0 && !is_kind(reply(input, 4), true) {
                    cx.ops.push(POp::Error { node: NodeTarget::SelfNode, code: ErrorCode::Malformed, message: "__metadata__ must be an object of strings" });
                    st.pos += 1;
                    st.ph = FIELDS;
                    return Flow::Again;
                }
                let (Some(keys), Some(vals)) = (scalars(reply(input, 2)), scalars(reply(input, 3))) else {
                    return Flow::Fail(ErrorCode::Internal, "the metadata could not be read");
                };
                for (k, v) in keys.iter().zip(vals.iter()) {
                    match (text_bytes(k), text_bytes(v)) {
                        (Some(k), Some(v)) => {
                            st.meta_bytes += (k.len() + v.len()) as u64;
                            if st.meta_bytes <= MAX_META {
                                st.meta.push((k.to_vec(), v.to_vec()));
                            } else {
                                st.meta_bad = true;
                            }
                        }
                        _ => st.meta_bad = true,
                    }
                }
                if keys.len() as u64 == META_PAGE {
                    st.mfrom += META_PAGE;
                    return Flow::Again;
                }
                if st.meta_bad {
                    cx.ops.push(POp::Error { node: NodeTarget::SelfNode, code: ErrorCode::Malformed, message: "__metadata__ entries must be strings and fit in 1 MiB" });
                }
                let mut pairs = Vec::new();
                for (k, v) in &st.meta {
                    pairs.push((PV::TextOrRaw(cx.pool.add_slice(k)), PV::TextOrRaw(cx.pool.add_slice(v))));
                }
                let local = cx.ops.len() as u64;
                cx.ops.push(POp::Add { local, parent: NodeTarget::SelfNode, kind: "metadata", span: None, value: PV::Map(pairs) });
                st.meta.clear();
                st.pos += 1;
                st.ph = FIELDS;
                Flow::Again
            }
            _ => Flow::Fail(ErrorCode::Internal, "unknown state"),
        }
    }
}

impl Plugin for Safetensors {
    fn manifest() -> Manifest<'static> {
        Manifest {
            id: "safetensors",
            version: "0.2.0",
            kind: Kind::Native,
            abi_version: 1,
            architecture: None,
            roles: vec![Role::Parser],
            identification: Identification {
                extensions: vec![".safetensors"],
                magic: vec![(8, b"{\"")],
                rank: Rank::Structure,
                supersedes: vec![],
                load_policy: LoadPolicy::Full,
                claims: vec![],
                container: None,
            },
            profiles: vec![],
            unipath_drivers: vec!["ns+safetensors"],
            value_layout_cddl: None,
            runtime_requirements: vec![],
            inputs: 1,
            takes: vec![],
        }
    }

    fn new() -> Self {
        Safetensors::default()
    }

    /// A header length that fits in the file, and the header's opening brace.
    fn probe(&mut self, name: &str, input: &Input) -> Probe {
        let span = input.span;
        if span.length >= 9 && input.windows.is_empty() {
            return Probe::Read(vec![(1, Range { source: span.source, offset: span.offset, length: 9 })]);
        }
        let fits = input.windows.first().and_then(|w| Some((u64::from_le_bytes(w.data.get(..8)?.try_into().ok()?), *w.data.get(8)?)));
        let named = name.len() >= 12 && name.as_bytes()[name.len() - 12..].eq_ignore_ascii_case(b".safetensors");
        match fits {
            Some((n, b'{')) if (2..=MAX_HEADER).contains(&n) && n <= span.length - 8 => Probe::Is(true),
            _ if named => Probe::Unknown, // cut or damaged
            _ => Probe::Is(false),
        }
    }

    fn step<'a>(&'a mut self, input: &'a Input<'a>) -> Output<'a> {
        self.live.step(input, |cx, st| Self::advance(cx, st, input))
    }
}

export_plugin!(pparse_plugin_v1_safetensors, Safetensors);
