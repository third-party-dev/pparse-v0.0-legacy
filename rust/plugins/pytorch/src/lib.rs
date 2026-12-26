//! The pytorch parser plugin (M3 stage 4): `torch.save` zip checkpoints (`.pt`, `.pth`).
//! Format notes: `packages/thirdparty_pparse/docs/formats/FORMAT-pytorch.md`.
//!
//! A `torch.save` file is a zip of `<archive>/data.pkl` (the pickled object; tensors are
//! `torch._utils._rebuild_tensor_v2(persistent storage, offset, size, stride, ...)` calls) and
//! `<archive>/data/<key>` (the raw storages), **stored, not compressed** (the fixtures were checked:
//! method 0 for every member; a compressed member is an error on its tensors).
//!
//! * The plugin asks the host for a `zip` child over its whole span (an `"array"` of the archive's entries),
//!   and tells it that `data.pkl` is a pickle. The pickled object is parsed inside that entry, and read from
//!   there by reference (`deref`): pages of the entries, and a walk over the object's tree, several containers
//!   per step. One `tensor` child follows per tensor, in the order of the object. A reader of the tree reaches
//!   the object through the entry too. Tensor data is never read, neither here nor by the zip parser: the span
//!   of a tensor is its bytes inside the storage member.
//! * `tensor` value: `{name, dtype, shape, stride, storage_offset, storage_key, storage_numel, location,
//!   itemsize, nbytes, requires_grad?, quantized?}`. The name is the dotted path of dictionary keys, list
//!   indices and module attributes (`_parameters`, `_buffers` and `_modules` are not part of it).
//!   Unipath name: `ns+pytorch:/<name>` (the driver is declared; the names are blocked on the identity spec).
//! * The root's value is `{archive, tensor_count}`.
//!
//! * A cut archive has no central directory; the zip parser then finds the entries from the front. Every tensor
//!   whose bytes are in the file is there, the others have a `truncated` error, and so does the root.
//! * The legacy stream (`torch.save` before 1.6): five pickles (`magic_number`, `protocol_version`, `sys_info`,
//!   `saved_object`, `storage_keys`), then per key the number of elements (`i64`) and the elements. Each pickle
//!   and each storage is a child too; how large an element is comes from the storage's class in the object.
//!
//! Not read: TorchScript constants, `.pt2`, sub-byte dtypes, and views of storages in legacy streams from
//! before torch 0.4.
#![cfg_attr(target_arch = "wasm32", no_std)]
#![deny(unsafe_code)]

extern crate alloc;

mod state;

use alloc::vec;
use alloc::vec::Vec;
use pparse_sdk::cbor::Value;
use pparse_sdk::live::{Cx, Flow, Live};
use pparse_sdk::msg::*;
use pparse_sdk::pool::*;
use pparse_sdk::{Plugin, Probe, export_plugin, zip};
use state::{Entry, Phase, St, Tensor, Todo, Visit, What};

const R_ZIP: u64 = 1;
const R_PICKLE: u64 = 2;
const R_ENTRIES: u64 = 3;
/// Requests of the walk: `R_WALK + SLOT * (place in the batch) + question`.
const R_WALK: u64 = 100;
const SLOT: u64 = 8;
/// The probe's requests: the end of the file, then the directory (all of it, or its first `P_NAMES` bytes).
const P_TAIL: u64 = 1;
const P_DIR: u64 = 2;
const P_DIR_START: u64 = 3;
const P_NAMES: u64 = 128 << 10;
/// What the legacy stream starts with, after the protocol: its magic number as a pickled integer.
const LEGACY: &[u8] = b"\x8a\x0a\x6c\xfc\x9c\x46\xf9\x20\x6a\xa8\x50\x19";
const R_HEAD: u64 = 4;
const R_PART: u64 = 5;
const R_KEYS: u64 = 6;
const R_SIZES: u64 = 7;
const P_HEAD: u64 = 4;
/// Enough for the first header of an archive with a long name.
const HEAD: u64 = 512;
const PARTS: [&str; 5] = ["magic_number", "protocol_version", "sys_info", "saved_object", "storage_keys"];
const OBJECT: u64 = 3;
/// Storages whose sizes are checked per step.
const SIZES: usize = 256;
const MAX_DIMS: u64 = 32;
/// Entries read per request (fewer when their names are long), and children of a container.
pub(crate) const ENTRY_PAGE: u64 = 256;
const PAGE: u64 = 64;
/// How much of a pickled object is read: the plugin's memory is the real limit.
const PICKLE_LIMIT: i128 = 1 << 24;
/// Containers looked at together, and tensors added per step.
const BATCH: usize = 64;
const TENSORS_PER_STEP: usize = 1024;

#[derive(Default)]
pub struct Pytorch {
    live: Live<St>,
}

type R<'a, 'b> = Option<&'b ReplyResult<'a>>;

fn reply<'a, 'b>(input: &'b Input<'a>, id: u64) -> R<'a, 'b> {
    input.replies.iter().find(|r| r.id == id).map(|r| &r.result)
}

fn list<'a, 'b>(r: R<'a, 'b>) -> Option<&'b [DerefItem<'a>]> {
    if let Some(ReplyResult::Deref(DerefResult::List(l))) = r { Some(l) } else { None }
}

fn scalar<'a, 'b>(i: &'b DerefItem<'a>) -> Option<&'b Value<'a>> {
    if let DerefItem::Scalar(v) = i { Some(v) } else { None }
}

fn int(v: &Value) -> Option<i128> {
    match v {
        Value::Int(n) => Some(*n),
        Value::Bool(b) => Some(*b as i128),
        _ => None,
    }
}

fn text<'a>(v: &Value<'a>) -> Option<&'a [u8]> {
    match v {
        Value::Text(s) => Some(s.as_bytes()),
        Value::EncodedText { raw, .. } => Some(raw),
        _ => None,
    }
}

fn field<'a, 'b>(v: &'b Value<'a>, name: &str) -> Option<&'b Value<'a>> {
    let Value::Map(pairs) = v else { return None };
    pairs.iter().find(|(k, _)| *k == Value::Text(name)).map(|(_, v)| v)
}

/// The name of a `global` leaf.
fn global<'a>(i: &DerefItem<'a>) -> Option<&'a [u8]> {
    let v = scalar(i)?;
    field(v, "module")?;
    text(field(v, "name")?)
}

/// What the pickle parser says a container is, and whether it left children out.
fn about<'a>(value: &Value<'a>) -> (&'a str, bool) {
    match value {
        Value::Text(t) => (t, false),
        Value::Map(_) => (if let Some(Value::Text(t)) = field(value, "type") { t } else { "" }, field(value, "elided").is_some()),
        _ => ("", false),
    }
}

fn ints(r: R) -> Option<Vec<i128>> {
    let l = list(r).filter(|l| l.len() as u64 <= MAX_DIMS)?;
    l.iter().map(|i| scalar(i).and_then(int)).collect()
}

/// (dtype, itemsize in bytes) of a legacy storage class or of a `torch.<dtype>` global; 0 for sub-byte or unknown.
fn dtype_of(name: &str) -> (&str, u64) {
    match name {
        "DoubleStorage" | "float64" | "double" => ("float64", 8),
        "FloatStorage" | "float32" | "float" => ("float32", 4),
        "HalfStorage" | "float16" | "half" => ("float16", 2),
        "BFloat16Storage" | "bfloat16" => ("bfloat16", 2),
        "LongStorage" | "int64" | "long" => ("int64", 8),
        "IntStorage" | "int32" | "int" => ("int32", 4),
        "ShortStorage" | "int16" | "short" => ("int16", 2),
        "CharStorage" | "int8" => ("int8", 1),
        "ByteStorage" | "uint8" => ("uint8", 1),
        "BoolStorage" | "bool" => ("bool", 1),
        "ComplexDoubleStorage" | "complex128" => ("complex128", 16),
        "ComplexFloatStorage" | "complex64" => ("complex64", 8),
        "ComplexHalfStorage" | "complex32" => ("complex32", 4),
        "QInt8Storage" | "qint8" => ("qint8", 1),
        "QUInt8Storage" | "quint8" => ("quint8", 1),
        "QInt32Storage" | "qint32" => ("qint32", 4),
        "uint16" => ("uint16", 2),
        "uint32" => ("uint32", 4),
        "uint64" => ("uint64", 8),
        "bcomplex32" => ("bcomplex32", 4),
        // Several values in each byte: a byte is the element that sizes and strides count.
        "bits1x8" | "bits2x4" | "bits4x2" | "float4_e2m1fn_x2" => (name, 1),
        "bits8" => ("bits8", 1),
        "bits16" => ("bits16", 2),
        "float8_e5m2" | "float8_e4m3fn" | "float8_e5m2fnuz" | "float8_e4m3fnuz" | "float8_e8m0fnu" | "float8_e5m3fnu" => (name, 1),
        _ => (name, 0),
    }
}

fn join(path: &[u8], part: &[u8]) -> Vec<u8> {
    let mut v = path.to_vec();
    if !v.is_empty() {
        v.push(b'.');
    }
    v.extend_from_slice(part);
    v
}

fn decimal(n: i128) -> Vec<u8> {
    let mut digits = Vec::new();
    let mut m = n.unsigned_abs();
    loop {
        digits.push(b'0' + (m % 10) as u8);
        m /= 10;
        if m == 0 {
            break;
        }
    }
    if n < 0 {
        digits.push(b'-');
    }
    digits.reverse();
    digits
}

/// The questions about a call: what is called, its arguments, and for a tensor the storage's persistent
/// id, the size and the stride.
const PERSID: DerefOp = DerefOp::Values { from: 0, count: 6 };
const CALL: [(&[u64], DerefOp); 5] = [
    (&[0], DerefOp::Value),
    (&[1], DerefOp::Values { from: 0, count: 8 }),
    (&[1, 0, 0], PERSID),
    (&[1, 2], DerefOp::Values { from: 0, count: MAX_DIMS + 1 }),
    (&[1, 3], DerefOp::Values { from: 0, count: MAX_DIMS + 1 }),
];

fn ask(v: &Visit, id: u64, out: &mut Vec<PReq>) {
    let mut deref = |k: u64, path: &[u64], op| out.push(PReq::Deref { id: id + k, node: v.node, path: path.iter().map(|i| PStep::Index(*i)).collect(), op, load: false });
    match v.what {
        What::Call => {
            for (k, (path, op)) in CALL.into_iter().enumerate() {
                deref(k as u64, path, op);
            }
            deref(5, &[1], DerefOp::Value);
        }
        What::Storage => deref(0, &[0], PERSID),
        what => {
            deref(0, &[], DerefOp::Values { from: v.from, count: PAGE });
            if what == What::Dict {
                deref(1, &[], DerefOp::Keys { from: v.from, count: PAGE });
            }
        }
    }
}

/// What a persistent id says about a storage: `("storage", class, key, location, numel)`, and in the legacy stream
/// the part of another storage it is (null since torch 0.4).
fn storage(r: R, t: &mut Tensor) -> Option<()> {
    let [kind, class, key, location, numel, view @ ..] = list(r)? else { return None };
    if text(scalar(kind)?)? != b"storage" || view.first().is_some_and(|v| scalar(v) != Some(&Value::Null)) {
        return None;
    }
    t.class = global(class)?.to_vec();
    t.key = text(scalar(key)?)?.to_vec();
    t.location = scalar(location).and_then(text).unwrap_or(b"").to_vec();
    t.numel = scalar(numel).and_then(int).unwrap_or(0);
    Some(())
}

/// The bytes of an element of a storage class, 0 if not known.
fn item_of(class: &[u8]) -> u64 {
    if class == b"UntypedStorage" { 1 } else { dtype_of(core::str::from_utf8(class).unwrap_or("")).1 }
}

/// The tensor a call of a `torch._utils._rebuild_*tensor*` function makes.
fn tensor(path: &[u8], input: &Input, id: u64, quantized: bool) -> Tensor {
    let mut t = Tensor { name: path.to_vec(), quantized, bad: true, ..Tensor::default() };
    let mut read = || {
        let args = list(reply(input, id + 1))?;
        let DerefItem::Array { value, .. } = args.first()? else { return None };
        if about(value).0 != "persid" {
            return None;
        }
        storage(reply(input, id + 2), &mut t)?;
        t.offset = int(scalar(args.get(1)?)?)?;
        t.size = ints(reply(input, id + 3))?;
        t.stride = ints(reply(input, id + 4));
        t.requires_grad = args.get(4).and_then(scalar).and_then(int).map(|n| n != 0);
        if !quantized {
            t.dtype = args.get(6).and_then(global).map(|d| d.to_vec());
        }
        t.bad = false;
        Some(())
    };
    read();
    t
}

impl St {
    /// The member of the archive with this name, under the archive's own directory.
    fn member(&self, name: &[u8]) -> Option<Entry> {
        self.entries.get(&[self.prefix.as_slice(), name].concat()).copied()
    }

    /// A child of a container, if there can be tensors in it.
    fn child(&mut self, item: &DerefItem, path: Vec<u8>, out: &mut Vec<Todo>) {
        let (len, node, what) = match item {
            DerefItem::Object { len, node, value, .. } => {
                self.elided |= about(value).1;
                (*len, *node, What::Dict)
            }
            DerefItem::Array { len, node, value, .. } => {
                let (kind, elided) = about(value);
                self.elided |= elided;
                let what = match kind {
                    "" | "tuple" => What::Seq,
                    "call" => What::Call,
                    "build" | "newobj" => What::Parts,
                    "persid" if self.legacy.is => What::Storage,
                    _ => return,
                };
                (*len, *node, what)
            }
            _ => return,
        };
        if len > 0 {
            out.push(Todo::Visit(Visit { node, what, from: 0, len, path }));
        }
    }

    /// Remember how large the storage of a tensor is.
    fn sized(&mut self, t: &Tensor) {
        if let (true, Ok(n)) = (!t.key.is_empty(), u64::try_from(t.numel)) {
            self.legacy.sizes.entry(t.key.clone()).or_insert((item_of(&t.class), n));
        }
    }

    /// What the replies say about a container: the tensor it is, or its children, in order.
    fn expand(&mut self, v: Visit, input: &Input, id: u64, out: &mut Vec<Todo>) {
        if v.what == What::Storage {
            let mut t = Tensor::default();
            if storage(reply(input, id), &mut t).is_some() {
                self.sized(&t);
            }
            return;
        }
        if v.what == What::Call {
            let name = match reply(input, id) {
                Some(ReplyResult::Deref(DerefResult::Item(i))) => global(i).unwrap_or(b""),
                _ => b"",
            };
            match name {
                b"_rebuild_tensor_v2" | b"_rebuild_tensor_v3" | b"_rebuild_tensor" => out.push(Todo::Found(tensor(&v.path, input, id, false))),
                b"_rebuild_qtensor" => out.push(Todo::Found(tensor(&v.path, input, id, true))),
                // `_rebuild_parameter(tensor, ...)` and anything else that wraps a tensor.
                _ => {
                    if let Some(ReplyResult::Deref(DerefResult::Item(DerefItem::Array { len, node, value, .. }))) = reply(input, id + 5) {
                        self.elided |= about(value).1;
                        out.push(Todo::Visit(Visit { node: *node, what: What::Parts, from: 0, len: *len, path: v.path }));
                    }
                }
            }
            return;
        }
        let Some(items) = list(reply(input, id)) else {
            self.elided = true;
            return;
        };
        let keys = list(reply(input, id + 1)).unwrap_or(&[]);
        for (i, item) in items.iter().enumerate() {
            let path = match v.what {
                What::Parts => v.path.clone(),
                What::Dict => {
                    let key = keys.get(i).and_then(scalar);
                    match key.and_then(text) {
                        Some(b"_parameters" | b"_buffers" | b"_modules") => v.path.clone(),
                        Some(s) => join(&v.path, s),
                        None => join(&v.path, &key.and_then(int).map_or(b"?".to_vec(), decimal)),
                    }
                }
                _ => join(&v.path, &decimal((v.from + i as u64) as i128)),
            };
            self.child(item, path, out);
        }
        let from = v.from + items.len() as u64;
        if !items.is_empty() && from < v.len {
            out.push(Todo::Visit(Visit { from, ..v }));
        }
    }
}

/// How many elements from the first element of a view: 1 + the sum of (size - 1) * stride, 0 when empty.
fn extent(size: &[i128], stride: &Option<Vec<i128>>) -> Option<u128> {
    if size.iter().any(|d| *d < 0) {
        return None;
    }
    if size.contains(&0) {
        return Some(0);
    }
    let mut total: u128 = 1;
    match stride {
        Some(s) if s.len() == size.len() => {
            for (d, st) in size.iter().zip(s) {
                if *st < 0 {
                    return None;
                }
                total = total.checked_add((*d as u128 - 1).checked_mul(*st as u128)?)?;
            }
        }
        _ => {
            let mut n: u128 = 1;
            for d in size {
                n = n.checked_mul(*d as u128)?;
            }
            total = n;
        }
    }
    Some(total)
}

fn fail_for(e: &StepError) -> (ErrorCode, &'static str) {
    match e.code {
        ErrorCode::Truncated => (ErrorCode::Truncated, "the file ends inside the archive"),
        ErrorCode::Limit => (ErrorCode::Limit, "the archive or its pickled object is over a limit"),
        _ => (ErrorCode::Malformed, "not a torch.save zip archive"),
    }
}

fn is_legacy(head: &[u8]) -> bool {
    // PROTO, in protocol 4 and later a FRAME, and the number.
    [2, 11].iter().any(|at| head.get(*at..).is_some_and(|h| h.starts_with(LEGACY))) && head[0] == 0x80
}

fn pickle_options() -> PV {
    let limit = || PV::Int(PICKLE_LIMIT);
    PV::map(vec![("ops", PV::Bool(false)), ("max_items", limit()), ("max_children", limit()), ("max_nodes", limit())])
}

impl Pytorch {
    /// All the tensors are there: the root's value, and what was wrong with the file as a whole.
    fn end(cx: &mut Cx, st: &St, span: Span) -> Flow {
        if st.elided {
            cx.ops.push(POp::Error { node: NodeTarget::SelfNode, code: ErrorCode::Unsupported, message: "some entries of the pickled object were not read (limit)" });
        }
        let first = if st.legacy.is { ("legacy", PV::Bool(true)) } else { ("archive", cx.pool.text(&st.prefix)) };
        cx.ops.push(POp::Set { node: NodeTarget::SelfNode, path: vec![], value: PV::map(vec![first, ("tensor_count", PV::int(st.count))]) });
        if st.cut {
            return Flow::Fail(ErrorCode::Truncated, "the file is cut: what is in it was read");
        }
        Flow::Done(if st.legacy.is { st.legacy.pos - span.offset } else { span.length })
    }

    fn legacy(cx: &mut Cx, st: &mut St, input: &Input) -> Flow {
        let span = input.span;
        let end = span.offset + span.length;
        let l = &mut st.legacy;
        match st.phase {
            Phase::Parts => {
                if l.part == 0 && l.pos == 0 {
                    l.pos = span.offset;
                }
                match reply(input, R_PART) {
                    None => {}
                    Some(ReplyResult::Child { node, consumed, .. }) => {
                        match l.part {
                            OBJECT => st.zip = *node,
                            4 => l.list = Some(*node),
                            _ => {}
                        }
                        l.pos += consumed;
                        l.part += 1;
                    }
                    Some(ReplyResult::Error(e)) if l.part <= OBJECT => {
                        let (c, m) = fail_for(e);
                        return Flow::Fail(c, if c == ErrorCode::Malformed { "not a legacy torch.save stream" } else { m });
                    }
                    // Without the keys the storages cannot be told apart; the tensors are still known.
                    Some(ReplyResult::Error(e)) => {
                        st.cut |= e.code == ErrorCode::Truncated;
                        l.part += 1;
                    }
                    _ => return Flow::Fail(ErrorCode::Internal, "unexpected reply"),
                }
                if l.part as usize == PARTS.len() {
                    st.phase = Phase::Pickle;
                    return Flow::Again;
                }
                if l.pos >= end && l.part <= OBJECT {
                    return Flow::Fail(ErrorCode::Truncated, "the file ends before the saved object");
                }
                let span = Span { source: span.source, offset: l.pos, length: end - l.pos };
                Flow::Wait(vec![PReq::Child { id: R_PART, parser: "pickle", fixed: PFixed::Value(pickle_options()), init: PV::Null, span, required: true, want_value: true, kind: Some(PARTS[l.part as usize]) }])
            }
            Phase::Keys => {
                let Some(node) = l.list else { return Flow::Fail(ErrorCode::Internal, "unknown state") };
                let Some(r) = reply(input, R_KEYS) else {
                    return Flow::Wait(vec![PReq::Deref { id: R_KEYS, node, path: vec![], op: DerefOp::Values { from: st.from, count: ENTRY_PAGE }, load: false }]);
                };
                let items = list(Some(r)).unwrap_or(&[]);
                l.keys.extend(items.iter().filter_map(|i| Some(text(scalar(i)?)?.to_vec())));
                st.from += items.len() as u64;
                if (items.len() as u64) < ENTRY_PAGE {
                    st.phase = Phase::Storages;
                }
                Flow::Again
            }
            Phase::Storages => {
                // Where each storage starts follows from the sizes the object gives; the file repeats them.
                let mut next = Vec::new();
                let mut pos = l.pos;
                let mut why = None;
                for key in l.keys.iter().skip(l.at as usize).take(SIZES) {
                    let Some((item, numel)) = l.sizes.get(key).copied().filter(|(item, _)| *item > 0) else {
                        why = Some((ErrorCode::Unsupported, "the size of a storage is not known: it and the ones after it were not found"));
                        break;
                    };
                    let Some(length) = item.checked_mul(numel).filter(|n| pos.checked_add(8 + n).is_some()) else {
                        why = Some((ErrorCode::Malformed, "the size of a storage is not valid"));
                        break;
                    };
                    if pos + 8 > end {
                        st.cut = true;
                        break;
                    }
                    next.push((key, pos, numel, length));
                    pos += 8 + length;
                }
                if !next.is_empty() && input.windows.is_empty() {
                    let ranges = next.iter().map(|(_, pos, ..)| Range { source: span.source, offset: *pos, length: 8 }).collect();
                    return Flow::Wait(vec![PReq::Bytes { id: R_SIZES, ranges }]);
                }
                for ((key, pos, numel, length), w) in next.iter().zip(&input.windows) {
                    if w.data != numel.to_le_bytes() {
                        why = Some((ErrorCode::Malformed, "a storage does not have the size the object says: it and the ones after it were not found"));
                        break;
                    }
                    let offset = pos + 8;
                    st.entries.insert([b"data/", key.as_slice()].concat(), Entry { index: 0, offset: offset - span.offset, size: *length, method: 0 });
                    st.cut |= offset + length > end;
                    l.pos = (offset + length).min(end);
                    l.at += 1;
                }
                if let Some((code, message)) = why {
                    cx.ops.push(POp::Error { node: NodeTarget::SelfNode, code, message });
                }
                if why.is_some() || st.cut || l.at as usize >= l.keys.len() {
                    l.tensors.reverse();
                    st.phase = Phase::Tensors;
                }
                Flow::Again
            }
            Phase::Nodes => {
                let keys = l.keys.iter().take(l.at as usize).skip(st.from as usize).take(TENSORS_PER_STEP);
                for key in keys {
                    let Some(e) = st.entries.get(&[b"data/", key.as_slice()].concat()) else { continue };
                    let (offset, local) = (span.offset + e.offset, cx.ops.len() as u64);
                    let there = e.size.min(end - offset);
                    let numel = l.sizes.get(key).map_or(0, |s| s.1);
                    let value = PV::map(vec![("key", cx.pool.text(key)), ("numel", PV::int(numel))]);
                    cx.ops.push(POp::Add { local, parent: NodeTarget::SelfNode, kind: "storage", span: Some(Span { source: span.source, offset, length: there }), value });
                    if there < e.size {
                        cx.ops.push(POp::Error { node: NodeTarget::Local(local), code: ErrorCode::Truncated, message: "the file ends inside the storage" });
                    }
                }
                st.from += TENSORS_PER_STEP as u64;
                if st.from >= l.at { Self::end(cx, st, span) } else { Flow::Again }
            }
            _ => {
                for _ in 0..TENSORS_PER_STEP {
                    let Some(t) = st.legacy.tensors.pop() else {
                        st.from = 0;
                        st.phase = Phase::Nodes;
                        return Flow::Again;
                    };
                    Self::emit(cx, st, span, &t);
                    st.count += 1;
                }
                Flow::Again
            }
        }
    }

    fn advance(cx: &mut Cx, st: &mut St, input: &Input) -> Flow {
        let span = input.span;
        match st.phase {
            Phase::Head => {
                let Some(w) = input.windows.iter().find(|w| w.request == R_HEAD) else {
                    if span.length == 0 {
                        return Flow::Fail(ErrorCode::Truncated, "the file is empty");
                    }
                    return Flow::Wait(vec![PReq::Bytes { id: R_HEAD, ranges: vec![Range { source: span.source, offset: span.offset, length: HEAD.min(span.length) }] }]);
                };
                st.legacy.is = is_legacy(w.data);
                st.phase = if st.legacy.is { Phase::Parts } else { Phase::Zip };
                Flow::Again
            }
            Phase::Parts | Phase::Keys | Phase::Storages | Phase::Tensors | Phase::Nodes => Self::legacy(cx, st, input),
            Phase::Zip => {
                let value = match reply(input, R_ZIP) {
                    None => {
                        // The storages are not read: only the directory and the local headers.
                        let parsers = PV::List(vec![PV::List(vec![PV::Str("data.pkl"), PV::Str("pickle"), pickle_options()])]);
                        let fixed = PV::map(vec![("verify", PV::Bool(false)), ("identify", PV::Bool(false)), ("parsers", parsers)]);
                        let child = PReq::Child { id: R_ZIP, parser: "zip", fixed: PFixed::Value(fixed), init: PV::Null, span, required: true, want_value: true, kind: Some("array") };
                        return Flow::Wait(vec![child]);
                    }
                    Some(ReplyResult::Child { node, value, .. }) => {
                        st.zip = *node;
                        value.as_ref()
                    }
                    Some(ReplyResult::Error(e)) => {
                        let (c, m) = fail_for(e);
                        return Flow::Fail(c, m);
                    }
                    _ => return Flow::Fail(ErrorCode::Internal, "unexpected reply"),
                };
                st.cut = value.and_then(|v| field(v, "forward")).is_some();
                st.phase = Phase::Entries;
                Flow::Again
            }
            Phase::Entries => {
                let ask = |st: &St| Flow::Wait(vec![PReq::Deref { id: R_ENTRIES, node: st.zip, path: vec![], op: DerefOp::Values { from: st.from, count: st.page }, load: false }]);
                let items = match reply(input, R_ENTRIES) {
                    None => return ask(st),
                    Some(ReplyResult::Error(e)) if e.code == ErrorCode::Limit && st.page > 1 => {
                        st.page /= 4;
                        return ask(st);
                    }
                    r => match list(r) {
                        Some(l) => l,
                        None => return Flow::Fail(ErrorCode::Internal, "the entries of the archive could not be read"),
                    },
                };
                for (index, v) in (st.from..).zip(items).filter_map(|(i, item)| Some((i, scalar(item)?))) {
                    let num = |name| field(v, name).and_then(int).and_then(|n| u64::try_from(n).ok());
                    let size = num("uncompressed_size").unwrap_or(u64::MAX);
                    if let (Some(name), Some(offset), Some(method)) = (field(v, "name").and_then(text), num("data_offset"), num("method")) {
                        st.entries.insert(name.to_vec(), Entry { index, offset, size, method });
                    }
                }
                st.from += items.len() as u64;
                if items.len() as u64 == st.page {
                    return ask(st);
                }
                // `<archive>/data.pkl` (or `data.pkl`): the shortest such name.
                let prefixes = st.entries.keys().filter_map(|n| n.strip_suffix(b"data.pkl")).filter(|p| p.is_empty() || p.ends_with(b"/"));
                match prefixes.min_by_key(|p| p.len()) {
                    None if st.cut => return Flow::Fail(ErrorCode::Truncated, "the file ends before data.pkl"),
                    None => return Flow::Fail(ErrorCode::Unsupported, "the zip archive has no data.pkl member (not a torch.save checkpoint)"),
                    Some(p) => st.prefix = p.to_vec(),
                }
                st.phase = Phase::Pickle;
                Flow::Again
            }
            Phase::Pickle => match reply(input, R_PICKLE) {
                None if st.legacy.is => Flow::Wait(vec![PReq::Deref { id: R_PICKLE, node: st.zip, path: vec![], op: DerefOp::Content, load: false }]),
                None => {
                    let Some(e) = st.member(b"data.pkl") else { return Flow::Fail(ErrorCode::Internal, "unknown state") };
                    Flow::Wait(vec![PReq::Deref { id: R_PICKLE, node: st.zip, path: vec![PStep::Index(e.index)], op: DerefOp::Content, load: true }])
                }
                Some(ReplyResult::Deref(DerefResult::Item(object))) => {
                    let mut todo = Vec::new();
                    st.child(object, vec![], &mut todo);
                    st.todo = todo;
                    st.phase = Phase::Walk;
                    Flow::Again
                }
                Some(ReplyResult::Deref(DerefResult::Missing)) if st.cut => Flow::Fail(ErrorCode::Truncated, "the file ends inside data.pkl"),
                Some(ReplyResult::Deref(DerefResult::Missing)) => Flow::Fail(ErrorCode::Malformed, "the data of data.pkl could not be read"),
                Some(ReplyResult::Error(e)) => {
                    let (c, m) = fail_for(e);
                    Flow::Fail(c, if c == ErrorCode::Malformed { "data.pkl is not a valid pickle" } else { m })
                }
                _ => Flow::Fail(ErrorCode::Internal, "unexpected reply"),
            },
            Phase::Walk => Self::walk(cx, st, input),
        }
    }

    fn walk(cx: &mut Cx, st: &mut St, input: &Input) -> Flow {
        if st.asked > 0 {
            // The first of the batch is last in `todo`; what each turns into takes its place.
            let batch = st.todo.split_off(st.todo.len().saturating_sub(st.asked));
            st.asked = 0;
            let mut next = Vec::new();
            for (i, t) in batch.into_iter().rev().enumerate() {
                match t {
                    Todo::Visit(v) => st.expand(v, input, R_WALK + i as u64 * SLOT, &mut next),
                    Todo::Found(t) => next.push(Todo::Found(t)),
                }
            }
            st.todo.extend(next.into_iter().rev());
        }
        let mut added = 0;
        while let Some(Todo::Found(_)) = st.todo.last() {
            if added == TENSORS_PER_STEP {
                return Flow::Again;
            }
            if let Some(Todo::Found(t)) = st.todo.pop() {
                if st.legacy.is {
                    st.sized(&t);
                    st.legacy.tensors.push(t);
                    continue;
                }
                Self::emit(cx, st, input.span, &t);
                st.count += 1;
                added += 1;
            }
        }
        if st.todo.is_empty() {
            if st.legacy.is {
                st.from = 0;
                st.phase = if st.legacy.list.is_some() { Phase::Keys } else { Phase::Tensors };
                return Flow::Again;
            }
            return Self::end(cx, st, input.span);
        }
        let mut requests = Vec::new();
        st.asked = st.todo.len().min(BATCH);
        for (i, t) in st.todo.iter().rev().take(BATCH).enumerate() {
            if let Todo::Visit(v) = t {
                ask(v, R_WALK + i as u64 * SLOT, &mut requests);
            }
        }
        Flow::Wait(requests)
    }

    fn emit(cx: &mut Cx, st: &St, span: Span, f: &Tensor) {
        let local = cx.ops.len() as u64;
        let (dtype, itemsize) = match &f.dtype {
            Some(d) => dtype_of(core::str::from_utf8(d).unwrap_or("")),
            None => dtype_of(core::str::from_utf8(&f.class).unwrap_or("")),
        };
        let dtype_name: Vec<u8> = if f.dtype.is_none() && f.class == b"UntypedStorage" { b"uint8".to_vec() } else { dtype.as_bytes().to_vec() };
        let mut why = f.bad.then_some("the arguments of the tensor are not a storage, an offset, a size and a stride");
        let mut code = ErrorCode::Malformed;
        let mut data: Option<Span> = None;
        let mut nbytes: Option<u64> = None;
        if why.is_none() {
            let itemsize = if f.class == b"UntypedStorage" && f.dtype.is_none() { 1 } else { itemsize };
            match (extent(&f.size, &f.stride), st.member(&[b"data/", f.key.as_slice()].concat())) {
                _ if itemsize == 0 => {
                    why = Some("the dtype is not supported");
                    code = ErrorCode::Unsupported;
                }
                (None, _) => why = Some("the size and stride of the tensor are not valid"),
                (_, None) if st.cut => {
                    why = Some("the file ends before the storage of the tensor");
                    code = ErrorCode::Truncated;
                }
                (_, None) => why = Some("the storage of the tensor is not in the file"),
                (Some(n), Some(row)) => {
                    let start = f.offset.max(0) as u128 * itemsize as u128;
                    let len = n * itemsize as u128;
                    if f.offset < 0 || start + len > row.size as u128 {
                        why = Some("the tensor extends past its storage");
                    } else if row.method != 0 {
                        why = Some("the storage member is compressed");
                        code = ErrorCode::Unsupported;
                    } else if row.offset as u128 + start + len > span.length as u128 {
                        why = Some("the file ends inside the data of the tensor");
                        code = ErrorCode::Truncated;
                    } else {
                        data = Some(Span { source: span.source, offset: span.offset + row.offset + start as u64, length: len as u64 });
                        let numel: u128 = f.size.iter().map(|d| *d as u128).product();
                        nbytes = Some((numel * itemsize as u128) as u64);
                    }
                }
            }
        }
        let list = |v: &[i128]| PV::List(v.iter().map(|n| PV::Int(*n)).collect());
        let mut m: Vec<(&'static str, PV)> = vec![
            ("name", cx.pool.text(&f.name)),
            ("dtype", cx.pool.text(&dtype_name)),
            ("shape", list(&f.size)),
        ];
        if let Some(s) = &f.stride {
            m.push(("stride", list(s)));
        }
        m.push(("storage_offset", PV::Int(f.offset)));
        m.push(("storage_key", cx.pool.text(&f.key)));
        m.push(("storage_numel", PV::Int(f.numel)));
        m.push(("location", cx.pool.text(&f.location)));
        m.push(("itemsize", PV::int(itemsize)));
        if let Some(n) = nbytes {
            m.push(("nbytes", PV::int(n)));
        }
        if let Some(g) = f.requires_grad {
            m.push(("requires_grad", PV::Bool(g)));
        }
        if f.quantized {
            m.push(("quantized", PV::Bool(true)));
        }
        cx.ops.push(POp::Add { local, parent: NodeTarget::SelfNode, kind: "tensor", span: data, value: PV::map(m) });
        if let Some(msg) = why {
            cx.ops.push(POp::Error { node: NodeTarget::Local(local), code, message: msg });
        }
    }
}

impl Plugin for Pytorch {
    fn manifest() -> Manifest<'static> {
        Manifest {
            id: "pytorch",
            version: "0.1.0",
            kind: Kind::Native,
            abi_version: 1,
            architecture: None,
            roles: vec![Role::Parser],
            identification: Identification {
                extensions: vec![".pt", ".pth"],
                magic: vec![(0, b"PK\x03\x04"), (0, b"\x80\x02\x8a\x0a\x6c\xfc\x9c\x46\xf9\x20\x6a\xa8\x50\x19")],
                rank: Rank::Structure,
                supersedes: vec!["zip", "pickle"],
                load_policy: LoadPolicy::Full,
                claims: vec![],
                container: None,
            },
            profiles: vec![],
            unipath_drivers: vec!["ns+pytorch"],
            value_layout_cddl: None,
            runtime_requirements: vec![],
            inputs: 1,
            takes: vec![],
        }
    }

    fn new() -> Self {
        Pytorch::default()
    }

    /// A zip archive whose directory lists a `data.pkl` and something else `torch.save` writes.
    fn probe(&mut self, _name: &str, input: &Input) -> Probe {
        let span = input.span;
        let range = |offset, length| Range { source: span.source, offset, length };
        let window = |id| input.windows.iter().find(|w| w.request == id);
        if let Some(w) = window(P_TAIL) {
            let head = window(P_HEAD).map_or(&[][..], |w| w.data);
            if is_legacy(head) {
                return Probe::Is(true);
            }
            let Some((at, size)) = zip::directory(w.data, w.range.offset) else {
                // A cut archive: torch.save writes the pickle first.
                let name = head.get(26..28).and_then(|n| head.get(30..30 + u16::from_le_bytes([n[0], n[1]]) as usize)).unwrap_or(&[]);
                return Probe::Is(head.starts_with(b"PK\x03\x04") && name.strip_suffix(b"data.pkl").is_some_and(|p| p.is_empty() || p.ends_with(b"/")));
            };
            let id = if size > P_NAMES { P_DIR_START } else { P_DIR };
            return if at < span.offset { Probe::Is(false) } else { Probe::Read(vec![(id, range(at, size.min(P_NAMES)))]) };
        }
        if let Some(w) = window(P_DIR).or_else(|| window(P_DIR_START)) {
            let names = zip::names(w.data);
            let archive = names.iter().filter_map(|n| n.strip_suffix(b"data.pkl")).filter(|p| p.is_empty() || p.ends_with(b"/")).min_by_key(|p| p.len());
            let torch = archive.is_some_and(|p| {
                names.iter().filter_map(|n| n.strip_prefix(p)).any(|n| matches!(n, b"version" | b"byteorder" | b"constants.pkl") || n.starts_with(b"data/"))
            });
            return if !torch && w.request == P_DIR_START { Probe::Unknown } else { Probe::Is(torch) };
        }
        let want = zip::TAIL.min(span.length);
        Probe::Read(vec![(P_HEAD, range(span.offset, HEAD.min(span.length))), (P_TAIL, range(span.offset + span.length - want, want))])
    }

    fn step<'a>(&'a mut self, input: &'a Input<'a>) -> Output<'a> {
        self.live.step(input, |cx, st| Self::advance(cx, st, input))
    }
}

export_plugin!(pparse_plugin_v1_pytorch, Pytorch);
