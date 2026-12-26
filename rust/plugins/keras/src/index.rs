//! `.weights.json`: which file has the variables of which object.

use alloc::vec;
use alloc::vec::Vec;
use pparse_sdk::live::{Cx, Flow};
use pparse_sdk::msg::*;
use pparse_sdk::pool::*;

use crate::state::{Phase, St};
use crate::{BATCH, failed, json, reply, text};

const R_JSON: u64 = 1;
const R_KEYS: u64 = 2;
const R_VALUES: u64 = 3;
const R_FILES: u64 = 100;
/// Files that share the variables of one object.
const MAX_FILES: u64 = 1024;
/// The node of the list of links is the second child.
const LINKS: u64 = 1;

fn file<'a>(i: &DerefItem<'a>) -> Option<&'a [u8]> {
    if let DerefItem::Scalar(v) = i { text(v) } else { None }
}

pub fn advance(cx: &mut Cx, st: &mut St, input: &Input) -> Flow {
    let span = input.span;
    match st.phase {
        Phase::Json => match reply(input, R_JSON) {
            None => Flow::Wait(vec![json(R_JSON, span)]),
            Some(ReplyResult::Child { node, .. }) => {
                st.zip = *node;
                cx.ops.push(POp::Add { local: 0, parent: NodeTarget::SelfNode, kind: "array", span: Some(Span { length: 0, ..span }), value: PV::Str("links") });
                cx.ops.push(POp::Open { local: 0 });
                st.phase = Phase::Index;
                Flow::Again
            }
            Some(ReplyResult::Error(e)) => failed(e, "the index is not a valid JSON object"),
            _ => Flow::Fail(ErrorCode::Internal, "unexpected reply"),
        },
        Phase::Index => {
            let (from, count) = (st.from, BATCH as u64);
            let (keys, values) = match (reply(input, R_KEYS), reply(input, R_VALUES)) {
                (None, _) => {
                    let mut ask = |id, op| PReq::Deref { id, node: st.zip, path: vec![PStep::Key(cx.pool.add_slice(b"weight_map"))], op, load: false };
                    return Flow::Wait(vec![ask(R_KEYS, DerefOp::Keys { from, count }), ask(R_VALUES, DerefOp::Values { from, count })]);
                }
                (Some(ReplyResult::Deref(DerefResult::List(k))), Some(ReplyResult::Deref(DerefResult::List(v)))) => (k, v),
                _ => return Flow::Fail(ErrorCode::Malformed, "the index has no weight_map object"),
            };
            st.last = (keys.len() as u64) < count;
            st.from += keys.len() as u64;
            // A value is the name of a file, or a list of them.
            let mut requests = Vec::new();
            for (i, (k, v)) in keys.iter().zip(values).enumerate() {
                let path = file(k).unwrap_or(b"").to_vec();
                let mut files = Vec::new();
                let good = match v {
                    DerefItem::Array { node, len, .. } => {
                        requests.push(PReq::Deref { id: R_FILES + i as u64, node: *node, path: vec![], op: DerefOp::Values { from: 0, count: MAX_FILES }, load: false });
                        *len <= MAX_FILES
                    }
                    v => {
                        files.extend(file(v).map(<[u8]>::to_vec));
                        !files.is_empty()
                    }
                };
                st.places.push((path, files, good));
            }
            st.phase = Phase::Lists;
            if requests.is_empty() { Flow::Again } else { Flow::Wait(requests) }
        }
        Phase::Lists => {
            let list = cx.ops.len() as u64;
            cx.ops.push(POp::At { local: list, parent: NodeTarget::SelfNode, ordinal: LINKS });
            for (i, (path, mut files, mut good)) in core::mem::take(&mut st.places).into_iter().enumerate() {
                if let Some(r) = reply(input, R_FILES + i as u64) {
                    if let ReplyResult::Deref(DerefResult::List(l)) = r {
                        files.extend(l.iter().filter_map(file).map(<[u8]>::to_vec));
                        good &= files.len() == l.len();
                    } else {
                        good = false;
                    }
                }
                st.count += 1;
                let name = path.strip_prefix(b"/").unwrap_or(&path);
                for f in &files {
                    match st.files.iter_mut().find(|(n, _)| n == f) {
                        Some((_, n)) => *n += 1,
                        None => st.files.push((f.clone(), 1)),
                    }
                }
                let links = files.iter().map(Some).chain((!good).then_some(None));
                for f in links {
                    let local = cx.ops.len() as u64;
                    let mut v = vec![("name", cx.pool.text(name))];
                    if let Some(f) = f {
                        v.extend([("link", PV::Str("external")), ("file", cx.pool.text(f)), ("target", cx.pool.text(name))]);
                    }
                    cx.ops.push(POp::Add { local, parent: NodeTarget::Local(list), kind: "link", span: None, value: PV::map(v) });
                    if f.is_none() {
                        cx.ops.push(POp::Error { node: NodeTarget::Local(local), code: ErrorCode::Malformed, message: "the place of variables must be a file name, or a list of them" });
                    }
                }
            }
            if st.last {
                cx.ops.push(POp::Close { node: NodeTarget::Local(list), length: 0 });
            }
            st.phase = if st.last { Phase::Shards } else { Phase::Index };
            Flow::Again
        }
        _ => {
            for (name, n) in &st.files {
                let local = cx.ops.len() as u64;
                let value = PV::map(vec![("name", cx.pool.text(name)), ("groups", PV::int(*n))]);
                cx.ops.push(POp::Add { local, parent: NodeTarget::SelfNode, kind: "shard", span: None, value });
            }
            let value = PV::map(vec![("layout", PV::Str("index")), ("group_count", PV::int(st.count)), ("shard_count", PV::int(st.files.len() as u64))]);
            cx.ops.push(POp::Set { node: NodeTarget::SelfNode, path: vec![], value });
            Flow::Done(span.length)
        }
    }
}
