//! The safetensors index parser (`model.safetensors.index.json`), the Rust port of the Python RPC plugin
//! `python/thirdparty/pparse/examples/safetensors_index.py` (M3 stage 5). The port is checked by replaying the
//! Python plugin's recorded steps (`pparse replay`): same input, byte-identical output, so the state layout,
//! the request ids and the order of the ops follow the Python code exactly.
//!
//! Tree: root value `{tensor_count, shard_count, metadata?}`; one `ref` child per `weight_map` entry in file
//! order (value `{name, shard}`, an error on it when the shard is not text); then one `shard` child per
//! distinct shard file in first-use order (value `{name, tensors}`). The `json` child holds the file's tree.
//! The manifest claims `shard` as a companion file, so a unipath that reaches a `ref` goes on to the tensor of
//! that name in the shard (spec/unipath.md).
#![cfg_attr(target_arch = "wasm32", no_std)]
#![deny(unsafe_code)]

extern crate alloc;

use alloc::vec;
use alloc::vec::Vec;
use pparse_sdk::cbor::Value;
use pparse_sdk::msg::*;
use pparse_sdk::pool::*;
use pparse_sdk::{Plugin, Probe, export_plugin};

const PAGE: u64 = 64;
const META_PAGE: u64 = 64;
/// How much of a source the probe reads.
const PROBE_WINDOW: u64 = 64 << 10;

#[derive(Default)]
pub struct Index {
    pool: Pool,
}

enum Flow {
    Again(Vec<POp>),
    Wait(Vec<PReq>),
    Done(Vec<POp>),
    Fail(ErrorCode, &'static str),
}

/// A scalar of a reply as a planned value (what the state and the ops hold).
fn pv(pool: &mut Pool, v: &Value) -> PV {
    match v {
        Value::Null => PV::Null,
        Value::Bool(b) => PV::Bool(*b),
        Value::Int(n) => PV::Int(*n),
        Value::Float32(b) => PV::Float32(*b),
        Value::Float64(b) => PV::Float64(*b),
        Value::Text(s) => pool.text(s.as_bytes()),
        Value::Span { source, offset, length } => PV::Span(Span { source: *source, offset: *offset, length: *length }),
        Value::List(items) => PV::List(items.iter().map(|i| pv(pool, i)).collect()),
        _ => PV::Null,
    }
}

fn scalars<'a, 'b>(r: Option<&'b ReplyResult<'a>>) -> Option<Vec<&'b Value<'a>>> {
    let Some(ReplyResult::Deref(DerefResult::List(items))) = r else { return None };
    items.iter().map(|i| if let DerefItem::Scalar(v) = i { Some(v) } else { None }).collect()
}

fn reply<'a, 'b>(input: &'b Input<'a>, id: u64) -> Option<&'b ReplyResult<'a>> {
    input.replies.iter().find(|r| r.id == id).map(|r| &r.result)
}

impl Index {
    fn deref(pool: &mut Pool, id: u64, node: NodeRef, key: &str, op: DerefOp) -> PReq {
        PReq::Deref { id, node, path: vec![PStep::Key(pool.add_slice(key.as_bytes()))], op, load: false }
    }

    /// Returns the flow and the state to save (for `Again`).
    fn advance(pool: &mut Pool, input: &Input, next: &mut PV) -> Flow {
        let span = input.span;
        let Value::List(st) = &input.state else {
            // The first step: ask for the json child.
            let Some(r) = reply(input, 1) else {
                return Flow::Wait(vec![PReq::Child {
                    id: 1,
                    parser: "json",
                    fixed: PFixed::Empty,
                    init: PV::List(vec![PV::Str("init"), PV::Str("object"), PV::Bool(false)]),
                    span,
                    required: true,
                    want_value: true,
                    kind: Some("object"),
                }]);
            };
            return match r {
                ReplyResult::Error(e) => Flow::Fail(if e.code == ErrorCode::Truncated { ErrorCode::Truncated } else { ErrorCode::Malformed }, "the index is not a valid JSON object"),
                ReplyResult::Child { node, .. } => {
                    *next = PV::List(vec![PV::Str("meta"), PV::Node(*node)]);
                    Flow::Again(vec![])
                }
                _ => Flow::Fail(ErrorCode::Internal, "unexpected reply"),
            };
        };
        let (Some(Value::Text(kind)), Some(Value::NodeRef { id, generation })) = (st.first(), st.get(1)) else { return Flow::Fail(ErrorCode::Internal, "unknown state") };
        let header = NodeRef { id: *id, generation: *generation };
        match *kind {
            "meta" => {
                let Some(r2) = reply(input, 2) else {
                    let reqs = vec![
                        Self::deref(pool, 2, header, "metadata", DerefOp::Value),
                        Self::deref(pool, 3, header, "metadata", DerefOp::Keys { from: 0, count: META_PAGE }),
                        Self::deref(pool, 4, header, "metadata", DerefOp::Values { from: 0, count: META_PAGE }),
                    ];
                    return Flow::Wait(reqs);
                };
                let mut meta = PV::Null;
                match r2 {
                    ReplyResult::Deref(DerefResult::Item(DerefItem::Object { .. })) => {
                        let (Some(keys), Some(vals)) = (scalars(reply(input, 3)), scalars(reply(input, 4))) else {
                            return Flow::Fail(ErrorCode::Malformed, "metadata must be an object of scalars");
                        };
                        let pairs: Vec<PV> = keys.iter().zip(vals.iter()).map(|(k, v)| PV::List(vec![pv(pool, k), pv(pool, v)])).collect();
                        meta = PV::List(pairs);
                    }
                    ReplyResult::Deref(DerefResult::Missing) => {}
                    _ => return Flow::Fail(ErrorCode::Malformed, "metadata must be an object"),
                }
                *next = PV::List(vec![PV::Str("wm"), PV::Node(header), PV::int(0), PV::int(0), PV::List(vec![]), meta]);
                Flow::Again(vec![])
            }
            "wm" => {
                let [_, _, Value::Int(frm), Value::Int(count), Value::List(shards), meta] = st.as_slice() else { return Flow::Fail(ErrorCode::Internal, "unknown state") };
                let (frm, count) = (*frm as u64, *count as u64);
                let Some(r2) = reply(input, 5) else {
                    let mut reqs = Vec::new();
                    if frm == 0 {
                        reqs.push(Self::deref(pool, 5, header, "weight_map", DerefOp::Value));
                    } else {
                        reqs.push(Self::deref(pool, 5, header, "weight_map", DerefOp::Len));
                    }
                    reqs.push(Self::deref(pool, 6, header, "weight_map", DerefOp::Keys { from: frm, count: PAGE }));
                    reqs.push(Self::deref(pool, 7, header, "weight_map", DerefOp::Values { from: frm, count: PAGE }));
                    return Flow::Wait(reqs);
                };
                if frm == 0 && !matches!(r2, ReplyResult::Deref(DerefResult::Item(DerefItem::Object { .. }))) {
                    return Flow::Fail(ErrorCode::Malformed, "the index has no weight_map object");
                }
                let (Some(keys), Some(vals)) = (scalars(reply(input, 6)), scalars(reply(input, 7))) else {
                    return Flow::Fail(ErrorCode::Internal, "the weight_map could not be read");
                };
                if keys.len() != vals.len() {
                    return Flow::Fail(ErrorCode::Internal, "the weight_map could not be read");
                }
                // The shards so far: (name as a value, count).
                let mut sh: Vec<(Value, u64)> = Vec::new();
                for s in shards {
                    if let Value::List(p) = s {
                        if let [n, Value::Int(c)] = p.as_slice() {
                            sh.push((n.clone(), *c as u64));
                        }
                    }
                }
                let mut ops: Vec<POp> = Vec::new();
                for (k, v) in keys.iter().zip(vals.iter()) {
                    let local = ops.len() as u64;
                    let shard = if matches!(v, Value::Text(_)) { pv(pool, v) } else { PV::Null };
                    ops.push(POp::Add { local, parent: NodeTarget::SelfNode, kind: "ref", span: None, value: PV::map(vec![("name", pv(pool, k)), ("shard", shard)]) });
                    if !matches!(v, Value::Text(_)) {
                        ops.push(POp::Error { node: NodeTarget::Local(local), code: ErrorCode::Malformed, message: "the shard of a tensor must be a file name" });
                        continue;
                    }
                    match sh.iter_mut().find(|s| &s.0 == *v) {
                        Some(s) => s.1 += 1,
                        None => sh.push(((*v).clone(), 1)),
                    }
                }
                let count = count + keys.len() as u64;
                if (keys.len() as u64) < PAGE {
                    let n = ops.len() as u64;
                    for (i, (name, tensors)) in sh.iter().enumerate() {
                        let name = pv(pool, name);
                        ops.push(POp::Add { local: n + i as u64, parent: NodeTarget::SelfNode, kind: "shard", span: None, value: PV::map(vec![("name", name), ("tensors", PV::int(*tensors))]) });
                    }
                    let mut total = vec![("tensor_count", PV::int(count)), ("shard_count", PV::int(sh.len() as u64))];
                    if *meta != Value::Null {
                        let pairs = match meta {
                            Value::List(p) => p
                                .iter()
                                .filter_map(|e| if let Value::List(kv) = e { if let [k, v] = kv.as_slice() { Some((pv(pool, k), pv(pool, v))) } else { None } } else { None })
                                .collect(),
                            _ => Vec::new(),
                        };
                        total.push(("metadata", PV::Map(pairs)));
                    }
                    ops.push(POp::Set { node: NodeTarget::SelfNode, path: vec![], value: PV::map(total) });
                    return Flow::Done(ops);
                }
                let shards_pv: Vec<PV> = sh.iter().map(|(n, c)| PV::List(vec![pv(pool, n), PV::int(*c)])).collect();
                *next = PV::List(vec![PV::Str("wm"), PV::Node(header), PV::int(frm + keys.len() as u64), PV::int(count), PV::List(shards_pv), pv(pool, meta)]);
                Flow::Again(ops)
            }
            _ => Flow::Fail(ErrorCode::Internal, "unknown state"),
        }
    }
}

impl Plugin for Index {
    fn manifest() -> Manifest<'static> {
        Manifest {
            id: "safetensors_index",
            version: "0.1.0",
            kind: Kind::Native,
            abi_version: 1,
            architecture: None,
            roles: vec![Role::Parser],
            identification: Identification {
                extensions: vec![".safetensors.index.json"],
                magic: vec![],
                rank: Rank::Structure,
                supersedes: vec!["json"],
                load_policy: LoadPolicy::Full,
                claims: vec![Claim { anchor: "*.safetensors.index.json", members: vec![("shard", "*.safetensors")], required: vec![] }],
                container: None,
            },
            profiles: vec![],
            unipath_drivers: vec!["ns+safetensors-index"],
            value_layout_cddl: None,
            runtime_requirements: vec![],
        }
    }

    fn new() -> Self {
        Index::default()
    }

    /// An object with a `weight_map` near its beginning.
    fn probe(&mut self, _name: &str, input: &Input) -> Probe {
        let span = input.span;
        let length = PROBE_WINDOW.min(span.length);
        let Some(w) = input.windows.first() else { return Probe::Read(vec![(1, Range { source: span.source, offset: span.offset, length })]) };
        let key = b"\"weight_map\"";
        if w.data.iter().find(|b| !b" \t\r\n".contains(b)) != Some(&b'{') {
            Probe::Is(false)
        } else if w.data.windows(key.len()).any(|x| x == key) {
            Probe::Is(true)
        } else if length == span.length {
            Probe::Is(false)
        } else {
            Probe::Unknown
        }
    }

    fn step<'a>(&'a mut self, input: &'a Input<'a>) -> Output<'a> {
        self.pool.clear();
        let mut pool = core::mem::take(&mut self.pool);
        let mut next = PV::Null;
        let flow = Self::advance(&mut pool, input, &mut next);
        // The state of a step that does not change it is the one it was given (also for Done and Fail).
        let same = |pool: &mut Pool| pv(pool, &input.state);
        let plan = match flow {
            Flow::Again(ops) => Plan { state: Some(next), ops, requests: vec![], status: PStatus::Again },
            Flow::Wait(requests) => Plan { state: Some(same(&mut pool)), ops: vec![], requests, status: PStatus::Wait },
            Flow::Done(ops) => Plan { state: Some(same(&mut pool)), ops, requests: vec![], status: PStatus::Done(input.span.length) },
            Flow::Fail(c, m) => Plan { state: Some(same(&mut pool)), ops: vec![], requests: vec![], status: PStatus::Failed(c, m) },
        };
        self.pool = pool;
        let this: &'a Index = self;
        let mut out = plan.build(&this.pool);
        if out.status == Status::Wait || matches!(out.status, Status::Done(_) | Status::Failed(_)) {
            out.state = input.state.clone();
        }
        out
    }
}

export_plugin!(pparse_plugin_v1_safetensors_index, Index);
