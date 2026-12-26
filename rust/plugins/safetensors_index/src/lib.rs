//! The parser for the index of a model in several files (`model.safetensors.index.json`, and `flax_model.msgpack.index.json`), the Rust port of the Python RPC plugin
//! `python/thirdparty/pparse/examples/safetensors_index.py` (M3 stage 5). The port is checked by replaying the
//! Python plugin's recorded steps (`pparse replay`): same input, byte-identical output, so the state layout,
//! the request ids and the order of the ops follow the Python code exactly. Unlike it this one keeps the state itself.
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
use pparse_sdk::cbor::{Value, encode_value};
use pparse_sdk::live::{Cx, Flow, Live, State};
use pparse_sdk::msg::*;
use pparse_sdk::pool::*;
use pparse_sdk::{Plugin, Probe, export_plugin};

const PAGE: u64 = 64;
const META_PAGE: u64 = 64;
/// How much of a source the probe reads.
const PROBE_WINDOW: u64 = 64 << 10;

#[derive(Default)]
pub struct Index {
    live: Live<St>,
}

/// What is next; `header` is the JSON object.
enum St {
    Start,
    Meta { header: NodeRef },
    Weights { header: NodeRef, from: u64, count: u64, shards: Vec<(Vec<u8>, u64)>, last: usize, meta: Option<Vec<(Vec<u8>, Vec<u8>)>> },
}

impl State for St {
    fn decode(v: &Value, _: Span) -> Option<St> {
        let Value::List(st) = v else { return Some(St::Start) };
        let (Some(Value::Text(kind)), Some(Value::NodeRef { id, generation })) = (st.first(), st.get(1)) else { return None };
        let header = NodeRef { id: *id, generation: *generation };
        if *kind == "meta" {
            return Some(St::Meta { header });
        }
        let [_, _, Value::Int(from), Value::Int(count), Value::List(shards), meta] = st.as_slice() else { return None };
        let shard = |v: &Value| match pair(v)? {
            (Value::Text(name), Value::Int(n)) => Some((name.as_bytes().to_vec(), *n as u64)),
            _ => None,
        };
        let shards = shards.iter().map(shard).collect::<Option<_>>()?;
        let meta = match meta {
            Value::List(p) => Some(p.iter().map(|e| pair(e).map(|(k, v)| (encoded(k), encoded(v)))).collect::<Option<_>>()?),
            _ => None,
        };
        Some(St::Weights { header, from: *from as u64, count: *count as u64, shards, last: 0, meta })
    }

    fn encode(&self, pool: &mut Pool) -> PV {
        match self {
            St::Start => PV::Null,
            St::Meta { header } => PV::List(vec![PV::Str("meta"), PV::Node(*header)]),
            St::Weights { header, from, count, shards, meta, .. } => {
                let shards = shards.iter().map(|(n, c)| PV::List(vec![pool.text(n), PV::int(*c)])).collect();
                let meta = match meta {
                    Some(m) => PV::List(m.iter().map(|(k, v)| PV::List(vec![PV::Encoded(pool.add_slice(k)), PV::Encoded(pool.add_slice(v))])).collect()),
                    None => PV::Null,
                };
                PV::List(vec![PV::Str("wm"), PV::Node(*header), PV::int(*from), PV::int(*count), PV::List(shards), meta])
            }
        }
    }
}

fn pair<'a, 'b>(v: &'b Value<'a>) -> Option<(&'b Value<'a>, &'b Value<'a>)> {
    if let Value::List(p) = v { if let [a, b] = p.as_slice() { return Some((a, b)) } }
    None
}

/// A scalar as CBOR; what is none is null.
fn encoded(v: &Value) -> Vec<u8> {
    let mut out = Vec::new();
    let known = matches!(v, Value::Bool(_) | Value::Int(_) | Value::Float32(_) | Value::Float64(_) | Value::Text(_) | Value::Span { .. });
    encode_value(&mut out, if known { v } else { &Value::Null });
    out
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

    fn advance(cx: &mut Cx, st: &mut St, input: &Input) -> Flow {
        let Cx { pool, ops } = cx;
        match st {
            St::Start => {
                let Some(r) = reply(input, 1) else {
                    return Flow::Wait(vec![PReq::Child {
                        id: 1,
                        parser: "json",
                        fixed: PFixed::Empty,
                        init: PV::List(vec![PV::Str("init"), PV::Str("object"), PV::Bool(false)]),
                        span: input.span,
                        required: true,
                        want_value: true,
                        kind: Some("object"),
                    }]);
                };
                match r {
                    ReplyResult::Error(e) => Flow::Fail(if e.code == ErrorCode::Truncated { ErrorCode::Truncated } else { ErrorCode::Malformed }, "the index is not a valid JSON object"),
                    ReplyResult::Child { node, .. } => {
                        *st = St::Meta { header: *node };
                        Flow::Again
                    }
                    _ => Flow::Fail(ErrorCode::Internal, "unexpected reply"),
                }
            }
            St::Meta { header } => {
                let header = *header;
                let Some(r2) = reply(input, 2) else {
                    let reqs = vec![
                        Self::deref(pool, 2, header, "metadata", DerefOp::Value),
                        Self::deref(pool, 3, header, "metadata", DerefOp::Keys { from: 0, count: META_PAGE }),
                        Self::deref(pool, 4, header, "metadata", DerefOp::Values { from: 0, count: META_PAGE }),
                    ];
                    return Flow::Wait(reqs);
                };
                let meta = match r2 {
                    ReplyResult::Deref(DerefResult::Item(DerefItem::Object { .. })) => {
                        let (Some(keys), Some(vals)) = (scalars(reply(input, 3)), scalars(reply(input, 4))) else {
                            return Flow::Fail(ErrorCode::Malformed, "metadata must be an object of scalars");
                        };
                        Some(keys.iter().zip(vals.iter()).map(|(k, v)| (encoded(k), encoded(v))).collect())
                    }
                    ReplyResult::Deref(DerefResult::Missing) => None,
                    _ => return Flow::Fail(ErrorCode::Malformed, "metadata must be an object"),
                };
                *st = St::Weights { header, from: 0, count: 0, shards: Vec::new(), last: 0, meta };
                Flow::Again
            }
            St::Weights { header, from, count, shards, last, meta } => {
                let Some(r2) = reply(input, 5) else {
                    return Flow::Wait(vec![
                        Self::deref(pool, 5, *header, "weight_map", if *from == 0 { DerefOp::Value } else { DerefOp::Len }),
                        Self::deref(pool, 6, *header, "weight_map", DerefOp::Keys { from: *from, count: PAGE }),
                        Self::deref(pool, 7, *header, "weight_map", DerefOp::Values { from: *from, count: PAGE }),
                    ]);
                };
                if *from == 0 && !matches!(r2, ReplyResult::Deref(DerefResult::Item(DerefItem::Object { .. }))) {
                    return Flow::Fail(ErrorCode::Malformed, "the index has no weight_map object");
                }
                let (keys, vals) = match (scalars(reply(input, 6)), scalars(reply(input, 7))) {
                    (Some(k), Some(v)) if k.len() == v.len() => (k, v),
                    _ => return Flow::Fail(ErrorCode::Internal, "the weight_map could not be read"),
                };
                for (k, v) in keys.iter().zip(vals.iter()) {
                    let local = ops.len() as u64;
                    let name = PV::Encoded(pool.add_slice(&encoded(k)));
                    let file = if let Value::Text(s) = v { Some(s.as_bytes()) } else { None };
                    let shard = file.map_or(PV::Null, |s| pool.text(s));
                    ops.push(POp::Add { local, parent: NodeTarget::SelfNode, kind: "ref", span: None, value: PV::map(vec![("name", name), ("shard", shard)]) });
                    let Some(file) = file else {
                        ops.push(POp::Error { node: NodeTarget::Local(local), code: ErrorCode::Malformed, message: "the shard of a tensor must be a file name" });
                        continue;
                    };
                    // Most often the shard is that of the tensor before.
                    if shards.get(*last).is_none_or(|s| s.0 != file) {
                        *last = shards.iter().position(|s| s.0 == file).unwrap_or(shards.len());
                        if *last == shards.len() {
                            shards.push((file.to_vec(), 0));
                        }
                    }
                    shards[*last].1 += 1;
                }
                let n = keys.len() as u64;
                (*from, *count) = (*from + n, *count + n);
                if n == PAGE {
                    return Flow::Again;
                }
                let first = ops.len() as u64;
                for (i, (name, tensors)) in shards.iter().enumerate() {
                    let name = pool.text(name);
                    ops.push(POp::Add { local: first + i as u64, parent: NodeTarget::SelfNode, kind: "shard", span: None, value: PV::map(vec![("name", name), ("tensors", PV::int(*tensors))]) });
                }
                let mut total = vec![("tensor_count", PV::int(*count)), ("shard_count", PV::int(shards.len() as u64))];
                if let Some(m) = meta {
                    total.push(("metadata", PV::Map(m.iter().map(|(k, v)| (PV::Encoded(pool.add_slice(k)), PV::Encoded(pool.add_slice(v)))).collect())));
                }
                ops.push(POp::Set { node: NodeTarget::SelfNode, path: vec![], value: PV::map(total) });
                Flow::Done(input.span.length)
            }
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
                extensions: vec![".safetensors.index.json", ".msgpack.index.json"],
                magic: vec![],
                rank: Rank::Structure,
                supersedes: vec!["json"],
                load_policy: LoadPolicy::Full,
                claims: vec![
                    Claim { anchor: "*.safetensors.index.json", members: vec![("shard", "*.safetensors")], required: vec![], parts: None, tree: None },
                    Claim { anchor: "*.msgpack.index.json", members: vec![("shard", "*.msgpack")], required: vec![], parts: None, tree: None },
                ],
                container: None,
            },
            profiles: vec![],
            unipath_drivers: vec!["ns+safetensors-index"],
            value_layout_cddl: None,
            runtime_requirements: vec![],
            inputs: 1,
            takes: vec![],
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
        self.live.step(input, |cx, st| Self::advance(cx, st, input))
    }
}

export_plugin!(pparse_plugin_v1_safetensors_index, Index);
