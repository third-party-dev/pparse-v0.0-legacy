//! The keras parser plugin (M5): what Keras saves, on top of the hdf5, zip and json parsers.
//! Format notes: `packages/thirdparty_pparse/docs/formats/FORMAT-keras.md`.
//!
//! * `.keras`: a zip of `metadata.json`, `config.json` and `model.weights.h5`. The first child is the `array` of the
//!   archive's entries, and what is in these three is parsed there.
//! * `.weights.h5`, and the file in the archive: each group called `vars` holds the variables of one object as the
//!   datasets `0`, `1` and so on. The first child is the tree of the hdf5 parser, an `array` too.
//!   Keras can save a model as a folder with these three files. So a `config` node `{name: "config.json", config, offset: 0}` stands
//!   for the configuration beside such a file, which has to be read by its path; it need not exist.
//! * The older `.h5` (`legacy`): `layer_names` lists the layers and `weight_names` of a layer its weights. The configuration
//!   is in attributes of the file: a `config` node `{name}` for each (`model_config`, `training_config`) holds its JSON.
//!   Keras cuts attributes over 64512 bytes into pieces (`model_config0`, ...); they are put together here.
//! * `.weights.json`, the index of weights in several files: the `json` tree, then an `array` `"links"` with a `link` node
//!   for each group of variables and file, so a unipath goes on in that file, then a `shard` node per file.
//!
//! One `tensor` node per variable follows: `{name, path, layer?, role, dtype, itemsize, shape, nbytes, type?, byte_order?}`,
//! and its span is its bytes. `name` is the one Keras stored (`dense/kernel`), or `<layer>/<number>` where it stores
//! none; `path` is the dataset's name in the HDF5 tree. `role` is `weight`, `optimizer` or `metric`. A dataset that Keras
//! does not name is a tensor too, called by its path.
//!
//! The root's value is `{layout: "keras", "weights", "legacy" or "index", keras_version?, backend?, date_saved?,
//! tensor_count}`.
//!
//! The plugin is also a codec, for the pieces of an attribute.
#![cfg_attr(target_arch = "wasm32", no_std)]
#![deny(unsafe_code)]

extern crate alloc;

mod codec;
mod index;
mod state;

use alloc::collections::{BTreeMap, BTreeSet};
use alloc::vec;
use alloc::vec::Vec;
use codec::Part;
use pparse_sdk::cbor::{Value, encode_value};
use pparse_sdk::live::{Cx, Flow, Live};
use pparse_sdk::msg::*;
use pparse_sdk::pool::*;
use pparse_sdk::{Plugin, Probe, export_plugin, zip};
use state::{Config, Object, Phase, St, Tensor, NONE};

const HDF5: &[u8] = b"\x89HDF\r\n\x1a\n";
const ZIP: &[u8] = b"PK\x03\x04";
const WEIGHTS: &[u8] = b"model.weights.h5";
/// Keras has a function that writes this, but none of its interfaces calls it so, and it does not load it again.
const PICKLED: &[u8] = b"model.weights.npz";
const METADATA: &[u8] = b"metadata.json";

const R_HEAD: u64 = 1;
const R_CARRIER: u64 = 2;
const R_PAGE: u64 = 3;
const R_VERSION: u64 = 4;
const R_DATE: u64 = 5;
const R_WEIGHTS: u64 = 6;
const R_LINKS: u64 = 7;
/// And the number of the config.
const R_DERIVE: u64 = 10;
/// And the place in the batch.
const R_TENSOR: u64 = 100;
/// The probe's.
const P_HEAD: u64 = 1;
const P_TAIL: u64 = 2;
const P_DIR: u64 = 3;

/// Objects read per request (fewer when their values are long).
pub(crate) const PAGE: u64 = 256;
const BATCH: usize = 64;
/// How much of an HDF5 file the probe searches.
const PROBE: u64 = 64 << 10;
const MAX_LINKS: usize = 32;
/// The attributes with a configuration.
const CONFIGS: [&str; 2] = ["model_config", "training_config"];

type R<'a, 'b> = Option<&'b ReplyResult<'a>>;

pub(crate) fn reply<'a, 'b>(input: &'b Input<'a>, id: u64) -> R<'a, 'b> {
    input.replies.iter().find(|r| r.id == id).map(|r| &r.result)
}

pub(crate) fn field<'a, 'b>(v: &'b Value<'a>, name: &str) -> Option<&'b Value<'a>> {
    let Value::Map(pairs) = v else { return None };
    pairs.iter().find(|(k, _)| *k == Value::Text(name)).map(|(_, v)| v)
}

pub(crate) fn text<'a>(v: &Value<'a>) -> Option<&'a [u8]> {
    match v {
        Value::Text(s) => Some(s.as_bytes()),
        Value::EncodedText { raw, .. } => Some(raw),
        _ => None,
    }
}

/// An attribute of an object, or the pieces Keras cut it into.
fn attribute<'a, 'b>(object: &'b Value<'a>, name: &str) -> Vec<&'b Value<'a>> {
    let Some(Value::Map(all)) = field(object, "attributes") else { return Vec::new() };
    let mut pieces = BTreeMap::new();
    for (k, v) in all {
        let Some(rest) = text(k).and_then(|k| k.strip_prefix(name.as_bytes())) else { continue };
        if rest.is_empty() {
            return vec![v];
        }
        if rest.len() < 8 && (rest == b"0" || rest[0] != b'0') && rest.iter().all(u8::is_ascii_digit) {
            pieces.insert(rest.iter().fold(0usize, |n, c| n * 10 + (c - b'0') as usize), v);
        }
    }
    pieces.into_iter().enumerate().take_while(|(i, (n, _))| i == n).map(|(_, (_, v))| v).collect()
}

/// An attribute with a list of names.
fn names(object: &Value, name: &str) -> Option<Vec<Vec<u8>>> {
    let pieces = attribute(object, name);
    let mut out = Vec::new();
    for p in &pieces {
        match p {
            Value::List(l) => out.extend(l.iter().filter_map(text).map(<[u8]>::to_vec)),
            v => out.extend(text(v).map(<[u8]>::to_vec)),
        }
    }
    (!pieces.is_empty()).then_some(out)
}

fn one(object: &Value, name: &str) -> Option<Vec<u8>> {
    text(attribute(object, name).first()?).map(<[u8]>::to_vec)
}

pub(crate) fn copy(pool: &mut Pool, v: &Value) -> PV {
    let mut out = Vec::new();
    encode_value(&mut out, v);
    PV::Encoded(pool.add(out))
}

pub(crate) fn json(id: u64, span: Span) -> PReq {
    PReq::Child { id, parser: "json", fixed: PFixed::Empty, init: json_init(), span, required: true, want_value: true, kind: Some("object") }
}

fn json_init() -> PV {
    PV::List(vec![PV::Str("init"), PV::Str("object"), PV::Bool(false)])
}

pub(crate) fn failed(e: &StepError, message: &'static str) -> Flow {
    match e.code {
        ErrorCode::Truncated => Flow::Fail(ErrorCode::Truncated, "the file is cut: what is in it was read"),
        ErrorCode::Limit => Flow::Fail(ErrorCode::Limit, "a part of the file is over a limit"),
        ErrorCode::Unsupported => Flow::Fail(ErrorCode::Unsupported, message),
        _ => Flow::Fail(ErrorCode::Malformed, message),
    }
}

fn parent(path: &[u8]) -> (&[u8], &[u8]) {
    match path.iter().rposition(|c| *c == b'/') {
        Some(i) => (&path[..i], &path[i + 1..]),
        None => (b"", path),
    }
}

fn join(a: &[u8], b: &[u8]) -> Vec<u8> {
    // A name in Keras can begin or end with a slash, or have none.
    let steps: Vec<&[u8]> = a.split(|c| *c == b'/').chain(b.split(|c| *c == b'/')).filter(|s| !s.is_empty()).collect();
    steps.join(&b'/')
}

fn role(path: &[u8]) -> u8 {
    let top = path.split(|c| *c == b'/').next().unwrap_or(b"");
    match top {
        b"optimizer" | b"optimizer_weights" => 1,
        t if t.starts_with(b"metrics") => 2,
        _ => 0,
    }
}

/// The group of variables a dataset is in.
fn vars(path: &[u8]) -> Option<&[u8]> {
    let (group, _) = parent(path);
    (parent(group).1 == b"vars").then_some(group)
}

impl St {
    /// The object with this path, also by way of links.
    fn find(&self, path: &[u8]) -> Option<u64> {
        let mut path = path.to_vec();
        for _ in 0..MAX_LINKS {
            if let Some(o) = self.objects.get(&path) {
                return Some(o.index);
            }
            let cut = (1..=path.len()).rev().filter(|i| path.get(*i).is_none_or(|c| *c == b'/')).find(|i| self.links.contains_key(&path[..*i]))?;
            path = join(self.links.get(&path[..cut])?, &path[cut..]);
        }
        None
    }

    /// What the attributes of a group say about names.
    fn group(&mut self, path: &[u8], v: &Value) {
        if let Some(n) = names(v, "layer_names") {
            self.layers = Some((path.to_vec(), n));
        }
        if let Some(n) = names(v, "weight_names") {
            self.weights.insert(path.to_vec(), n);
        }
        if parent(path).1 == b"vars" {
            if let Some(n) = one(v, "name") {
                self.vars.insert(path.to_vec(), n);
            }
        }
        self.legacy |= self.layers.is_some() || path == b"model_weights";
    }

    /// All the objects are known: the tensors, in the order of their nodes.
    fn plan(&mut self) {
        let mut out: Vec<Tensor> = Vec::new();
        let mut done = BTreeSet::new();
        let mut whole = true;
        if self.legacy {
            let (base, layers) = self.layers.take().unwrap_or_default();
            let groups = layers.iter().map(|l| (Some(l), join(&base, l))).chain([(None, b"optimizer_weights".to_vec())]);
            'all: for (layer, group) in groups {
                let Some(names) = self.weights.get(&group) else {
                    // A layer without weights has an empty list, so this one is not there.
                    whole &= !(self.cut && layer.is_some());
                    if !whole {
                        break;
                    }
                    continue;
                };
                for name in names {
                    let index = self.find(&join(&group, name)).unwrap_or(NONE);
                    if index == NONE && self.cut {
                        whole = false;
                        break 'all;
                    }
                    done.insert(index);
                    out.push(Tensor { name: name.clone(), layer: layer.cloned(), role: layer.is_none() as u8, index });
                }
            }
        }
        if whole {
            // The rest in the order of the file; the variables of a group by number.
            let mut rest: Vec<(&Vec<u8>, &Object)> = self.objects.iter().filter(|(p, o)| (o.dataset || !self.legacy && vars(p).is_some()) && !done.contains(&o.index)).collect();
            rest.sort_by_key(|(_, o)| o.index);
            let mut at = 0;
            while at < rest.len() {
                let group = vars(rest[at].0).filter(|_| !self.legacy);
                let n = if group.is_some() { rest[at..].iter().take_while(|(p, _)| vars(p) == group).count() } else { 1 };
                rest[at..at + n].sort_by_key(|(p, _)| (parent(p).1.len(), parent(p).1));
                for (path, o) in &rest[at..at + n] {
                    let layer = group.and_then(|g| self.vars.get(g)).cloned();
                    let name = layer.as_ref().map_or_else(|| path.to_vec(), |l| [l.as_slice(), parent(path).1].join(&b'/'));
                    out.push(Tensor { name, layer, role: role(path), index: o.index });
                }
                at += n;
            }
        }
        self.tensors = out;
        // Only the tensors are needed from here on.
        (self.objects, self.links, self.weights, self.vars) = Default::default();
    }
}

fn page(st: &St, node: NodeRef, path: Vec<PStep>, id: u64) -> Flow {
    Flow::Wait(vec![PReq::Deref { id, node, path, op: DerefOp::Values { from: st.from, count: st.page }, load: false }])
}

/// The items of the page that was asked for; `None`: it has to be asked for (again).
fn items<'a, 'b>(st: &mut St, r: R<'a, 'b>) -> Result<Option<&'b [DerefItem<'a>]>, Flow> {
    match r {
        None => Ok(None),
        Some(ReplyResult::Deref(DerefResult::List(l))) => Ok(Some(l)),
        Some(ReplyResult::Error(e)) if e.code == ErrorCode::Limit => {
            if st.page > 1 {
                st.page /= 4;
            } else {
                // One object with more than 1 MiB of attributes is none of Keras'.
                (st.from, st.page) = (st.from + 1, PAGE);
            }
            Ok(None)
        }
        _ => Err(Flow::Fail(ErrorCode::Internal, "the objects of the file could not be read")),
    }
}

fn advance(cx: &mut Cx, st: &mut St, input: &Input) -> Flow {
    let span = input.span;
    match st.phase {
        Phase::Head => {
            let Some(w) = input.windows.iter().find(|w| w.request == R_HEAD) else {
                if span.length < 8 {
                    return Flow::Fail(ErrorCode::Truncated, "the file ends in its first bytes");
                }
                return Flow::Wait(vec![PReq::Bytes { id: R_HEAD, ranges: vec![Range { source: span.source, offset: span.offset, length: 1 }] }]);
            };
            st.phase = match w.data.first() {
                Some(b'P') => Phase::Zip,
                Some(b'{' | b' ' | b'\n' | b'\r' | b'\t') => Phase::Json,
                _ => Phase::Hdf5,
            };
            Flow::Again
        }
        Phase::Json | Phase::Index | Phase::Lists | Phase::Shards => index::advance(cx, st, input),
        Phase::Zip => match reply(input, R_CARRIER) {
            None => {
                let parser = |name, parser| vec![PV::Str(name), PV::Str(parser), PV::Null];
                let weights = [parser("model.weights.h5", "hdf5"), vec![PV::Str("array")]].into_iter().flatten().collect();
                let parsers = [weights, parser("config.json", "json"), parser("metadata.json", "json")];
                let parsers = PV::List(parsers.into_iter().map(PV::List).collect());
                let fixed = PFixed::Value(PV::map(vec![("verify", PV::Bool(false)), ("identify", PV::Bool(false)), ("parsers", parsers)]));
                Flow::Wait(vec![PReq::Child { id: R_CARRIER, parser: "zip", fixed, init: PV::Null, span, required: true, want_value: true, kind: Some("array") }])
            }
            Some(ReplyResult::Child { node, value, .. }) => {
                st.zip = *node;
                st.cut = value.as_ref().and_then(|v| field(v, "forward")).is_some();
                st.phase = Phase::Entries;
                Flow::Again
            }
            Some(ReplyResult::Error(e)) => failed(e, "not a zip archive"),
            _ => Flow::Fail(ErrorCode::Internal, "unexpected reply"),
        },
        Phase::Entries => {
            let list = match items(st, reply(input, R_PAGE)) {
                Err(f) => return f,
                Ok(None) => return page(st, st.zip, vec![], R_PAGE),
                Ok(Some(l)) => l,
            };
            for (i, item) in (st.from..).zip(list) {
                let DerefItem::Scalar(v) = item else { continue };
                match field(v, "name").and_then(text) {
                    Some(WEIGHTS) => st.entry = Some(i),
                    Some(PICKLED) => st.npz = true,
                    Some(METADATA) => st.metadata = Some(i),
                    _ => {}
                }
            }
            st.from += list.len() as u64;
            if list.len() as u64 == st.page {
                return page(st, st.zip, vec![], R_PAGE);
            }
            (st.from, st.page) = (0, PAGE);
            st.phase = Phase::Metadata;
            Flow::Again
        }
        Phase::Metadata => {
            let asks = [(R_VERSION, "keras_version"), (R_DATE, "date_saved")];
            if let Some(m) = st.metadata {
                if reply(input, R_VERSION).is_none() {
                    let ask = |(id, key): (u64, &str)| PReq::Deref { id, node: st.zip, path: vec![PStep::Index(m), PStep::Key(cx.pool.add_slice(key.as_bytes()))], op: DerefOp::Value, load: true };
                    return Flow::Wait(asks.into_iter().map(ask).collect());
                }
                for (i, (id, _)) in asks.into_iter().enumerate() {
                    match reply(input, id) {
                        Some(ReplyResult::Deref(DerefResult::Item(DerefItem::Scalar(v)))) => st.info[2 * i] = text(v).map(<[u8]>::to_vec),
                        Some(ReplyResult::Error(_)) if i == 0 && !st.cut => {
                            cx.ops.push(POp::Error { node: NodeTarget::SelfNode, code: ErrorCode::Malformed, message: "metadata.json could not be read" });
                        }
                        _ => {}
                    }
                }
            }
            st.phase = Phase::Weights;
            Flow::Again
        }
        Phase::Weights => {
            let Some(entry) = st.entry else {
                return if st.cut {
                    Flow::Fail(ErrorCode::Truncated, "the file ends before model.weights.h5")
                } else if st.npz {
                    let message = "the weights are in model.weights.npz as pickled Python objects, which are not read: only the configuration is there";
                    cx.ops.push(POp::Error { node: NodeTarget::SelfNode, code: ErrorCode::Unsupported, message });
                    end(cx, st, span)
                } else {
                    Flow::Fail(ErrorCode::Unsupported, "the archive has no model.weights.h5")
                };
            };
            match reply(input, R_WEIGHTS) {
                None => Flow::Wait(vec![PReq::Deref { id: R_WEIGHTS, node: st.zip, path: vec![PStep::Index(entry)], op: DerefOp::Content, load: true }]),
                Some(ReplyResult::Deref(DerefResult::Item(DerefItem::Array { node, value, .. }))) => {
                    st.hdf5 = *node;
                    root(cx, st, input, value)
                }
                Some(ReplyResult::Error(e)) => failed(e, "model.weights.h5 could not be read"),
                _ if st.cut => Flow::Fail(ErrorCode::Truncated, "the file ends before the data of model.weights.h5"),
                _ => Flow::Fail(ErrorCode::Unsupported, "the data of model.weights.h5 could not be read"),
            }
        }
        Phase::Hdf5 => match reply(input, R_CARRIER) {
            None => Flow::Wait(vec![PReq::Child { id: R_CARRIER, parser: "hdf5", fixed: PFixed::Empty, init: PV::Null, span, required: true, want_value: true, kind: Some("array") }]),
            Some(ReplyResult::Child { node, value: Some(value), .. }) => {
                st.hdf5 = *node;
                root(cx, st, input, value)
            }
            Some(ReplyResult::Error(e)) => failed(e, "not an HDF5 file"),
            _ => Flow::Fail(ErrorCode::Internal, "unexpected reply"),
        },
        Phase::Configs => {
            for (i, c) in st.configs.iter().enumerate() {
                let data = match (c.span, reply(input, R_DERIVE + i as u64)) {
                    (Some(s), _) => Some(s),
                    (None, Some(ReplyResult::Source(source))) => Some(Span { source: *source, offset: 0, length: c.length }),
                    _ => None,
                };
                let node = cx.ops.len() as u64;
                let value = PV::map(vec![("name", PV::Str(CONFIGS[c.which as usize]))]);
                cx.ops.push(POp::Add { local: node, parent: NodeTarget::SelfNode, kind: "config", span: data, value });
                match data {
                    Some(span) => cx.ops.push(POp::Thunk { local: node + 1, parent: NodeTarget::Local(node), parser: "json".into(), fixed: PFixed::Empty, init: json_init(), span, required: false, kind: Some("object") }),
                    None => cx.ops.push(POp::Error { node: NodeTarget::Local(node), code: ErrorCode::Unsupported, message: "its pieces could not be put together" }),
                }
            }
            st.phase = Phase::Objects;
            Flow::Again
        }
        Phase::Objects => {
            let list = match items(st, reply(input, R_PAGE)) {
                Err(f) => return f,
                Ok(None) => return page(st, st.hdf5, vec![], R_PAGE),
                Ok(Some(l)) => l,
            };
            for (index, item) in (st.from..).zip(list) {
                // The first item is the list of links.
                let DerefItem::Scalar(v) = item else { continue };
                let Some(name) = field(v, "name").and_then(text) else { continue };
                let dataset = field(v, "layout").is_some();
                st.objects.insert(name.to_vec(), Object { index, dataset });
                if !dataset {
                    st.group(name, v);
                }
            }
            st.from += list.len() as u64;
            if list.len() as u64 == st.page {
                return page(st, st.hdf5, vec![], R_PAGE);
            }
            (st.from, st.page) = (0, PAGE);
            st.phase = Phase::Links;
            Flow::Again
        }
        Phase::Links => {
            let list = match items(st, reply(input, R_LINKS)) {
                Err(f) => return f,
                Ok(None) => return page(st, st.hdf5, vec![PStep::Index(0)], R_LINKS),
                Ok(Some(l)) => l,
            };
            for item in list {
                let DerefItem::Scalar(v) = item else { continue };
                let (Some(name), Some(to)) = (field(v, "name").and_then(text), field(v, "target").and_then(text)) else { continue };
                if field(v, "file").is_none() {
                    let base = if to.starts_with(b"/") { b"" } else { parent(name).0 };
                    st.links.insert(name.to_vec(), join(base, to));
                }
            }
            st.from += list.len() as u64;
            if list.len() as u64 == st.page {
                return page(st, st.hdf5, vec![PStep::Index(0)], R_LINKS);
            }
            st.plan();
            (st.from, st.page) = (0, PAGE);
            st.phase = Phase::Tensors;
            Flow::Again
        }
        Phase::Tensors => tensors(cx, st, input),
    }
}

/// The value of the HDF5 file's root: what is known of the model as a whole.
fn root(cx: &mut Cx, st: &mut St, input: &Input, value: &Value) -> Flow {
    st.cut |= field(value, "truncated").is_some();
    st.legacy = !attribute(value, "keras_version").is_empty();
    for (i, key) in ["keras_version", "backend"].into_iter().enumerate() {
        if st.info[i].is_none() {
            st.info[i] = one(value, key);
        }
    }
    st.group(b"", value);
    let mut requests = Vec::new();
    for (which, name) in CONFIGS.iter().enumerate() {
        let parts: Option<Vec<Part>> = attribute(value, name)
            .into_iter()
            .map(|v| match v {
                Value::Span { source, offset, length } => Some(Part::Span(Span { source: *source, offset: *offset, length: *length })),
                v => text(v).map(|t| Part::Text(t.to_vec())),
            })
            .collect();
        let Some(parts) = parts.filter(|p| !p.is_empty()) else { continue };
        let length = parts.iter().map(Part::length).sum();
        let span = if let [Part::Span(s)] = &parts[..] { Some(*s) } else { None };
        if span.is_none() {
            let source = parts.iter().find_map(|p| if let Part::Span(s) = p { Some(s.source) } else { None });
            let whole = Span { source: source.unwrap_or(input.span.source), ..input.span };
            requests.push(PReq::Derive { id: R_DERIVE + st.configs.len() as u64, codec: "keras", params: codec::params(cx.pool, name, &parts), inputs: vec![whole] });
        }
        st.configs.push(Config { which: which as u64, span, length });
    }
    st.phase = Phase::Configs;
    if requests.is_empty() { Flow::Again } else { Flow::Wait(requests) }
}

fn tensors(cx: &mut Cx, st: &mut St, input: &Input) -> Flow {
    let span = input.span;
    let from = st.from as usize;
    let batch = &st.tensors[from.min(st.tensors.len())..(from + BATCH).min(st.tensors.len())];
    let ask = |(i, t): (usize, &Tensor)| PReq::Deref { id: R_TENSOR + i as u64, node: st.hdf5, path: vec![PStep::Index(t.index)], op: DerefOp::Value, load: false };
    let requests: Vec<PReq> = batch.iter().enumerate().filter(|(_, t)| t.index != NONE).map(ask).collect();
    if !requests.is_empty() && input.replies.is_empty() {
        return Flow::Wait(requests);
    }
    for (i, t) in batch.iter().enumerate() {
        let object = match reply(input, R_TENSOR + i as u64) {
            Some(ReplyResult::Deref(DerefResult::Item(DerefItem::Scalar(v)))) => Some(v),
            _ => None,
        };
        let dataset = object.filter(|v| field(v, "layout").is_some());
        if dataset.is_none() && st.cut {
            // Its header is not in the file, so neither are those of the ones after it.
            return end(cx, st, span);
        }
        let mut v = vec![("name", cx.pool.text(&t.name))];
        v.extend(object.and_then(|v| field(v, "name")).map(|p| ("path", copy(cx.pool, p))));
        v.extend(t.layer.as_ref().map(|l| ("layer", cx.pool.text(l))));
        v.push(("role", PV::Str(["weight", "optimizer", "metric"][t.role as usize])));
        let mut error = None;
        let mut data = None;
        match dataset {
            Some(d) => {
                // What HDF5 has no type for is two bytes and an attribute.
                let two = field(d, "itemsize") == Some(&Value::Int(2));
                if two && one(d, "dtype").as_deref() == Some(b"bfloat16") {
                    v.push(("dtype", PV::Str("BF16")));
                } else {
                    v.extend(field(d, "dtype").map(|x| ("dtype", copy(cx.pool, x))));
                    v.extend(field(d, "type").map(|x| ("type", copy(cx.pool, x))));
                }
                for key in ["itemsize", "shape", "nbytes", "byte_order"] {
                    v.extend(field(d, key).map(|x| (key, copy(cx.pool, x))));
                }
                if let Some(Value::Span { source, offset, length }) = field(d, "data") {
                    if *source == span.source && offset.saturating_add(*length) > span.offset.saturating_add(span.length) {
                        error = Some((ErrorCode::Truncated, "the data is not all inside the file"));
                    }
                    data = Some(Span { source: *source, offset: *offset, length: *length });
                } else if field(d, "nbytes") != Some(&Value::Int(0)) {
                    error = Some((ErrorCode::Unsupported, "the data could not be found: see the dataset"));
                }
            }
            None if object.is_some() => error = Some((ErrorCode::Malformed, "this is not a dataset, or one that could not be read")),
            None => error = Some((ErrorCode::Malformed, "the file has no dataset for this name")),
        }
        let local = cx.ops.len() as u64;
        cx.ops.push(POp::Add { local, parent: NodeTarget::SelfNode, kind: "tensor", span: data, value: PV::map(v) });
        if let Some((code, message)) = error {
            cx.ops.push(POp::Error { node: NodeTarget::Local(local), code, message });
        }
        st.from += 1;
    }
    if st.from as usize >= st.tensors.len() { end(cx, st, span) } else { Flow::Again }
}

fn end(cx: &mut Cx, st: &St, span: Span) -> Flow {
    if st.entry.is_none() && !st.npz && !st.legacy && !st.cut {
        let value = PV::map(vec![("name", PV::Str("config.json")), ("config", PV::Str("config.json")), ("offset", PV::int(0))]);
        cx.ops.push(POp::Add { local: cx.ops.len() as u64, parent: NodeTarget::SelfNode, kind: "config", span: None, value });
    }
    let layout = match (st.entry, st.legacy) {
        _ if st.npz => "keras",
        (Some(_), _) => "keras",
        (None, true) => "legacy",
        (None, false) => "weights",
    };
    let mut v = vec![("layout", PV::Str(layout))];
    for (key, info) in ["keras_version", "backend", "date_saved"].into_iter().zip(&st.info) {
        v.extend(info.as_ref().map(|t| (key, cx.pool.text(t))));
    }
    v.push(("tensor_count", PV::int(st.from)));
    cx.ops.push(POp::Set { node: NodeTarget::SelfNode, path: vec![], value: PV::map(v) });
    if st.cut {
        return Flow::Fail(ErrorCode::Truncated, "the file is cut: what is in it was read");
    }
    Flow::Done(span.length)
}

#[derive(Default)]
pub struct Keras {
    live: Live<St>,
    /// Set for the codec.
    parts: Option<Vec<Part>>,
    pool: Pool,
}

impl Plugin for Keras {
    fn manifest() -> Manifest<'static> {
        Manifest {
            id: "keras",
            version: "0.1.0",
            kind: Kind::Native,
            abi_version: 1,
            architecture: None,
            roles: vec![Role::Parser, Role::Codec],
            identification: Identification {
                extensions: vec![".keras", ".weights.json"],
                magic: vec![(0, ZIP), (0, HDF5)],
                rank: Rank::Structure,
                supersedes: vec!["zip", "hdf5", "json"],
                load_policy: LoadPolicy::Full,
                claims: vec![
                    Claim { anchor: "*.weights.json", members: vec![("file", "*.weights.h5")], required: vec![], parts: None, tree: None },
                    // A model that was saved as a folder.
                    Claim { anchor: "*.weights.h5", members: vec![("config", "config.json")], required: vec![], parts: None, tree: None },
                ],
                container: None,
            },
            profiles: vec![],
            unipath_drivers: vec!["ns+keras"],
            value_layout_cddl: None,
            runtime_requirements: vec![],
            inputs: 1,
            takes: vec![],
        }
    }

    fn new() -> Self {
        Keras::default()
    }

    fn fixed(&mut self, value: &Value<'_>) -> Result<(), StepError<'static>> {
        self.parts = codec::parts(value);
        if self.parts.is_none() && *value != Value::Null {
            return Err(StepError { code: ErrorCode::Unsupported, message: "keras takes no such fixed state" });
        }
        Ok(())
    }

    /// The three members of the archive, or names near the beginning of the file that Keras writes there.
    fn probe(&mut self, name: &str, input: &Input) -> Probe {
        let span = input.span;
        let range = |offset, length| Range { source: span.source, offset, length };
        let window = |id| input.windows.iter().find(|w| w.request == id);
        if let Some(w) = window(P_DIR) {
            let names = zip::names(w.data);
            return Probe::Is([METADATA, b"config.json"].iter().all(|n| names.contains(n)) && [WEIGHTS, PICKLED].iter().any(|n| names.contains(n)));
        }
        let Some(head) = window(P_HEAD).map(|w| w.data) else {
            let want = zip::TAIL.min(span.length);
            return Probe::Read(vec![(P_HEAD, range(span.offset, PROBE.min(span.length))), (P_TAIL, range(span.offset + span.length - want, want))]);
        };
        let has = |what: &[u8]| head.windows(what.len()).any(|w| w == what);
        if head.starts_with(HDF5) {
            let legacy = has(b"keras_version") && (has(b"model_weights") || has(b"layer_names"));
            return Probe::Is(legacy || has(b"vars\0") && has(b"layers\0"));
        }
        if !head.starts_with(ZIP) {
            let object = head.iter().find(|b| !b" \t\r\n".contains(b)) == Some(&b'{');
            return Probe::Is(object && name.ends_with(".weights.json") && has(b"\"weight_map\""));
        }
        let Some(w) = window(P_TAIL) else {
            return Probe::Is(false);
        };
        match zip::directory(w.data, w.range.offset) {
            Some((at, _)) if at < span.offset => Probe::Is(false),
            Some((at, size)) => Probe::Read(vec![(P_DIR, range(at, size.min(PROBE)))]),
            // A cut archive: Keras writes this member first.
            None => Probe::Is(name.ends_with(".keras") && head.get(30..).is_some_and(|n| n.starts_with(METADATA))),
        }
    }

    fn step<'a>(&'a mut self, input: &'a Input<'a>) -> Output<'a> {
        if let Some(p) = &self.parts {
            return codec::step(p, input, &mut self.pool);
        }
        self.live.step(input, |cx, st| advance(cx, st, input))
    }
}

export_plugin!(pparse_plugin_v1_keras, Keras);
