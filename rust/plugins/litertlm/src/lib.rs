//! The parser for LiteRT-LM bundles (`.litertlm`): the models, tokenizers and metadata of a language model in one file.
//! Format notes: `packages/thirdparty_pparse/docs/formats/FORMAT-litertlm.md`.
//!
//! * The root's value is `{version: [major, minor, patch], header_end, metadata}`; `metadata` has the entries about the whole file.
//! * The `header` child `{name: "header"}` is the flatbuffer that says so, opened with the profile `litertlm-header`.
//! * Each `section` is a child `{name, type, items}` whose span is its bytes. The name is its number and type, `000-TFLiteModel.tflite`, and
//!   `items` its own entries, such as `model_type`. It is opened as what its type says: a model, a tokenizer, a message of metadata.
//! * A tokenizer that is compressed has a `data` child with the decoded text, opened too.
//!
//! The weights that a model leaves to a `TFLiteWeights` section are found by `model_type`: that is for a reader of models.
//! A section outside the file, or over another, has an error. What is between sections is fill, and in no node.
#![cfg_attr(target_arch = "wasm32", no_std)]
#![deny(unsafe_code)]

extern crate alloc;

use alloc::vec;
use alloc::vec::Vec;
use pparse_sdk::cbor::Value;
use pparse_sdk::live::{Cx, Flow, Live, State};
use pparse_sdk::msg::*;
use pparse_sdk::pool::*;
use pparse_sdk::reads::{Miss, Reads};
use pparse_sdk::{Plugin, export_plugin};

const MAGIC: &[u8] = b"LITERTLM";
/// The magic, three numbers of the version, a reserved one, and where the header ends.
const PREFIX: u64 = 32;
/// The header ends in the first block.
const BLOCK: u64 = 16 << 10;
/// Before a compressed tokenizer: its length when decoded.
const LENGTH: u64 = 8;
const MAX_TOKENIZER: u64 = 1 << 30;

/// The types of sections: what they are called, how their names end, and the profile for them.
const TYPES: [(&str, &str, Option<&str>); 14] = [
    ("NONE", ".bin", None),
    ("GenericBinaryData", ".bin", None),
    ("Deprecated", ".bin", None),
    ("TFLiteModel", ".tflite", None),
    ("SP_Tokenizer", ".sentencepiece.model", None),
    ("LlmMetadataProto", ".pb", Some("litertlm-llm")),
    ("HF_Tokenizer_Zlib", ".json.zlib", None),
    ("TFLiteWeights", ".weights", None),
    ("EmbeddingMetadataProto", ".pb", Some("litertlm-embedding")),
    ("ExecutorMetadataProto", ".pb", Some("litertlm-executor")),
    ("Text2SpeechMetadataProto", ".pb", Some("litertlm-text2speech")),
    ("Speech2TextMetadataProto", ".pb", Some("litertlm-speech2text")),
    ("Text2ImageMetadataProto", ".pb", Some("litertlm-text2image")),
    ("Any2AnyMetadataProto", ".pb", Some("litertlm-any2any")),
];
const MODEL: u64 = 3;
const SENTENCEPIECE: u64 = 4;
const COMPRESSED: u64 = 6;

const R_BYTES: u64 = 1;
const R_IDENT: u64 = 2;
const R_DERIVE: u64 = 3;
const R_DERIVED: u64 = 4;

#[derive(Default)]
struct St {
    /// The next section; before it is the header.
    next: Option<u64>,
    /// The decoded tokenizer: its source, and its length and whether it is damaged, once known.
    source: Option<u64>,
    decoded: Option<(u64, bool)>,
    reads: Reads,
}

impl State for St {
    fn decode(v: &Value, _: Span) -> Option<St> {
        if *v == Value::Null {
            return Some(St::default());
        }
        let mut r = StateReader::new(v, "l")?;
        let next = r.u64()?.checked_sub(1);
        let (source, length, damaged) = (r.u64()?.checked_sub(1), r.u64()?.checked_sub(1), r.u64()? == 1);
        Some(St { next, source, decoded: length.map(|n| (n, damaged)), reads: Reads::read(&mut r)? })
    }

    fn encode(&self, pool: &mut Pool) -> PV {
        let some = |n: Option<u64>| PV::int(n.map_or(0, |n| n + 1));
        let damaged = PV::int(self.decoded.is_some_and(|d| d.1).into());
        PV::List(vec![PV::Str("l"), some(self.next), some(self.source), some(self.decoded.map(|d| d.0)), damaged, self.reads.encode(pool)])
    }
}

/// The header's flatbuffer, which is in memory. What is outside of it is not there.
#[derive(Clone, Copy)]
struct Buffer<'a>(&'a [u8]);

impl<'a> Buffer<'a> {
    fn uint(self, at: usize, size: usize) -> Option<u64> {
        Some(self.0.get(at..at.checked_add(size)?)?.iter().rev().fold(0, |n, b| n << 8 | u64::from(*b)))
    }

    /// Where an offset leads.
    fn follow(self, at: usize) -> Option<usize> {
        at.checked_add(self.uint(at, 4)? as usize)
    }

    /// Where a field of a table is.
    fn field(self, table: usize, id: usize) -> Option<usize> {
        let vt = table.checked_add_signed(-(self.uint(table, 4)? as u32 as i32 as isize))?;
        if self.uint(vt, 2)? as usize <= 4 + 2 * id {
            return None;
        }
        match self.uint(vt.checked_add(4 + 2 * id)?, 2)? {
            0 => None,
            n => table.checked_add(n as usize),
        }
    }

    fn child(self, table: usize, id: usize) -> Option<usize> {
        self.follow(self.field(table, id)?)
    }

    fn number(self, table: usize, id: usize, size: usize) -> u64 {
        self.field(table, id).and_then(|at| self.uint(at, size)).unwrap_or(0)
    }

    fn string(self, table: usize, id: usize) -> Option<&'a [u8]> {
        let at = self.child(table, id)?;
        self.0.get(at + 4..)?.get(..self.uint(at, 4)? as usize)
    }

    /// The tables of a vector, as many as are there.
    fn tables(self, table: usize, id: usize) -> Vec<usize> {
        let Some(at) = self.child(table, id) else { return Vec::new() };
        let n = self.uint(at, 4).unwrap_or(0).min(self.0.len() as u64 / 4) as usize;
        (0..n).map_while(|i| self.follow(at + 4 + 4 * i)).collect()
    }

    /// Entries with a key and a value of some type.
    fn entries(self, pool: &mut Pool, table: usize, id: usize) -> PV {
        let mut out: Vec<(PV, PV)> = Vec::new();
        for e in self.tables(table, id) {
            let Some(key) = self.string(e, 0) else { continue };
            let kind = self.number(e, 1, 1);
            let v = self.child(e, 2);
            let int = |size: usize| v.map_or(0, |v| self.number(v, 0, size));
            // Of a signed type, and of `size` bytes.
            let signed = |size: usize| PV::Int((((int(size) << (64 - 8 * size)) as i64) >> (64 - 8 * size)).into());
            let value = match kind {
                1 => PV::int(int(1)),
                2 => signed(1),
                3 => PV::int(int(2)),
                4 => signed(2),
                5 => PV::int(int(4)),
                6 => signed(4),
                7 => PV::Float32(int(4) as u32),
                8 => PV::Bool(int(1) != 0),
                9 => v.and_then(|v| self.string(v, 0)).map_or(PV::Null, |s| pool.text(s)),
                10 => PV::int(int(8)),
                11 => signed(8),
                12 => PV::Float64(int(8)),
                _ => PV::Null,
            };
            let key = pool.text(key);
            // A key that is there again would make the map invalid.
            if !out.iter().any(|(k, _)| same(pool, k, &key)) {
                out.push((key, value));
            }
        }
        PV::Map(out)
    }
}

fn same(pool: &Pool, a: &PV, b: &PV) -> bool {
    a.build(pool) == b.build(pool)
}

struct Section {
    table: usize,
    start: u64,
    end: u64,
    kind: u64,
}

fn sections(b: Buffer) -> Vec<Section> {
    let list = b.follow(0).and_then(|root| b.child(root, 1)).map(|s| b.tables(s, 0)).unwrap_or_default();
    list.into_iter().map(|table| Section { table, start: b.number(table, 1, 8), end: b.number(table, 2, 8), kind: b.number(table, 3, 1) }).collect()
}

/// `000-TFLiteModel.tflite`
fn name(index: u64, kind: u64) -> Vec<u8> {
    let digit = |n: u64| b'0' + (n % 10) as u8;
    let mut out = Vec::new();
    if index > 999 {
        out.push(digit(index / 1000));
    }
    out.extend([digit(index / 100), digit(index / 10), digit(index), b'-']);
    match TYPES.get(kind as usize) {
        Some((name, suffix, _)) => out.extend([name.as_bytes(), suffix.as_bytes()].concat()),
        None => out.extend([b"section_type_", &[digit(kind / 100), digit(kind / 10), digit(kind)][..], b".bin"].concat()),
    }
    out
}

impl St {
    fn walk(&mut self, cx: &mut Cx, input: &Input) -> Result<Flow, Miss> {
        let span = input.span;
        let head = self.reads.near(span.offset, PREFIX, BLOCK)?;
        if !head.starts_with(&MAGIC[..head.len().min(MAGIC.len())]) {
            return Ok(Flow::Fail(ErrorCode::Unsupported, "not a LiteRT-LM file"));
        }
        if (head.len() as u64) < PREFIX {
            return Err(Miss::Cut);
        }
        let number = |at: usize, size: usize| Buffer(head).uint(at, size).unwrap_or(0);
        let (version, end) = ([number(8, 4), number(12, 4), number(16, 4)], number(24, 8));
        let about = |more: Vec<(&'static str, PV)>| {
            let mut v = vec![("version", PV::List(version.into_iter().map(PV::int).collect())), ("header_end", PV::int(end))];
            v.extend(more);
            POp::Set { node: NodeTarget::SelfNode, path: Vec::new(), value: PV::map(v) }
        };
        if version[0] != 1 {
            cx.ops.push(about(Vec::new()));
            return Ok(Flow::Fail(ErrorCode::Unsupported, "the version of the file is not 1"));
        }
        if !(PREFIX + 8..=BLOCK).contains(&end) {
            return Ok(Flow::Fail(ErrorCode::Malformed, "the header does not end where it can"));
        }
        let b = Buffer(self.reads.get(span.offset + PREFIX, end - PREFIX)?);
        let all = sections(b);
        let Some(next) = self.next else {
            let metadata = b.follow(0).and_then(|root| b.child(root, 0)).map_or(PV::Map(Vec::new()), |t| b.entries(cx.pool, t, 0));
            cx.ops.push(about(vec![("metadata", metadata)]));
            let place = Span { source: span.source, offset: span.offset + PREFIX, length: end - PREFIX };
            let local = cx.ops.len() as u64;
            cx.ops.push(POp::Add { local, parent: NodeTarget::SelfNode, kind: "header", span: Some(place), value: PV::map(vec![("name", PV::Str("header"))]) });
            let fixed = PFixed::Profile(cx.pool.add_slice(b"litertlm-header"));
            Self::open(cx, local, "flatbuffers".into(), fixed, place);
            if all.is_empty() {
                return Ok(Flow::Fail(ErrorCode::Malformed, "the header names no sections"));
            }
            self.next = Some(0);
            return Ok(Flow::Again);
        };
        let Some(s) = all.get(next as usize) else { return Ok(Flow::Done(span.length)) };
        let own = name(next, s.kind);
        let own_name = cx.pool.text(&own);
        let items = b.entries(cx.pool, s.table, 0);
        let kind = TYPES.get(s.kind as usize).map_or(PV::int(s.kind), |t| PV::Str(t.0));
        let value = PV::map(vec![("name", own_name), ("type", kind), ("items", items)]);
        let bad = if s.start < end || s.end < s.start {
            Some("the section is not a range after the header")
        } else if all[..next as usize].iter().any(|o| o.start < s.end && s.start < o.end) {
            Some("the section is over another one")
        } else {
            None
        };
        if let Some(message) = bad {
            let local = cx.ops.len() as u64;
            cx.ops.push(POp::Add { local, parent: NodeTarget::SelfNode, kind: "section", span: None, value });
            cx.ops.push(POp::Error { node: NodeTarget::Local(local), code: ErrorCode::Malformed, message });
            self.next = Some(next + 1);
            return Ok(Flow::Again);
        }
        if s.end > span.length {
            return Ok(Flow::Fail(ErrorCode::Truncated, "the file ends inside a section"));
        }
        let place = Span { source: span.source, offset: span.offset + s.start, length: s.end - s.start };
        let reply = |id: u64| input.replies.iter().find(|r| r.id == id).map(|r| &r.result);
        // What it is opened as, and where that is.
        let mut opened = None;
        let mut failure = None;
        match s.kind {
            _ if place.length == 0 => {}
            MODEL | SENTENCEPIECE => {
                if reply(R_IDENT).is_none() {
                    let name = cx.pool.file_name(&own);
                    return Ok(Flow::Wait(vec![PReq::Identify { id: R_IDENT, name, range: Range { source: place.source, offset: place.offset, length: place.length } }]));
                }
                opened = cx.pool.identified(input, R_IDENT).map(|(parser, fixed)| (parser, fixed, place));
            }
            COMPRESSED => {
                let length = if place.length > LENGTH { self.reads.uint(place.offset, LENGTH)? } else { 0 };
                if length == 0 || length > MAX_TOKENIZER {
                    failure = Some("the length before the compressed tokenizer is not valid");
                } else if let (Some(source), Some((there, damaged))) = (self.source, self.decoded) {
                    if reply(R_IDENT).is_none() && there > 0 {
                        let name = cx.pool.file_name(b"tokenizer.json");
                        return Ok(Flow::Wait(vec![PReq::Identify { id: R_IDENT, name, range: Range { source, offset: 0, length: there } }]));
                    }
                    if damaged {
                        failure = Some("the compressed tokenizer is damaged");
                    } else if there != length {
                        failure = Some("the tokenizer does not have the length that is written before it");
                    }
                } else if let Some(source) = self.source {
                    let Some(ReplyResult::Derived { length, error, .. }) = reply(R_DERIVED) else {
                        return Ok(Flow::Wait(vec![PReq::Derived { id: R_DERIVED, source }]));
                    };
                    self.decoded = Some((*length, error.is_some()));
                    return Ok(Flow::Again);
                } else {
                    match reply(R_DERIVE) {
                        None => {
                            let inputs = vec![Span { offset: place.offset + LENGTH, length: place.length - LENGTH, ..place }];
                            let params = PV::map(vec![("format", PV::Str("zlib")), ("name", PV::Str("zlib"))]);
                            return Ok(Flow::Wait(vec![PReq::Derive { id: R_DERIVE, codec: "deflate", params, inputs }]));
                        }
                        Some(ReplyResult::Source(source)) => {
                            self.source = Some(*source);
                            return Ok(Flow::Again);
                        }
                        Some(_) => failure = Some("the deflate codec is not available"),
                    }
                }
            }
            k => {
                if let Some((_, _, Some(profile))) = TYPES.get(k as usize) {
                    opened = Some(("protobuf".into(), PFixed::Profile(cx.pool.add_slice(profile.as_bytes())), place));
                }
            }
        }
        let local = cx.ops.len() as u64;
        cx.ops.push(POp::Add { local, parent: NodeTarget::SelfNode, kind: "section", span: Some(place), value });
        if let (Some(source), Some((length, _))) = (self.source.take(), self.decoded.take()) {
            let data = local + 1;
            let place = Span { source, offset: 0, length };
            cx.ops.push(POp::Add { local: data, parent: NodeTarget::Local(local), kind: "data", span: Some(place), value: PV::Null });
            if let Some((parser, fixed)) = cx.pool.identified(input, R_IDENT) {
                Self::open(cx, data, parser, fixed, place);
            }
        }
        if let Some((parser, fixed, place)) = opened {
            Self::open(cx, local, parser, fixed, place);
        }
        if let Some(message) = failure {
            cx.ops.push(POp::Error { node: NodeTarget::Local(local), code: ErrorCode::Malformed, message });
        }
        self.next = Some(next + 1);
        Ok(Flow::Again)
    }

    fn open(cx: &mut Cx, node: u64, parser: PName, fixed: PFixed, span: Span) {
        let local = cx.ops.len() as u64;
        cx.ops.push(POp::Thunk { local, parent: NodeTarget::Local(node), parser, fixed, init: PV::Null, span, required: false, kind: None });
    }
}

#[derive(Default)]
pub struct LiteRtLm {
    live: Live<St>,
}

impl Plugin for LiteRtLm {
    fn manifest() -> Manifest<'static> {
        Manifest {
            id: "litertlm",
            version: "0.1.0",
            kind: Kind::Native,
            abi_version: 1,
            architecture: None,
            roles: vec![Role::Parser],
            identification: Identification {
                extensions: vec![".litertlm"],
                magic: vec![(0, MAGIC)],
                rank: Rank::Magic,
                supersedes: vec![],
                load_policy: LoadPolicy::Full,
                claims: vec![],
                container: Some(Container { enumerates: true, random_access: true }),
            },
            profiles: vec![],
            unipath_drivers: vec!["ns+litertlm"],
            value_layout_cddl: None,
            runtime_requirements: vec![],
            inputs: 1,
            takes: vec![],
        }
    }

    fn new() -> Self {
        LiteRtLm::default()
    }

    fn step<'a>(&'a mut self, input: &'a Input<'a>) -> Output<'a> {
        self.live.step(input, |cx, st| {
            let span = input.span;
            st.reads.take(input, R_BYTES, span.offset + span.length);
            match st.walk(cx, input) {
                Ok(flow) => flow,
                Err(Miss::Need) => st.reads.ask(input, R_BYTES),
                Err(Miss::Cut) => Flow::Fail(ErrorCode::Truncated, "the file ends inside the header"),
            }
        })
    }
}

export_plugin!(pparse_plugin_v1_litertlm, LiteRtLm);
