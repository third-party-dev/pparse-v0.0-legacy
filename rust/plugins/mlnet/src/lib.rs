//! The parser for the streams of ML.NET's model files (ZIP archives that `zip` reads): `Model.key` (a header of 256 bytes, the
//! component's body, a table of UTF-16 strings, the name of the assembly, `LEDOM\0LM`), the side streams `OnnxModel` and `TFModel` (an i32
//! length and the model), and the binary data views (`.idv`, `Schema`). Format notes: `packages/thirdparty_pparse/docs/formats/FORMAT-mlnet.md`;
//! the layouts are those of ML.NET e33e0ef.
//!
//! A `Model.key` is `{format: "model", header: {...}, assembly}` with the children `header`, `reserved`, `strings` (a `string` for each),
//! `body` and `tail`. The `body` is `{loader, version}` and what the component's known layout gives (see [`body`]), with its numbers as
//! `tensor` `{name, dtype, shape}` children, a tree ensemble's trees as `tree` children with theirs, and the bytes that no known layout
//! covers as an `opaque` child. A data view is `{format: "idv", header, metadata}` with `header`, `reserved`, a `column` for each (with its
//! `lookup` of `block`s and its `metadata` items, each with its values as a child that this plugin reads (see [`values`])) and `tail`. A side stream is `{format: "embedded", name}` whose
//! `model` child `protobuf` opens as ONNX or a GraphDef.
#![cfg_attr(target_arch = "wasm32", no_std)]
#![deny(unsafe_code)]

extern crate alloc;

use alloc::vec;
use alloc::vec::Vec;

use pparse_sdk::cbor::Value;
use pparse_sdk::live::State;
use pparse_sdk::msg::*;
use pparse_sdk::pool::*;
use pparse_sdk::walk::*;
use pparse_sdk::{Plugin, Probe, export_plugin};

mod parts;
mod values;
use parts::*;

const MODEL: &[u8] = b"ML\0MODEL";
const MODEL_TAIL: &[u8] = b"LEDOM\0LM";
const IDV: &[u8] = b"CML\0DVB\0";
const IDV_TAIL: &[u8] = b"\0BVD\0LMC";
const HEADER: u64 = 256;
const IDV_LAST: u64 = 0x0001_0001_0001_0006;

const START: u64 = 0;
const STRINGS: u64 = 1;
const BODY: u64 = 2;
const TREES: u64 = 3;
const TAIL: u64 = 4;
const COLUMNS: u64 = 5;
const IDV_END: u64 = 6;
const DONE: u64 = 7;

#[derive(Default, Clone)]
pub struct St {
    stage: u64,
    /// Where the next record is.
    at: u64,
    count: u64,
    index: u64,
    /// Ordinals of the root's children that later steps add to.
    strings: u64,
    body: u64,
    /// Of a tree ensemble: the trees have categorical splits.
    categorical: u64,
    /// After the stream.
    end: u64,
}

impl State for St {
    fn decode(v: &Value, _: Span) -> Option<St> {
        if *v == Value::Null {
            return Some(St::default());
        }
        let mut r = StateReader::new(v, "v")?;
        let mut st = St::default();
        for f in [&mut st.stage, &mut st.at, &mut st.count, &mut st.index, &mut st.strings, &mut st.body, &mut st.categorical, &mut st.end] {
            *f = r.u64()?;
        }
        Some(st)
    }
    fn encode(&self, _: &mut Pool) -> PV {
        let mut v = vec![PV::Str("v")];
        v.extend([self.stage, self.at, self.count, self.index, self.strings, self.body, self.categorical, self.end].map(PV::int));
        PV::List(v)
    }
}

fn le(b: &[u8]) -> u64 {
    b.iter().rev().fold(0, |n, c| n << 8 | u64::from(*c))
}

/// The header of a `Model.key`, as read from the file at each step.
pub struct Header {
    pub written: u64,
    pub readable: u64,
    pub model: u64,
    pub size: u64,
    pub table: u64,
    pub table_size: u64,
    pub chars: u64,
    pub chars_size: u64,
    pub model_written: u64,
    pub model_readable: u64,
    pub loader: Vec<u8>,
    pub alternate: Vec<u8>,
    pub signature: Vec<u8>,
    pub tail: u64,
    pub limit: u64,
    pub assembly: u64,
    pub assembly_size: u64,
}

fn trimmed(b: &[u8]) -> Vec<u8> {
    b[..b.iter().rposition(|c| *c != 0).map_or(0, |i| i + 1)].to_vec()
}

impl Header {
    fn read(f: &File) -> Result<Header, Stop> {
        let b = f.get(0, HEADER)?;
        let q = |at: usize| le(&b[at..at + 8]) as i64;
        let neg = [16, 24, 32, 40, 48, 56, 128, 136, 144].iter().any(|at| q(*at) < 0);
        if &b[..8] != MODEL || neg {
            return bad("the header is not that of a model");
        }
        let h = Header {
            written: le(&b[8..12]),
            readable: le(&b[12..16]),
            model: q(16) as u64,
            size: q(24) as u64,
            table: q(32) as u64,
            table_size: q(40) as u64,
            chars: q(48) as u64,
            chars_size: q(56) as u64,
            signature: b[64..72].to_vec(),
            model_written: le(&b[72..76]),
            model_readable: le(&b[76..80]),
            loader: trimmed(&b[80..104]),
            alternate: trimmed(&b[104..128]),
            tail: q(128) as u64,
            limit: q(136) as u64,
            assembly: q(144) as u64,
            assembly_size: le(&b[152..156]),
        };
        let v2 = h.written >= 0x10002;
        Ok(Header { assembly: if v2 { h.assembly } else { 0 }, assembly_size: if v2 { h.assembly_size } else { 0 }, ..h })
    }

    /// The checks of the header that ML.NET makes, and that its parts follow each other to the tail.
    fn check(&self, raw_assembly: u64) -> Result<(), Stop> {
        if self.written < 0x10001
            || !(0x10001..=self.written.min(0x10002)).contains(&self.readable)
            || self.model != HEADER
            || self.model_readable > self.model_written
            || self.tail < self.model + self.size
            || self.limit != self.tail + 8
        {
            return bad("the header is not that of a model");
        }
        let mut at = self.model + self.size;
        if self.table != 0 {
            if self.table != at || self.table_size == 0 || self.table_size > MAX_RECORDS * 8 || self.table_size % 8 != 0 || self.chars != self.table + self.table_size || self.chars_size % 2 != 0 {
                return bad("the table of strings is not where the header says");
            }
            at = self.chars + self.chars_size;
        } else if self.table_size != 0 || self.chars != 0 || self.chars_size != 0 {
            return bad("the header gives a place to a table of strings that it does not have");
        }
        if self.written >= 0x10002 && raw_assembly != 0 {
            if self.assembly != at || self.assembly_size % 2 != 0 || self.assembly_size > MAX_TEXT {
                return bad("the name of the assembly is not where the header says");
            }
            at += self.assembly_size;
        } else if self.written >= 0x10002 && self.assembly_size != 0 {
            return bad("the header gives a length to a name of the assembly that it does not have");
        }
        if at != self.tail {
            return bad("the parts of the model do not reach its tail");
        }
        Ok(())
    }

    /// String `i` of the table.
    pub fn string(&self, f: &File, i: u64) -> Result<Vec<u8>, Stop> {
        if i >= self.table_size / 8 {
            return bad("a name is not in the table of strings");
        }
        let end = f.u64(self.table + 8 * i)?;
        let start = if i == 0 { 0 } else { f.u64(self.table + 8 * (i - 1))? };
        Ok(utf16(f.get(self.chars + start, end - start)?))
    }
}

/// UTF-16LE as UTF-8, with U+FFFD for what is not a character.
pub fn utf16(b: &[u8]) -> Vec<u8> {
    let units = b.chunks_exact(2).map(|c| u16::from_le_bytes([c[0], c[1]]));
    let mut out = Vec::with_capacity(b.len());
    for c in core::char::decode_utf16(units) {
        let mut buf = [0u8; 4];
        out.extend_from_slice(c.unwrap_or('\u{fffd}').encode_utf8(&mut buf).as_bytes());
    }
    out
}

fn hex(b: &[u8]) -> Vec<u8> {
    b.iter().flat_map(|c| [b"0123456789abcdef"[usize::from(c >> 4)], b"0123456789abcdef"[usize::from(c & 15)]]).collect()
}

impl St {
    fn start(&mut self, f: &File, out: &mut Out) -> Result<(), Stop> {
        let head = f.up_to(0, 8)?;
        if head.starts_with(MODEL) {
            return self.model(f, out);
        }
        if head.starts_with(IDV) {
            return self.idv(f, out);
        }
        if (head.len() as u64) < 8 && !head.is_empty() && (MODEL.starts_with(head) || IDV.starts_with(head)) {
            return Err(Stop::Miss(pparse_sdk::reads::Miss::Cut));
        }
        // What the probe took for a side stream by its name: the step has no name, so the model's first field tells ONNX from GraphDef.
        self.embedded(f, out)
    }

    fn model(&mut self, f: &File, out: &mut Out) -> Result<(), Stop> {
        let h = Header::read(f)?;
        let raw_assembly = le(f.get(144, 8)?);
        h.check(raw_assembly)?;
        let end = if h.written >= 0x10002 { 156 } else { 144 };
        let reserved = f.get(end, HEADER - end)?.iter().any(|c| *c != 0);
        let mut header = vec![
            ("written", PV::int(h.written)),
            ("readable", PV::int(h.readable)),
            ("signature", out.text(&hex(&h.signature))),
            ("model_written", PV::int(h.model_written)),
            ("model_readable", PV::int(h.model_readable)),
            ("loader", out.text(&h.loader)),
            ("alternate_loader", out.text(&h.alternate)),
        ];
        for (k, n) in [("model_offset", h.model), ("model_size", h.size), ("table_offset", h.table), ("table_size", h.table_size), ("chars_offset", h.chars), ("chars_size", h.chars_size), ("assembly_offset", h.assembly), ("assembly_size", h.assembly_size), ("tail_offset", h.tail), ("limit", h.limit)] {
            header.push((k, PV::int(n)));
        }
        let mut v = vec![("format", PV::Str("model")), ("header", PV::map(header))];
        if h.assembly != 0 {
            let name = utf16(f.get(h.assembly, h.assembly_size)?);
            v.push(("assembly", out.text(&name)));
        }
        f.has(h.model, h.limit - h.model)?;
        out.root(PV::map(v));
        out.add(NodeTarget::SelfNode, "header", Some((0, end)), PV::map(vec![]));
        out.add(NodeTarget::SelfNode, "reserved", Some((end, HEADER - end)), PV::map(vec![("kind", PV::Str(if reserved { "opaque" } else { "padding" }))]));
        let mut next = 2;
        if h.table != 0 {
            let count = h.table_size / 8;
            out.add(NodeTarget::SelfNode, "strings", Some((h.table, h.table_size + h.chars_size)), PV::map(vec![("count", PV::int(count))]));
            self.strings = next;
            next += 1;
            self.count = count;
        }
        self.body = next;
        self.end = h.limit;
        self.stage = STRINGS;
        Ok(())
    }

    fn string(&mut self, f: &File, out: &mut Out) -> Result<(), Stop> {
        let h = Header::read(f)?;
        if self.index == self.count {
            self.stage = BODY;
            self.at = h.model;
            return Ok(());
        }
        let start = self.at;
        let end = f.u64(h.table + 8 * self.index)?;
        if !(start..=h.chars_size).contains(&end) || end % 2 != 0 || end - start > MAX_TEXT || self.index + 1 == self.count && end != h.chars_size {
            return bad("a string ends before it begins or after the table");
        }
        let text = utf16(f.get(h.chars + start, end - start)?);
        let parent = out.child(NodeTarget::SelfNode, self.strings);
        let v = PV::map(vec![("index", PV::int(self.index)), ("text", out.text(&text))]);
        out.add(parent, "string", Some((h.chars + start, end - start)), v);
        self.at = end;
        self.index += 1;
        Ok(())
    }

    fn body(&mut self, f: &File, out: &mut Out) -> Result<(), Stop> {
        let h = Header::read(f)?;
        let mut r = R { f, at: h.model, end: h.model + h.size };
        let node = out.add(NodeTarget::SelfNode, "body", Some((h.model, h.size)), PV::Null);
        let found = body(&h, &mut r, out, node)?;
        match found {
            Body::Done(v) => {
                set(out, node, &h, v);
                opaque(out, node, &r, "the bytes after what the component's layout says");
                self.stage = TAIL;
            }
            Body::Unknown => {
                set(out, node, &h, Vec::new());
                opaque(out, node, &r, "the component, or its version, is not one whose layout is known");
                self.stage = TAIL;
            }
            Body::Trees { count, categorical, v } => {
                set(out, node, &h, v);
                self.count = count;
                self.index = 0;
                self.categorical = u64::from(categorical);
                self.stage = TREES;
            }
        }
        self.at = r.at;
        Ok(())
    }

    fn tree(&mut self, f: &File, out: &mut Out) -> Result<(), Stop> {
        let h = Header::read(f)?;
        let mut r = R { f, at: self.at, end: h.model + h.size };
        let body = out.child(NodeTarget::SelfNode, self.body);
        if self.index == self.count {
            ensemble(&h, &mut r, out, body)?;
            opaque(out, body, &r, "the bytes after what the component's layout says");
            self.stage = TAIL;
        } else if !tree(&mut r, out, body, self.index, self.categorical != 0)? {
            opaque(out, body, &r, "a tree of a kind that is not known, and what follows it");
            self.stage = TAIL;
        } else {
            self.index += 1;
        }
        self.at = r.at;
        Ok(())
    }

    fn tail(&mut self, f: &File, out: &mut Out) -> Result<(), Stop> {
        let h = Header::read(f)?;
        if f.get(h.tail, 8)? != MODEL_TAIL {
            return bad("the model does not end as one");
        }
        out.add(NodeTarget::SelfNode, "tail", Some((h.tail, 8)), PV::map(vec![]));
        self.stage = DONE;
        Ok(())
    }

    fn embedded(&mut self, f: &File, out: &mut Out) -> Result<(), Stop> {
        let length = f.u32(0)? as u32 as i32;
        if length <= 0 {
            return bad("it does not begin as an ML.NET stream");
        }
        let length = length as u64;
        f.has(4, length)?;
        if length + 4 < f.end() {
            return bad("the embedded model is shorter than its stream");
        }
        let model = match f.get(4, 1)?[0] {
            0x08 => ("model.onnx", "onnx"),
            0x0a => ("model.GraphDef.pb", "tf-graph"),
            _ => return unsupported("the embedded model is neither ONNX nor a GraphDef"),
        };
        out.root(PV::map(vec![("format", PV::Str("embedded")), ("name", PV::Str(model.0))]));
        let node = out.add(NodeTarget::SelfNode, "model", Some((4, length)), PV::map(vec![]));
        out.open(node, "protobuf", model.1, (4, length));
        self.end = 4 + length;
        self.stage = DONE;
        Ok(())
    }

    fn idv(&mut self, f: &File, out: &mut Out) -> Result<(), Stop> {
        let b = f.get(0, HEADER)?;
        let q = |at: usize| le(&b[at..at + 8]) as i64;
        let (version, compatible, toc, tail, rows, columns) = (le(&b[8..16]), le(&b[16..24]), q(24), q(32), q(40), le(&b[48..52]) as u32 as i32);
        if !(0x0001_0001_0001_0004..=version).contains(&compatible) || !(HEADER as i64 <= toc && toc <= tail) || rows < 0 || columns < 0 || columns as i64 > (MAX_RECORDS as i64).min((tail - toc) / 21) {
            return bad("the header is not that of a data view");
        }
        let (toc, tail, rows, columns) = (toc as u64, tail as u64, rows as u64, columns as u64);
        let reserved = b[52..].iter().any(|c| *c != 0);
        let header = PV::map(vec![("version", PV::int(version)), ("compatible", PV::int(compatible)), ("toc", PV::int(toc)), ("tail", PV::int(tail)), ("rows", PV::int(rows)), ("count", PV::int(columns))]);
        let (v1, v2) = (version_text(version), version_text(compatible));
        let metadata = PV::map(vec![("version", out.text(&v1)), ("compatible_version", out.text(&v2))]);
        f.has(toc, tail + 8 - toc)?;
        out.root(PV::map(vec![("format", PV::Str("idv")), ("header", header), ("metadata", metadata)]));
        out.add(NodeTarget::SelfNode, "header", Some((0, 52)), PV::map(vec![]));
        out.add(NodeTarget::SelfNode, "reserved", Some((52, HEADER - 52)), PV::map(vec![("kind", PV::Str(if reserved { "opaque" } else { "padding" }))]));
        self.at = toc;
        self.count = if version > IDV_LAST { 0 } else { columns };
        self.end = tail + 8;
        self.stage = COLUMNS;
        Ok(())
    }

    fn column(&mut self, f: &File, out: &mut Out) -> Result<(), Stop> {
        let b = f.get(0, HEADER)?;
        let (toc, tail, rows) = (le(&b[24..32]), le(&b[32..40]), le(&b[40..48]));
        if self.index == self.count {
            self.stage = IDV_END;
            return Ok(());
        }
        let mut r = R { f, at: self.at, end: tail };
        column(&mut r, out, toc, tail, rows)?;
        self.at = r.at;
        self.index += 1;
        Ok(())
    }

    fn idv_end(&mut self, f: &File, out: &mut Out) -> Result<(), Stop> {
        let tail = self.end - 8;
        if f.get(tail, 8)? != IDV_TAIL {
            return bad("the data view does not end as one");
        }
        out.add(NodeTarget::SelfNode, "tail", Some((tail, 8)), PV::map(vec![]));
        self.stage = DONE;
        Ok(())
    }
}

fn version_text(v: u64) -> Vec<u8> {
    let mut out = Vec::new();
    for (i, shift) in [48, 32, 16, 0].iter().enumerate() {
        if i > 0 {
            out.push(b'.');
        }
        out.extend(digits(v >> shift & 0xffff));
    }
    out
}

/// A side stream of ML.NET, by its name.
fn is_embedded(name: &str) -> bool {
    let last = name.rsplit(['/', '\\']).next().unwrap_or(name);
    last == "OnnxModel" || last == "TFModel"
}

/// The body's value: the loader, its version and what the component gives.
fn set(out: &mut Out, node: NodeTarget, h: &Header, more: Vec<(&'static str, PV)>) {
    let mut v = vec![("loader", out.text(&h.loader)), ("version", PV::int(h.model_written))];
    v.extend(more);
    out.cx.ops.push(POp::Set { node, path: Vec::new(), value: PV::map(v) });
}

/// What is left of a part, as bytes that no layout reads.
fn opaque(out: &mut Out, node: NodeTarget, r: &R, why: &'static str) {
    if r.at < r.end {
        out.add(node, "opaque", Some((r.at, r.end - r.at)), PV::map(vec![("reason", PV::Str(why))]));
    }
}

impl Walk for St {
    const CUT: &'static str = "the file ends before what the stream says";

    fn next(&mut self, f: &File, out: &mut Out) -> Result<bool, Stop> {
        let saved = self.clone();
        let done = match self.stage {
            START => self.start(f, out),
            STRINGS => self.string(f, out),
            BODY => self.body(f, out),
            TREES => self.tree(f, out),
            TAIL => self.tail(f, out),
            COLUMNS => self.column(f, out),
            IDV_END => self.idv_end(f, out),
            _ => Ok(()),
        };
        if let Err(Stop::Miss(m)) = done {
            *self = saved;
            return Err(Stop::Miss(m));
        }
        done.map(|_| self.stage == DONE)
    }

    fn length(&self, whole: u64) -> u64 {
        if self.stage == DONE { self.end.min(whole) } else { whole }
    }
}

#[derive(Default)]
pub struct Mlnet {
    walker: Walker<St>,
    /// The values of a block or a metadata item, when the fixed state says which.
    values: pparse_sdk::live::Live<values::Values>,
    spec: Option<values::Spec>,
}

impl Plugin for Mlnet {
    fn manifest() -> Manifest<'static> {
        Manifest {
            id: "mlnet",
            version: "0.3.0",
            kind: Kind::Native,
            abi_version: 1,
            architecture: None,
            roles: vec![Role::Parser],
            identification: Identification {
                // A side stream has no magic: its name is all there is, which the probe checks.
                extensions: vec![".idv", ".mlnet", "OnnxModel", "TFModel"],
                magic: vec![(0, MODEL), (0, IDV)],
                rank: Rank::Structure,
                supersedes: vec![],
                load_policy: LoadPolicy::Full,
                claims: vec![],
                container: Some(Container { enumerates: true, random_access: false }),
            },
            profiles: vec![],
            unipath_drivers: vec!["ns+mlnet"],
            value_layout_cddl: None,
            runtime_requirements: vec![],
            inputs: 1,
            takes: vec![],
        }
    }

    fn new() -> Self {
        Mlnet::default()
    }

    fn probe(&mut self, name: &str, input: &Input) -> Probe {
        let side = is_embedded(name);
        probe_head(input, 8, |b| Probe::Is(b.starts_with(MODEL) || b.starts_with(IDV) || side && b.len() >= 5 && matches!(b[4], 0x08 | 0x0a) && (b[3] & 0x80) == 0))
    }

    /// Fixed state: null for a file, or what [`values`] says for the values of a block or a metadata item.
    fn fixed(&mut self, value: &Value<'_>) -> Result<(), StepError<'static>> {
        self.spec = values::Spec::read(value);
        Ok(())
    }

    fn step<'a>(&'a mut self, input: &'a Input<'a>) -> Output<'a> {
        match &self.spec {
            Some(spec) => self.values.step(input, |cx, st| values::step(spec, cx, st, input)),
            None => self.walker.step(input),
        }
    }
}

export_plugin!(pparse_plugin_v1_mlnet, Mlnet);
