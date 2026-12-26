//! The parser for TensorFlow's sorted tables (the table format of LevelDB): the `.index` of a checkpoint, the older
//! checkpoints that are one table, and any other such table.
//! Format notes: `packages/thirdparty_pparse/docs/formats/FORMAT-tf-table.md`.
//!
//! The root's value says which of them it is, and its children are what the table holds, in the order of the keys:
//!
//! * `{format: "bundle", shards, byte_order, producer, min_consumer}`, a checkpoint whose data is in other files. A `tensor`
//!   for each, `{name, dtype, type, shape, file, offset, length, crc32c}`: `file` is the end of the data file's name (it begins
//!   like that of the index: a claim in the manifest says so). A partitioned tensor has `slices` in place of the last four, a
//!   list of extents `[start, length]` for each dimension (`length` null: all of it), and there is a `slice` node for each,
//!   `{name, tensor, extents, dtype, type, shape, file, offset, length, crc32c}`.
//! * `{format: "slices"}`, a checkpoint that is one file. A `tensor` for each, `{name, dtype, type, shape, slices}`, and a
//!   `slice` for each of its parts, `{name, tensor, extents, dtype, type, encoding}`, whose span is the numbers: `raw`, or `varint` (protobuf's), or
//!   `proto` for a whole `TensorProto`.
//! * `{format: "table"}`: an `entry` for each key, `{name}`, whose span is the value.
//!
//! `type` is TensorFlow's number for the type. Of a string tensor, the bytes are varint lengths, their checksum, and the text.
//! Compressed blocks are decoded with the snappy codec, and spans are then in its output. The checksums of blocks up to 16 MiB
//! are checked. A block that is damaged is a `block` node with the error, and the table goes on after it.
#![cfg_attr(target_arch = "wasm32", no_std)]
#![deny(unsafe_code)]

extern crate alloc;

mod proto;

use alloc::vec;
use alloc::vec::Vec;
use proto::{Entry, Extent};
use pparse_sdk::cbor::Value;
use pparse_sdk::dtype;
use pparse_sdk::live::{Cx, Flow, Live, State};
use pparse_sdk::msg::*;
use pparse_sdk::pool::*;
use pparse_sdk::reads::{Miss, Reads};
use pparse_sdk::{Plugin, Probe, export_plugin};

const MAGIC: [u8; 8] = [0x57, 0xfb, 0x80, 0x8b, 0x24, 0x75, 0x47, 0xdb];
const FOOTER: u64 = 48;
/// After each block: how it is compressed, and the checksum.
const TRAILER: u64 = 5;
const CHECKED: u64 = 16 << 20;
/// Of an entry of a checkpoint's index.
const MAX_META: u64 = 16 << 20;
const MAX_KEY: u64 = 64 << 10;
const MAX_BLOCKS: usize = 1 << 20;
const WINDOW: u64 = 64 << 10;
/// What is kept of a block before it is read again.
const KEEP: u64 = 1 << 20;
const OPS: usize = 1024;

const R_BYTES: u64 = 1;
const R_DIGEST: u64 = 2;
const R_DERIVE: u64 = 3;

#[derive(Clone, Copy, PartialEq)]
enum Mode {
    Unknown,
    Table,
    Bundle,
    Slices,
}

/// The entries of a block: where they are, the end of them and how far they were read.
#[derive(Clone, Copy)]
struct Body {
    source: u64,
    offset: u64,
    size: u64,
    /// Where the entries end, once known.
    end: Option<u64>,
    at: u64,
}

struct St {
    /// Offset and size of the blocks still to read, the next one last. The first is the index, which gives the others.
    blocks: Option<Vec<(u64, u64)>>,
    /// The index was read.
    indexed: bool,
    /// The block's checksum was checked.
    checked: bool,
    body: Option<Body>,
    key: Vec<u8>,
    mode: Mode,
    shards: u64,
    reads: Reads,
}

impl State for St {
    fn decode(v: &Value, _: Span) -> Option<St> {
        let mut st = St { blocks: None, indexed: false, checked: false, body: None, key: Vec::new(), mode: Mode::Unknown, shards: 0, reads: Reads::default() };
        if *v == Value::Null {
            return Some(st);
        }
        let mut r = StateReader::new(v, "t")?;
        let flags = r.u64()?;
        (st.indexed, st.checked) = (flags & 1 != 0, flags & 2 != 0);
        st.mode = [Mode::Unknown, Mode::Table, Mode::Bundle, Mode::Slices].get((flags >> 4) as usize).copied()?;
        let blocks = r.chunks()?;
        if flags & 4 != 0 {
            let int = |b: &[u8]| b.iter().fold(0u64, |n, c| n << 8 | u64::from(*c));
            st.blocks = Some(blocks.chunks_exact(16).map(|c| (int(&c[..8]), int(&c[8..]))).collect());
        }
        let body = Body { source: r.u64()?, offset: r.u64()?, size: r.u64()?, end: r.u64()?.checked_sub(1), at: r.u64()? };
        st.body = (flags & 8 != 0).then_some(body);
        st.key = r.bytes()?.to_vec();
        st.shards = r.u64()?;
        st.reads = Reads::read(&mut r)?;
        Some(st)
    }

    fn encode(&self, pool: &mut Pool) -> PV {
        let flags = u64::from(self.indexed) | u64::from(self.checked) << 1 | u64::from(self.blocks.is_some()) << 2 | u64::from(self.body.is_some()) << 3 | (self.mode as u64) << 4;
        let blocks: Vec<u8> = self.blocks.iter().flatten().flat_map(|(a, b)| a.to_be_bytes().into_iter().chain(b.to_be_bytes())).collect();
        let b = self.body.unwrap_or(Body { source: 0, offset: 0, size: 0, end: None, at: 0 });
        PV::List(vec![
            PV::Str("t"),
            PV::int(flags),
            pool.chunks(&blocks),
            PV::int(b.source),
            PV::int(b.offset),
            PV::int(b.size),
            PV::int(b.end.map_or(0, |e| e + 1)),
            PV::int(b.at),
            pool.bytes(&self.key),
            PV::int(self.shards),
            self.reads.encode(pool),
        ])
    }
}

/// Why a step stops.
enum Stop {
    Miss(Miss),
    Bad(ErrorCode, &'static str),
}

impl From<Miss> for Stop {
    fn from(m: Miss) -> Stop {
        Stop::Miss(m)
    }
}

const fn bad<T>(message: &'static str) -> Result<T, Stop> {
    Err(Stop::Bad(ErrorCode::Malformed, message))
}

/// `N` varints at the start of some bytes, and how many bytes they take.
fn varints<const N: usize>(b: &[u8]) -> Option<([u64; N], usize)> {
    let (mut out, mut at) = ([0; N], 0);
    for n in &mut out {
        let pparse_protodesc::wire::Varint::Is(v, used) = pparse_protodesc::wire::varint(&b[at..]) else { return None };
        (*n, at) = (v, at + used);
    }
    Some((out, at))
}

fn footer(st: &mut St, span: Span) -> Result<(), Stop> {
    let short = || Stop::Bad(ErrorCode::Truncated, "the file does not end with the footer of a table");
    let at = span.length.checked_sub(FOOTER).ok_or_else(short)?;
    let b = st.reads.get(span.offset + at, FOOTER)?;
    if b[40..] != MAGIC {
        return Err(short());
    }
    // The meta index is for filters; TensorFlow writes an empty one.
    let Some(([_, _, offset, size], _)) = varints::<4>(&b[..40]) else { return bad("the footer is damaged") };
    st.blocks = Some(vec![block(offset, size, at).ok_or(Stop::Bad(ErrorCode::Malformed, "the footer names an index outside the file"))?]);
    Ok(())
}

/// A block that ends before `end`, with its trailer.
fn block(offset: u64, size: u64, end: u64) -> Option<(u64, u64)> {
    offset.checked_add(size)?.checked_add(TRAILER).filter(|n| *n <= end)?;
    Some((offset, size))
}

fn extents(v: &[Extent]) -> PV {
    PV::List(v.iter().map(|(start, length)| PV::List(vec![PV::int(*start), length.map_or(PV::Null, PV::int)])).collect())
}

fn dims(shape: &Option<Vec<u64>>) -> PV {
    shape.as_ref().map_or(PV::Null, |s| PV::List(s.iter().map(|d| PV::int(*d)).collect()))
}

/// The two fields of a type.
fn kind(id: u64) -> [(&'static str, PV); 2] {
    [("dtype", dtype::tensorflow(id).map_or(PV::Null, |t| PV::Str(t.0))), ("type", PV::int(id))]
}

fn elements(shape: &[u64]) -> Option<u64> {
    shape.iter().try_fold(1u64, |n, d| n.checked_mul(*d))
}

impl St {
    fn tensor(cx: &mut Cx, name: &[u8], e: &Entry, more: Vec<(&'static str, PV)>) -> u64 {
        let mut v = vec![("name", cx.pool.text(name))];
        v.extend(kind(e.dtype));
        v.push(("shape", dims(&e.shape)));
        v.extend(more);
        Self::add(cx, "tensor", None, v)
    }

    /// A slice has a name too, with the extents as TensorFlow writes them: `w 0,2:-` is all of the rows 0 and 1.
    fn named(cx: &mut Cx, name: &[u8], ext: &[Extent]) -> Vec<(&'static str, PV)> {
        fn digits(out: &mut Vec<u8>, n: u64) {
            if n > 9 {
                digits(out, n / 10);
            }
            out.push(b'0' + (n % 10) as u8);
        }
        let mut own = [name, b" "].concat();
        for (i, (start, length)) in ext.iter().enumerate() {
            if i > 0 {
                own.push(b':');
            }
            match length {
                None => own.push(b'-'),
                Some(n) => {
                    digits(&mut own, *start);
                    own.push(b',');
                    digits(&mut own, *n);
                }
            }
        }
        vec![("name", cx.pool.text(&own)), ("tensor", cx.pool.text(name)), ("extents", extents(ext))]
    }

    fn add(cx: &mut Cx, kind: &'static str, span: Option<Span>, value: Vec<(&'static str, PV)>) -> u64 {
        let local = cx.ops.len() as u64;
        cx.ops.push(POp::Add { local, parent: NodeTarget::SelfNode, kind, span, value: PV::map(value) });
        local
    }

    fn error(cx: &mut Cx, node: u64, message: &'static str) {
        cx.ops.push(POp::Error { node: NodeTarget::Local(node), code: ErrorCode::Malformed, message });
    }

    /// Where a tensor's bytes are.
    fn place(&self, cx: &mut Cx, e: &Entry) -> Vec<(&'static str, PV)> {
        let mut name = b".data-00000-of-00000".to_vec();
        for (end, mut n) in [(11, e.shard), (20, self.shards)] {
            for c in name[end - 5..end].iter_mut().rev() {
                *c = b'0' + (n % 10) as u8;
                n /= 10;
            }
        }
        vec![("file", cx.pool.text(&name)), ("offset", PV::int(e.offset)), ("length", PV::int(e.size)), ("crc32c", PV::int(e.crc))]
    }

    /// One entry of the table: its key, and where its value is.
    fn entry(&mut self, cx: &mut Cx, key: &[u8], source: u64, at: u64, length: u64) -> Result<(), Stop> {
        let read = |r: &Reads| if length > MAX_META { bad("an entry is longer than 16 MiB") } else { Ok(r.get(at, length)?.to_vec()) };
        if self.mode == Mode::Unknown {
            self.mode = Mode::Table;
            let mut value = vec![("format", PV::Str("table"))];
            if key.is_empty() && length <= MAX_META {
                let data = match read(&self.reads) {
                    Ok(d) => d,
                    Err(e) => {
                        self.mode = Mode::Unknown;
                        return Err(e);
                    }
                };
                if let Some(h) = proto::header(&data) {
                    (self.mode, self.shards) = (Mode::Bundle, h.shards);
                    let order = PV::Str(if h.big_endian { "big" } else { "little" });
                    value = vec![("format", PV::Str("bundle")), ("shards", PV::int(h.shards)), ("byte_order", order), ("producer", PV::int(h.producer)), ("min_consumer", PV::int(h.min_consumer))];
                } else if let Some(tensors) = proto::meta(&data) {
                    self.mode = Mode::Slices;
                    value = vec![("format", PV::Str("slices"))];
                    for (name, e) in tensors {
                        let slices = PV::List(e.slices.iter().map(|s| extents(s)).collect());
                        Self::tensor(cx, &name, &e, vec![("slices", slices)]);
                    }
                }
            }
            cx.ops.push(POp::Set { node: NodeTarget::SelfNode, path: Vec::new(), value: PV::map(value) });
            if self.mode != Mode::Table {
                return Ok(());
            }
        }
        let span = Some(Span { source, offset: at, length });
        if self.mode == Mode::Slices
            && let Some((name, ext)) = proto::slice_key(key)
        {
            let n = if length == 0 { None } else { proto::numbers(&self.reads, at, at + length)? };
            let mut v = Self::named(cx, &name, &ext);
            let Some(n) = n else {
                let local = Self::add(cx, "slice", span, v);
                Self::error(cx, local, "the numbers of the slice were not found");
                return Ok(());
            };
            v.extend(kind(n.dtype));
            v.push(("encoding", PV::Str(n.encoding)));
            Self::add(cx, "slice", Some(Span { source, offset: n.at, length: n.length }), v);
            return Ok(());
        }
        if self.mode == Mode::Bundle && !key.is_empty() {
            let data = read(&self.reads)?;
            let slice = if key[0] == 0 { proto::slice_key(key) } else { None };
            if let Some(e) = proto::entry(&data).filter(|_| key[0] != 0 || slice.is_some()) {
                let sliced = !e.slices.is_empty();
                let place = if sliced { vec![("slices", PV::List(e.slices.iter().map(|s| extents(s)).collect()))] } else { self.place(cx, &e) };
                let local = match slice {
                    None => Self::tensor(cx, key, &e, place),
                    Some((name, ext)) => {
                        let mut v = Self::named(cx, &name, &ext);
                        v.extend(kind(e.dtype));
                        v.push(("shape", dims(&e.shape)));
                        v.extend(place);
                        Self::add(cx, "slice", None, v)
                    }
                };
                let bits = dtype::tensorflow(e.dtype).map_or(0, |t| t.1);
                if !sliced && e.shard >= self.shards {
                    Self::error(cx, local, "the data is in a file that the checkpoint does not have");
                } else if !sliced && bits != 0 && e.shape.as_deref().is_none_or(|s| elements(s).and_then(|n| n.checked_mul(bits / 8)) != Some(e.size)) {
                    Self::error(cx, local, "the length of the data does not fit the shape and the type");
                }
                return Ok(());
            }
        }
        let v = vec![("name", cx.pool.text(key))];
        let local = Self::add(cx, "entry", span, v);
        if self.mode != Mode::Table {
            Self::error(cx, local, "this is no entry of a checkpoint");
        }
        Ok(())
    }

    /// Read entries of the block that is open. `true`: it has no more.
    fn entries(&mut self, cx: &mut Cx, span: Span) -> Result<bool, Stop> {
        let Some(mut b) = self.body else { return Ok(true) };
        let end = match b.end {
            Some(end) => end,
            None => {
                let last = b.offset + b.size;
                // The front too: it is needed next.
                let front = self.reads.near(b.offset, 1.min(b.size), WINDOW.min(b.size)).map(|_| ());
                let restarts = if b.size < 4 { return bad("a block is too short") } else { self.reads.uint(last - 4, 4)? };
                front?;
                let Some(end) = restarts.checked_mul(4).and_then(|n| n.checked_add(4)).filter(|n| *n <= b.size).map(|n| last - n) else {
                    return bad("a block has more restart points than fit into it");
                };
                b.end = Some(end);
                self.body = Some(b);
                end
            }
        };
        while b.at < end {
            if cx.ops.len() >= OPS {
                return Ok(false);
            }
            let head = self.reads.near(b.at, 15.min(end - b.at), WINDOW.min(end - b.at))?;
            let Some(([shared, own, length], used)) = varints::<3>(head) else { return bad("an entry's header is damaged") };
            if shared > self.key.len() as u64 || own > MAX_KEY || shared + own > MAX_KEY {
                return bad("an entry's key is damaged");
            }
            let value = b.at + used as u64 + own;
            if value > end || length > end - value {
                return bad("an entry goes past the end of its block");
            }
            let own = self.reads.get(value - own, own)?;
            let mut key = self.key[..shared as usize].to_vec();
            key.extend_from_slice(own);
            if self.indexed {
                self.entry(cx, &key, b.source, value, length)?;
            } else {
                let handle = self.reads.get(value, length.min(20))?;
                let found = varints::<2>(handle).and_then(|([offset, size], used)| block(offset, size, span.length - FOOTER).filter(|_| used as u64 == length));
                let (Some(h), Some(blocks)) = (found, &mut self.blocks) else { return bad("the index names a block outside the file") };
                if blocks.len() > MAX_BLOCKS {
                    return Err(Stop::Bad(ErrorCode::Limit, "the table has more than a million blocks"));
                }
                blocks.push(h);
            }
            self.key = key;
            b.at = value + length;
            self.body = Some(b);
        }
        Ok(true)
    }

    /// Check the block and find its entries. `None`: they are in the block itself, or decoded, and `body` is set.
    fn open(&mut self, input: &Input, (offset, size): (u64, u64)) -> Result<Option<PReq>, Stop> {
        let span = input.span;
        let at = span.offset + offset;
        let head = self.reads.near(at, 10.min(size), 10.min(size)).map(<[u8]>::to_vec);
        let trailer = self.reads.get(at + size, TRAILER)?;
        let head = head?;
        let (compression, stored) = (trailer[0], u32::from_le_bytes([trailer[1], trailer[2], trailer[3], trailer[4]]));
        if !self.checked && size <= CHECKED {
            let Some(r) = input.replies.iter().find(|r| r.id == R_DIGEST) else {
                return Ok(Some(PReq::Digest { id: R_DIGEST, algorithm: Algorithm::Crc32c, range: Range { source: span.source, offset: at, length: size + 1 } }));
            };
            let ReplyResult::Digest(d) = &r.result else { return Err(Stop::Miss(Miss::Cut)) };
            let crc = d.iter().fold(0u32, |n, c| n << 8 | u32::from(*c));
            if crc.rotate_right(15).wrapping_add(0xa282_ead8) != stored {
                return bad("the block does not have the checksum that is stored with it");
            }
        }
        self.checked = true;
        let (source, offset, size) = match compression {
            0 => (span.source, at, size),
            1 => {
                let Some(([length], _)) = varints::<1>(&head) else { return bad("the compressed block is damaged") };
                let Some(r) = input.replies.iter().find(|r| r.id == R_DERIVE) else {
                    let params = PV::map(vec![("format", PV::Str("raw")), ("name", PV::Str("snappy"))]);
                    return Ok(Some(PReq::Derive { id: R_DERIVE, codec: "snappy", params, inputs: vec![Span { source: span.source, offset: at, length: size }] }));
                };
                let ReplyResult::Source(s) = &r.result else { return Err(Stop::Bad(ErrorCode::Unsupported, "the snappy codec is not available")) };
                (*s, 0, length)
            }
            _ => return Err(Stop::Bad(ErrorCode::Unsupported, "the block is compressed in a way that is not known")),
        };
        self.reads.clear();
        self.reads = Reads::default();
        self.body = Some(Body { source, offset, size, end: None, at: offset });
        Ok(None)
    }

    fn close(&mut self) {
        (self.body, self.checked) = (None, false);
        self.key.clear();
        self.reads = Reads::default();
    }

    fn advance(&mut self, cx: &mut Cx, input: &Input) -> Flow {
        let span = input.span;
        let (source, end) = self.body.map_or((span.source, span.offset + span.length), |b| (b.source, b.offset + b.size));
        self.reads.take_from(input, R_BYTES, end, source);
        if self.blocks.is_none() {
            match footer(self, span) {
                Ok(()) => return Flow::Again,
                Err(Stop::Miss(Miss::Need)) => return self.reads.ask(input, R_BYTES),
                Err(Stop::Miss(Miss::Cut)) => return Flow::Fail(ErrorCode::Truncated, "the file does not end with the footer of a table"),
                Err(Stop::Bad(code, message)) => return Flow::Fail(code, message),
            }
        }
        let Some(&next) = self.blocks.as_ref().and_then(|b| b.last()) else {
            if self.mode == Mode::Unknown {
                cx.ops.push(POp::Set { node: NodeTarget::SelfNode, path: Vec::new(), value: PV::map(vec![("format", PV::Str("table"))]) });
            }
            return Flow::Done(span.length);
        };
        let step = if self.body.is_none() {
            match self.open(input, next) {
                Ok(None) => return Flow::Again,
                Ok(Some(r)) => return Flow::Wait(vec![r]),
                Err(e) => Err(e),
            }
        } else {
            self.entries(cx, span)
        };
        let failure = match step {
            Ok(false) => return Flow::Again,
            Ok(true) => None,
            Err(Stop::Miss(Miss::Need)) => {
                if self.reads.size() > KEEP + MAX_META {
                    self.reads.clear();
                    return Flow::Again;
                }
                return Flow::Wait(vec![self.reads.request_from(input, R_BYTES, source)]);
            }
            Err(Stop::Miss(Miss::Cut)) => Some((ErrorCode::Malformed, if self.body.is_some_and(|b| b.source != span.source) { "the compressed block is damaged" } else { "the block is cut" })),
            Err(Stop::Bad(code, message)) => Some((code, message)),
        };
        if let Some(blocks) = &mut self.blocks {
            if self.indexed {
                blocks.pop();
                if let Some((code, message)) = failure {
                    let local = Self::add(cx, "block", Some(Span { source: span.source, offset: span.offset + next.0, length: next.1 }), Vec::new());
                    cx.ops.push(POp::Error { node: NodeTarget::Local(local), code, message });
                }
            } else {
                if let Some((code, message)) = failure {
                    return Flow::Fail(code, message);
                }
                blocks.remove(0);
                blocks.reverse();
                self.indexed = true;
            }
        }
        self.close();
        Flow::Again
    }
}

#[derive(Default)]
pub struct Table {
    live: Live<St>,
}

impl Plugin for Table {
    fn manifest() -> Manifest<'static> {
        Manifest {
            id: "tf_table",
            version: "0.1.0",
            kind: Kind::Native,
            abi_version: 1,
            architecture: None,
            roles: vec![Role::Parser],
            identification: Identification {
                extensions: vec![".index", ".ckpt", ".sst", ".ldb"],
                magic: vec![],
                rank: Rank::Structure,
                supersedes: vec![],
                load_policy: LoadPolicy::Full,
                claims: vec![Claim { anchor: "*.index", members: vec![("file", "<stem>*")], required: vec![], parts: None, tree: None }],
                container: None,
            },
            profiles: vec![],
            unipath_drivers: vec!["ns+tf_table"],
            value_layout_cddl: None,
            runtime_requirements: vec![],
            inputs: 1,
            takes: vec![],
        }
    }

    fn new() -> Self {
        Table::default()
    }

    /// The magic is at the end of the file.
    fn probe(&mut self, _name: &str, input: &Input) -> Probe {
        let span = input.span;
        if span.length < FOOTER {
            return Probe::Is(false);
        }
        match input.windows.first() {
            None => Probe::Read(vec![(1, Range { source: span.source, offset: span.offset + span.length - 8, length: 8 })]),
            Some(w) => Probe::Is(w.data == MAGIC),
        }
    }

    fn step<'a>(&'a mut self, input: &'a Input<'a>) -> Output<'a> {
        self.live.step(input, |cx, st| st.advance(cx, input))
    }
}

export_plugin!(pparse_plugin_v1_tf_table, Table);
