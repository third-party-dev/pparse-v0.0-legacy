//! The parser for models of Paddle Lite (`.nb`): a program and its parameters.
//! Format notes: `packages/thirdparty_pparse/docs/formats/FORMAT-paddle.md` (P5).
//!
//! * The root's value is `{meta_version, opt_version}`, and with version 2 also `{params_version, param_count, max_tensor_size}`.
//! * The `program` child `{name: "program"}` is a flatbuffer, opened with the profile `paddle-lite-program`.
//! * Each parameter is a `tensor` child whose span is its data and whose value is `{name, dtype, paddle_type, shape, nbytes}`.
//!
//! A name that ends with `.nb` says little: files for OpenVX have it too, and so had the first files of Paddle Lite, without this header.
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
use pparse_sdk::tables::{Table, item, name, table};
use pparse_sdk::{Plugin, Probe, dtype, export_plugin};

/// The version, the text of another, and the length of the program.
const HEADER: u64 = 26;
/// No flatbuffer is shorter.
const MIN_BUFFER: u64 = 8;
/// The number of parameters and the size of the largest.
const COUNTS: u64 = 6;
const MAX_DIMS: u64 = 256;
const WINDOW: u64 = 256;
/// What is kept of the file before it is read again.
const KEEP: u64 = 1 << 20;
const OPS: usize = 512;
const R_BYTES: u64 = 1;

/// The fields of `ParamDesc`, of `DenseTensorDesc`, and what the union of the first says about the second.
const NAME: usize = 1;
const VARIABLE_TYPE: usize = 2;
const VARIABLE: usize = 3;
const DIM: usize = 2;
const DATA_TYPE: usize = 3;
const DATA: usize = 4;
const DENSE_TENSOR: u64 = 1;

#[derive(Default)]
struct St {
    /// Where the next parameter is, from the start of the file: 0 before the header is read. In version 1 it is where all are.
    at: u64,
    index: u64,
    count: u64,
    reads: Reads,
}

impl State for St {
    fn decode(v: &Value, _: Span) -> Option<St> {
        if *v == Value::Null {
            return Some(St::default());
        }
        let mut r = StateReader::new(v, "n")?;
        Some(St { at: r.u64()?, index: r.u64()?, count: r.u64()?, reads: Reads::read(&mut r)? })
    }

    fn encode(&self, pool: &mut Pool) -> PV {
        PV::List(vec![PV::Str("n"), PV::int(self.at), PV::int(self.index), PV::int(self.count), self.reads.encode(pool)])
    }
}

struct Header<'a> {
    meta: u64,
    opt: &'a [u8],
    program: u64,
}

fn header(b: &[u8]) -> Option<Header<'_>> {
    let meta = u64::from(u16::from_le_bytes(*b.first_chunk()?));
    let text = b.get(2..18)?;
    let n = text.iter().position(|c| *c == 0).unwrap_or(text.len());
    let (opt, fill) = text.split_at(n);
    let good = (1..=2).contains(&meta) && opt.starts_with(b"v") && opt.iter().all(u8::is_ascii_graphic) && fill.iter().all(|c| *c == 0);
    let program = u64::from_le_bytes(*b.get(18..26)?.first_chunk()?);
    (good && program >= MIN_BUFFER).then_some(Header { meta, opt, program })
}

/// Why a step stops.
enum Stop {
    Miss(Miss),
    Fail(ErrorCode, &'static str),
}

impl From<Miss> for Stop {
    fn from(m: Miss) -> Stop {
        Stop::Miss(m)
    }
}

fn bad(message: &'static str) -> Stop {
    Stop::Fail(ErrorCode::Malformed, message)
}

impl St {
    /// The header or one parameter. `false`: there is no more.
    fn walk(&mut self, cx: &mut Cx, span: Span) -> Result<bool, Stop> {
        let end = span.offset + span.length;
        let head = self.reads.near(span.offset, HEADER, WINDOW)?;
        if (head.len() as u64) < HEADER {
            return Err(Miss::Cut.into());
        }
        let Some(h) = header(head) else { return Err(Stop::Fail(ErrorCode::Unsupported, "not a model of Paddle Lite, or one of its first versions")) };
        if self.at == 0 {
            return self.start(cx, span, h.meta, h.program);
        }
        if self.index == self.count {
            // The length of a flatbuffer is a multiple of 4: the last string may have fill after it.
            if h.meta == 1 && !(span.length - self.at).is_multiple_of(4) {
                return Err(Miss::Cut.into());
            }
            return Ok(false);
        }
        let r = &self.reads;
        // The parameter, where its bytes end, and where the next one is.
        let (t, limit, next) = if h.meta == 1 {
            let root = span.offset + self.at;
            (item(r, table(r, root + r.uint(root, 4)?)?.list(r, 0)?, self.index)?, end, self.at)
        } else {
            let at = span.offset + self.at;
            let (total, skip) = (r.uint(at, 4)?, r.uint(at + 4, 4)?);
            if skip < 4 || skip + MIN_BUFFER > total {
                return Err(bad("the lengths of a parameter are not possible"));
            }
            let (from, limit) = (at + 4 + skip, at + 4 + total);
            if limit > end {
                return Err(Miss::Cut.into());
            }
            (table(r, from + r.uint(from, 4)?)?, limit, limit - span.offset)
        };
        self.tensor(cx, span, &t, limit)?;
        self.at = next;
        self.index += 1;
        Ok(true)
    }

    /// The header and the program, and what comes before the parameters.
    fn start(&mut self, cx: &mut Cx, span: Span, meta: u64, program: u64) -> Result<bool, Stop> {
        let r = &self.reads;
        let place = Span { offset: span.offset + HEADER, length: program, ..span };
        let at = place.offset.checked_add(program).filter(|at| *at <= span.offset + span.length).ok_or(Miss::Cut)?;
        let (next, count, more) = if meta == 1 {
            (at, table(r, at + r.uint(at, 4)?)?.list(r, 0)?.1, Vec::new())
        } else {
            let version = r.uint(at, 2)?;
            if version != 0 {
                return Err(Stop::Fail(ErrorCode::Unsupported, "the version of the parameters is not 0"));
            }
            let at = at + 4 + r.uint(at + 2, 2)?;
            let length = r.uint(at, 2)?;
            if length < COUNTS {
                return Err(bad("the header of the parameters is too short"));
            }
            let (count, max) = (r.uint(at + 2, 2)?, r.uint(at + 4, 4)?);
            (at + 2 + length, count, vec![("params_version", PV::int(version)), ("param_count", PV::int(count)), ("max_tensor_size", PV::int(max))])
        };
        // Each has at least the offset to it, so a number that is damaged does not make work.
        if count > span.length / 4 {
            return Err(Miss::Cut.into());
        }
        let opt = r.get(span.offset, HEADER)?.get(..).and_then(header).map(|h| h.opt.to_vec()).unwrap_or_default();
        let mut value = vec![("meta_version", PV::int(meta)), ("opt_version", cx.pool.text(&opt))];
        value.extend(more);
        cx.ops.push(POp::Set { node: NodeTarget::SelfNode, path: Vec::new(), value: PV::map(value) });
        let local = cx.ops.len() as u64;
        cx.ops.push(POp::Add { local, parent: NodeTarget::SelfNode, kind: "program", span: Some(place), value: PV::map(vec![("name", PV::Str("program"))]) });
        let fixed = PFixed::Profile(cx.pool.add_slice(b"paddle-lite-program"));
        cx.ops.push(POp::Thunk { local: local + 1, parent: NodeTarget::Local(local), parser: "flatbuffers".into(), fixed, init: PV::Null, span: place, required: false, kind: None });
        (self.at, self.count) = (next - span.offset, count);
        Ok(true)
    }

    fn tensor(&self, cx: &mut Cx, span: Span, t: &Table, limit: u64) -> Result<(), Stop> {
        let r = &self.reads;
        let own = name(r, t, NAME);
        let kind = t.uint(r, VARIABLE_TYPE, 1);
        let variable = t.follow(r, VARIABLE)?;
        let (own, kind) = (own?, kind?);
        let mut value = vec![("name", cx.pool.text(&own))];
        let mut place = None;
        let mut failure = None;
        if let Some(at) = variable.filter(|_| kind == DENSE_TENSOR) {
            let v = table(r, at)?;
            let (dims, data) = (v.list(r, DIM), v.list(r, DATA));
            let id = v.uint(r, DATA_TYPE, 4)?;
            let ((dims, n), (data, nbytes)) = (dims?, data?);
            let shape: Vec<i64> = if n > MAX_DIMS {
                failure = Some("the tensor has too many dimensions");
                Vec::new()
            } else {
                r.get(dims, n * 8)?.chunks_exact(8).map(|b| b.iter().rev().fold(0u64, |n, c| n << 8 | u64::from(*c)) as i64).collect()
            };
            let kind = dtype::paddle(id);
            if let Some((name, _)) = kind {
                value.push(("dtype", PV::Str(name)));
            }
            let size = kind.and_then(|(_, bits)| shape.iter().try_fold(bits / 8, |n, d| n.checked_mul(u64::try_from(*d).ok()?)));
            value.push(("paddle_type", PV::int(id)));
            value.push(("shape", PV::List(shape.iter().map(|d| PV::Int((*d).into())).collect())));
            value.push(("nbytes", PV::int(nbytes)));
            if data == 0 {
                // No data: a tensor without elements, or one that the writer left out.
                if size != Some(0) {
                    failure = failure.or(Some("the tensor has no data"));
                }
            } else if data.checked_add(nbytes).is_none_or(|e| e > limit) {
                if limit == span.offset + span.length {
                    return Err(Miss::Cut.into());
                }
                failure = Some("the data is not inside the parameter");
            } else {
                place = Some(Span { offset: data, length: nbytes, ..span });
                if size.is_some_and(|n| n != nbytes) {
                    failure = failure.or(Some("the data does not have the length that the shape and the type give"));
                }
            }
        } else {
            failure = Some("the parameter is not a tensor");
        }
        let local = cx.ops.len() as u64;
        cx.ops.push(POp::Add { local, parent: NodeTarget::SelfNode, kind: "tensor", span: place, value: PV::map(value) });
        if let Some(message) = failure {
            cx.ops.push(POp::Error { node: NodeTarget::Local(local), code: ErrorCode::Malformed, message });
        }
        Ok(())
    }
}

#[derive(Default)]
pub struct PaddleLite {
    live: Live<St>,
}

impl Plugin for PaddleLite {
    fn manifest() -> Manifest<'static> {
        Manifest {
            id: "paddle_lite",
            version: "0.1.0",
            kind: Kind::Native,
            abi_version: 1,
            architecture: None,
            roles: vec![Role::Parser],
            identification: Identification {
                // Not by the name alone: other files have it.
                extensions: vec![],
                magic: vec![(0, b"\x01\0v"), (0, b"\x02\0v")],
                rank: Rank::Structure,
                supersedes: vec![],
                load_policy: LoadPolicy::Full,
                claims: vec![],
                container: Some(Container { enumerates: true, random_access: false }),
            },
            profiles: vec![],
            unipath_drivers: vec!["ns+paddle-lite"],
            value_layout_cddl: None,
            runtime_requirements: vec![],
            inputs: 1,
            takes: vec![],
        }
    }

    fn new() -> Self {
        PaddleLite::default()
    }

    fn probe(&mut self, _name: &str, input: &Input) -> Probe {
        let span = input.span;
        let Some(w) = input.windows.first() else {
            return Probe::Read(vec![(R_BYTES, Range { source: span.source, offset: span.offset, length: HEADER.min(span.length) })]);
        };
        // The file may be cut.
        if (w.data.len() as u64) < HEADER { Probe::Unknown } else { Probe::Is(header(w.data).is_some()) }
    }

    fn step<'a>(&'a mut self, input: &'a Input<'a>) -> Output<'a> {
        self.live.step(input, |cx, st| {
            let span = input.span;
            st.reads.take(input, R_BYTES, span.offset + span.length);
            loop {
                if cx.ops.len() >= OPS {
                    return Flow::Again;
                }
                match st.walk(cx, span) {
                    Ok(true) => {}
                    Ok(false) => return Flow::Done(span.length),
                    Err(Stop::Miss(Miss::Need)) => {
                        if st.reads.size() > KEEP {
                            st.reads.clear();
                            return Flow::Again;
                        }
                        return st.reads.ask(input, R_BYTES);
                    }
                    Err(Stop::Miss(Miss::Cut)) => return Flow::Fail(ErrorCode::Truncated, "the file ends inside the model"),
                    Err(Stop::Fail(code, message)) => return Flow::Fail(code, message),
                }
            }
        })
    }
}

export_plugin!(pparse_plugin_v1_paddle_lite, PaddleLite);
