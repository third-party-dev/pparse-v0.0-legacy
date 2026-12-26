//! The parser for the parameters of a Paddle model (`.pdiparams`, `__params__`, and files with one variable): tensors, one after the other.
//! Format notes: `packages/thirdparty_pparse/docs/formats/FORMAT-paddle.md` (P2).
//!
//! Each is a `tensor` child whose span is its data and whose value is `{name, dtype, paddle_type, shape, nbytes}`, with `lod_level` if it is not
//! zero. The file has no names: `name` is the number of the tensor. A model's program has the names, and the tensors are in the order of these.
//!
//! What a tensor cannot be ends the file, since where the next one begins is not known then.
#![cfg_attr(target_arch = "wasm32", no_std)]
#![deny(unsafe_code)]

extern crate alloc;

use alloc::vec;
use alloc::vec::Vec;
use pparse_protodesc::wire::{Varint, varint};
use pparse_sdk::cbor::Value;
use pparse_sdk::live::{Cx, Flow, Live, State};
use pparse_sdk::msg::*;
use pparse_sdk::pool::*;
use pparse_sdk::reads::{Miss, Reads};
use pparse_sdk::{Plugin, Probe, dtype, export_plugin};

/// The version and the number of levels; the version of the tensor and the length of its description.
const HEADER: u64 = 12;
const DESCRIPTION: u64 = 8;
const MAX_DESCRIPTION: u64 = 4096;
const MAX_LEVELS: u64 = 8;
const MAX_DIMS: usize = 256;
/// A header with all that mostly comes with it.
const WINDOW: u64 = 64;
const PROBED: u64 = 4096;
/// What is kept of the file before it is read again.
const KEEP: u64 = 1 << 20;
const OPS: usize = 512;
const R_BYTES: u64 = 1;

#[derive(Default)]
struct St {
    /// The next tensor, from the start of the file, and its number.
    at: u64,
    count: u64,
    reads: Reads,
}

impl State for St {
    fn decode(v: &Value, _: Span) -> Option<St> {
        if *v == Value::Null {
            return Some(St::default());
        }
        let mut r = StateReader::new(v, "p")?;
        Some(St { at: r.u64()?, count: r.u64()?, reads: Reads::read(&mut r)? })
    }

    fn encode(&self, pool: &mut Pool) -> PV {
        PV::List(vec![PV::Str("p"), PV::int(self.at), PV::int(self.count), self.reads.encode(pool)])
    }
}

/// A tensor: where its data begins, and what is said about it.
struct Tensor {
    data: u64,
    levels: u64,
    kind: u64,
    shape: Vec<i64>,
}

impl Tensor {
    /// Its length, if it has one.
    fn size(&self) -> Option<u64> {
        let (_, bits) = dtype::paddle(self.kind)?;
        self.shape.iter().try_fold(bits / 8, |n, d| n.checked_mul(u64::try_from(*d).ok()?))
    }
}

/// Why there is no tensor.
enum Stop {
    Miss(Miss),
    Bad(&'static str),
}

impl From<Miss> for Stop {
    fn from(m: Miss) -> Stop {
        Stop::Miss(m)
    }
}

/// `VarType.TensorDesc`: the number of the type, and the dimensions.
fn description(mut b: &[u8]) -> Option<(u64, Vec<i64>)> {
    let next = |b: &mut &[u8]| match varint(b) {
        Varint::Is(n, used) => {
            *b = &b[used..];
            Some(n)
        }
        _ => None,
    };
    let (mut kind, mut shape) = (None, Vec::new());
    while !b.is_empty() {
        match next(&mut b)? {
            8 => kind = Some(next(&mut b)?),
            16 => shape.push(next(&mut b)? as i64),
            18 => {
                let n = usize::try_from(next(&mut b)?).ok()?;
                let (mut packed, rest) = b.split_at_checked(n)?;
                while !packed.is_empty() {
                    shape.push(next(&mut packed)? as i64);
                }
                b = rest;
            }
            _ => return None,
        }
    }
    (shape.len() <= MAX_DIMS).then_some((kind?, shape))
}

/// The tensor at a place of the source.
fn tensor(r: &Reads, start: u64) -> Result<Tensor, Stop> {
    let head = r.near(start, HEADER, WINDOW)?;
    if !head.starts_with(&[0; 4][..head.len().min(4)]) {
        return Err(Stop::Bad("the version of the tensor is not 0"));
    }
    let Some(levels) = head.get(4..12).and_then(|b| b.first_chunk()).map(|b| u64::from_le_bytes(*b)) else { return Err(Miss::Cut.into()) };
    if levels > MAX_LEVELS {
        return Err(Stop::Bad("the tensor has too many levels"));
    }
    let mut at = start + HEADER;
    for _ in 0..levels {
        at = (at + 8).checked_add(r.uint(at, 8)?).filter(|a| *a < r.end()).ok_or(Miss::Cut)?;
    }
    if r.uint(at, 4)? != 0 {
        return Err(Stop::Bad("the version of the tensor is not 0"));
    }
    let n = r.uint(at + 4, 4)?;
    if !(1..=MAX_DESCRIPTION).contains(&n) {
        return Err(Stop::Bad("the description of the tensor has no possible length"));
    }
    let at = at + DESCRIPTION;
    let (kind, shape) = description(r.get(at, n)?).ok_or(Stop::Bad("the description of the tensor is damaged"))?;
    Ok(Tensor { data: at + n, levels, kind, shape })
}

fn digits(mut n: u64) -> Vec<u8> {
    let mut out = Vec::new();
    loop {
        out.insert(0, b'0' + (n % 10) as u8);
        n /= 10;
        if n == 0 {
            return out;
        }
    }
}

const CUT: Flow = Flow::Fail(ErrorCode::Truncated, "the file ends inside a tensor");

impl St {
    /// One tensor. `None`: there can be more.
    fn walk(&mut self, cx: &mut Cx, input: &Input) -> Result<Option<Flow>, Stop> {
        let span = input.span;
        if self.at == span.length && self.count > 0 {
            return Ok(Some(Flow::Done(span.length)));
        }
        let t = tensor(&self.reads, span.offset + self.at)?;
        let (size, kind) = (t.size(), dtype::paddle(t.kind));
        let end = size.and_then(|n| t.data.checked_add(n));
        if end.is_some_and(|e| e > span.offset + span.length) {
            return Err(Miss::Cut.into());
        }
        let mut value = vec![("name", cx.pool.text(&digits(self.count)))];
        if let Some((name, _)) = kind {
            value.push(("dtype", PV::Str(name)));
        }
        value.push(("paddle_type", PV::int(t.kind)));
        value.push(("shape", PV::List(t.shape.iter().map(|d| PV::Int((*d).into())).collect())));
        value.push(("nbytes", size.map_or(PV::Null, PV::int)));
        if t.levels > 0 {
            value.push(("lod_level", PV::int(t.levels)));
        }
        let local = cx.ops.len() as u64;
        let place = size.map(|length| Span { source: span.source, offset: t.data, length });
        cx.ops.push(POp::Add { local, parent: NodeTarget::SelfNode, kind: "tensor", span: place, value: PV::map(value) });
        let Some(end) = end else {
            let (code, message) = match kind {
                None => (ErrorCode::Unsupported, "the size of this type is not known"),
                Some(_) => (ErrorCode::Malformed, "the shape is not one of a tensor with data"),
            };
            cx.ops.push(POp::Error { node: NodeTarget::Local(local), code, message });
            return Ok(Some(Flow::Fail(code, "where the next tensor begins is not known")));
        };
        self.count += 1;
        self.at = end - span.offset;
        Ok(None)
    }
}

#[derive(Default)]
pub struct PaddleParams {
    live: Live<St>,
}

impl Plugin for PaddleParams {
    fn manifest() -> Manifest<'static> {
        Manifest {
            id: "paddle_params",
            version: "0.1.0",
            kind: Kind::Native,
            abi_version: 1,
            architecture: None,
            roles: vec![Role::Parser],
            identification: Identification {
                // The file of a single variable has its name.
                extensions: vec![".pdiparams", "__params__"],
                magic: vec![(0, &[0; 4])],
                rank: Rank::Structure,
                supersedes: vec![],
                load_policy: LoadPolicy::Full,
                claims: vec![],
                container: Some(Container { enumerates: true, random_access: false }),
            },
            profiles: vec![],
            unipath_drivers: vec!["ns+paddle-params"],
            value_layout_cddl: None,
            runtime_requirements: vec![],
            inputs: 1,
            takes: vec![],
        }
    }

    fn new() -> Self {
        PaddleParams::default()
    }

    /// The first tensor is one, and after it the file ends or has another.
    fn probe(&mut self, _name: &str, input: &Input) -> Probe {
        let span = input.span;
        let end = span.offset + span.length;
        if span.length == 0 {
            return Probe::Unknown;
        }
        let mut r = Reads::default();
        r.take(input, R_BYTES, end);
        let read = |offset, length: u64| Probe::Read(vec![(R_BYTES, Range { source: span.source, offset, length: length.min(end - offset) })]);
        let missing = |m| if m == Miss::Need { read(span.offset, PROBED) } else { Probe::Unknown };
        let first = input.windows.iter().find(|w| w.range.offset == span.offset);
        // The second window is after the first tensor.
        if let Some(w) = input.windows.first().filter(|w| w.range.offset != span.offset) {
            return Probe::Is(w.data.starts_with(&[0; 4]));
        }
        if first.is_none() {
            return read(span.offset, PROBED);
        }
        match tensor(&r, span.offset) {
            Err(Stop::Miss(m)) => missing(if m == Miss::Need { Miss::Cut } else { m }),
            Err(Stop::Bad(_)) => Probe::Is(false),
            Ok(t) => match t.size().and_then(|n| t.data.checked_add(n)) {
                None => Probe::Is(false),
                Some(e) if e == end => Probe::Is(true),
                // The file may be cut.
                Some(e) if e > end => Probe::Unknown,
                Some(e) => read(e, HEADER),
            },
        }
    }

    fn step<'a>(&'a mut self, input: &'a Input<'a>) -> Output<'a> {
        self.live.step(input, |cx, st| {
            let span = input.span;
            st.reads.take(input, R_BYTES, span.offset + span.length);
            loop {
                if cx.ops.len() >= OPS {
                    return Flow::Again;
                }
                match st.walk(cx, input) {
                    Ok(None) => {}
                    Ok(Some(flow)) => return flow,
                    Err(Stop::Miss(Miss::Need)) => {
                        if st.reads.size() > KEEP {
                            st.reads.clear();
                            return Flow::Again;
                        }
                        return st.reads.ask(input, R_BYTES);
                    }
                    Err(Stop::Miss(Miss::Cut)) => return CUT,
                    Err(Stop::Bad(message)) => return Flow::Fail(if st.count == 0 { ErrorCode::Unsupported } else { ErrorCode::Malformed }, message),
                }
            }
        })
    }
}

export_plugin!(pparse_plugin_v1_paddle_params, PaddleParams);
