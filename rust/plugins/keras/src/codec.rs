//! The codec: the pieces of an attribute one after the other. The input is the file they are in.

use alloc::vec;
use alloc::vec::Vec;
use pparse_sdk::cbor::Value;
use pparse_sdk::msg::*;
use pparse_sdk::pool::*;
use pparse_sdk::reads::{Miss, Reads};

const R_PART: u64 = 1;

/// A piece: in the file, or short and given as it is.
pub enum Part {
    Span(Span),
    Text(Vec<u8>),
}

impl Part {
    pub fn length(&self) -> u64 {
        match self {
            Part::Span(s) => s.length,
            Part::Text(t) => t.len() as u64,
        }
    }
}

pub fn params(pool: &mut Pool, name: &'static str, parts: &[Part]) -> PV {
    let parts = parts.iter().map(|p| match p {
        Part::Span(s) => PV::List(vec![PV::int(s.offset), PV::int(s.length)]),
        Part::Text(t) => pool.bytes(t),
    });
    let parts = PV::List(parts.collect());
    PV::map(vec![("name", PV::Str(name)), ("parts", parts)])
}

pub fn parts(v: &Value) -> Option<Vec<Part>> {
    let Value::List(all) = crate::field(v, "parts")? else { return None };
    let part = |v: &Value| match v {
        Value::Bytes(b) => Some(Part::Text(b.to_vec())),
        Value::List(l) => {
            let [Value::Int(offset), Value::Int(length)] = l[..] else { return None };
            Some(Part::Span(Span { source: 0, offset: u64::try_from(offset).ok()?, length: u64::try_from(length).ok()? }))
        }
        _ => None,
    };
    all.iter().map(part).collect()
}

pub fn step<'a>(parts: &[Part], input: &Input, pool: &'a mut Pool) -> Output<'a> {
    pool.clear();
    // Which piece is next, and what was read of it.
    let (mut at, mut reads) = (0, Reads::default());
    match &input.state {
        Value::Null => {}
        Value::Int(n) => at = *n as u64,
        v => {
            if let Some((n, r)) = StateReader::new(v, "part").and_then(|mut r| Some((r.u64()?, Reads::read(&mut r)?))) {
                (at, reads) = (n, r);
            }
        }
    }
    reads.take(input, R_PART, input.span.offset.saturating_add(input.span.length));
    let mut ops = Vec::new();
    let mut requests = Vec::new();
    let mut state = PV::int(at);
    let status = match parts.get(at as usize) {
        None => PStatus::Done(input.span.length),
        Some(p) => {
            let data = match p {
                Part::Text(t) => Ok(t.as_slice()),
                Part::Span(s) => reads.get(s.offset, s.length),
            };
            match data {
                Ok(b) => {
                    let data = pool.add_slice(b);
                    state = PV::int(at + 1);
                    ops.push(POp::Emit { data, checkpoint: Some((input.span.offset, PV::int(at + 1))) });
                    if at as usize + 1 == parts.len() { PStatus::Done(input.span.length) } else { PStatus::Again }
                }
                Err(Miss::Need) => {
                    requests.push(reads.request(input, R_PART));
                    state = PV::List(vec![PV::Str("part"), PV::int(at), reads.encode(pool)]);
                    PStatus::Wait
                }
                Err(_) => PStatus::Failed(ErrorCode::Truncated, "the file ends inside the attribute"),
            }
        }
    };
    Plan { state: Some(state), ops, requests, status }.build(pool)
}
