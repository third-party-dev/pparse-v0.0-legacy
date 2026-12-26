//! The values of a data view's blocks and metadata (`Codecs.cs` of ML.NET e33e0ef; FORMAT-mlnet.md). The plugin opens itself on
//! the bytes of a block or a metadata item with the fixed state `{values: [codec, inner codec or null], count, compression,
//! inflated, one}`: it undoes the compression (0 none, 1 raw deflate, 2 zlib) through the `deflate` codec, and decodes `count`
//! values. A block (`one` false) is an `array` of its values; a metadata item (`one` true) is its one value itself.
//!
//! The values are leaves `int float bool string null` (null: a missing text, a `DvBool` that is not set), an `array` for a dense
//! vector, an `object` `{length, indices, values}` for a sparse one, `{ticks, offset_minutes}` for a `DateTimeOffset`, and an array
//! of two `int` (low, high) for a `DataViewRowId`.

use alloc::string::String;
use alloc::vec;
use alloc::vec::Vec;

use pparse_sdk::cbor::Value;
use pparse_sdk::live::{Cx, Flow, State};
use pparse_sdk::msg::*;
use pparse_sdk::pool::*;

const R_DERIVE: u64 = 1;
const R_DERIVED: u64 = 2;
const R_BYTES: u64 = 3;
/// The most bytes a block or a metadata item may inflate to.
const MAX_BYTES: u64 = 16 << 20;
/// The most values that are decoded from one block.
const MAX_VALUES: u64 = 1 << 20;
/// The most nodes one step adds.
const STEP_NODES: usize = 4096;
/// TextCodec: the high bit of an end boundary marks a missing value.
const TEXT_MISSING: u32 = 1 << 31;

/// What the fixed state says.
#[derive(Default, Clone)]
pub struct Spec {
    pub codec: Vec<u8>,
    pub item: Vec<u8>,
    pub count: u64,
    pub compression: u64,
    pub inflated: Option<u64>,
    pub one: bool,
}

impl Spec {
    /// The fixed state that opens the values of a codec with these names.
    pub fn fixed(codec: PV, item: PV, count: u64, compression: u64, inflated: Option<u64>, one: bool) -> PV {
        PV::map(vec![
            ("values", PV::List(vec![codec, item])),
            ("count", PV::int(count)),
            ("compression", PV::int(compression)),
            ("inflated", inflated.map_or(PV::Null, PV::int)),
            ("one", PV::Bool(one)),
        ])
    }

    pub fn read(value: &Value) -> Option<Spec> {
        let Value::Map(pairs) = value else { return None };
        let get = |k: &str| pairs.iter().find(|(key, _)| matches!(key, Value::Text(t) if *t == k)).map(|(_, v)| v);
        let Some(Value::List(names)) = get("values") else { return None };
        let name = |v: Option<&Value>| match v {
            Some(Value::Text(t)) => t.as_bytes().to_vec(),
            _ => Vec::new(),
        };
        let int = |k: &str| match get(k) {
            Some(Value::Int(n)) => u64::try_from(*n).ok(),
            _ => None,
        };
        Some(Spec {
            codec: name(names.first()),
            item: name(names.get(1)),
            count: int("count")?,
            compression: int("compression")?,
            inflated: int("inflated"),
            one: matches!(get("one"), Some(Value::Bool(true))),
        })
    }

    /// The kind of the node that a metadata item's one value is.
    pub fn kind(codec: &[u8]) -> Option<&'static str> {
        Some(match codec {
            b"VBuffer" | b"DataViewRowId" => "array",
            b"DateTimeOffset" | b"DvDateTimeZone" => "object",
            b"Boolean" => "bool",
            b"TextSpan" => "string",
            b"Single" | b"Double" => "float",
            b"DvBool" => return None,
            _ if fixed(codec).is_some() || codec == b"Key2" => "int",
            _ => return None,
        })
    }
}

/// A decoded value.
enum V {
    Null,
    Bool(bool),
    Int(i128),
    F32(u32),
    F64(u64),
    Text(String),
    List(Vec<V>),
    Sparse(u64, Vec<u64>, Vec<V>),
    When(i64, i64),
}

type Res<T> = Result<T, &'static str>;

/// Packed little-endian values: the width and whether they are signed.
fn fixed(codec: &[u8]) -> Option<(usize, bool)> {
    Some(match codec {
        b"SByte" => (1, true),
        b"Byte" => (1, false),
        b"Int16" => (2, true),
        b"UInt16" => (2, false),
        b"Int32" => (4, true),
        b"UInt32" => (4, false),
        b"Int64" | b"TimeSpan" | b"DvTimeSpan" | b"DateTime" | b"DvDateTime" => (8, true),
        b"UInt64" => (8, false),
        _ => return None,
    })
}

fn need(raw: &[u8], at: usize, size: usize) -> Res<()> {
    if at.checked_add(size).is_none_or(|end| end > raw.len()) { Err("the values run past their block") } else { Ok(()) }
}

fn word(raw: &[u8], at: usize, width: usize) -> u64 {
    raw[at..at + width].iter().rev().fold(0, |v, c| v << 8 | u64::from(*c))
}

fn i32_at(raw: &[u8], at: usize) -> i64 {
    i64::from(word(raw, at, 4) as u32 as i32)
}

/// `items` values of `codec` (with the inner codec `item`) from `raw`, and how many bytes they are.
fn decode(codec: &[u8], item: &[u8], raw: &[u8], items: usize, inner: bool) -> Res<(Vec<V>, usize)> {
    if items as u64 > MAX_VALUES {
        return Err("a block holds more values than are decoded");
    }
    if let Some((width, signed)) = fixed(codec) {
        let size = width * items;
        need(raw, 0, size)?;
        let values = (0..items)
            .map(|k| {
                let w = word(raw, k * width, width);
                let bits = 64 - 8 * width as u32;
                V::Int(if signed { i128::from(((w << bits) as i64) >> bits) } else { i128::from(w) })
            })
            .collect();
        return Ok((values, size));
    }
    match codec {
        b"Single" => {
            need(raw, 0, 4 * items)?;
            Ok(((0..items).map(|k| V::F32(word(raw, 4 * k, 4) as u32)).collect(), 4 * items))
        }
        b"Double" => {
            need(raw, 0, 8 * items)?;
            Ok(((0..items).map(|k| V::F64(word(raw, 8 * k, 8))).collect(), 8 * items))
        }
        // KeyCodec: the packed values of the inner codec.
        b"Key2" if !inner => decode(item, b"", raw, items, true),
        b"DataViewRowId" => {
            need(raw, 0, 16 * items)?;
            Ok(((0..items).map(|k| V::List(vec![V::Int(word(raw, 16 * k, 8).into()), V::Int(word(raw, 16 * k + 8, 8).into())])).collect(), 16 * items))
        }
        // BoolCodec: a bit for each value, the least significant first.
        b"Boolean" => {
            let size = items.div_ceil(8);
            need(raw, 0, size)?;
            Ok(((0..items).map(|k| V::Bool(raw[k >> 3] >> (k & 7) & 1 != 0)).collect(), size))
        }
        // OldBoolCodec: 2 bits for each value in u32 words: 0 false, 1 true, 2 not set.
        b"DvBool" => {
            let size = 4 * items.div_ceil(16);
            need(raw, 0, size)?;
            let mut values = Vec::with_capacity(items);
            for k in 0..items {
                match word(raw, 4 * (k >> 4), 4) >> (2 * (k & 15)) & 3 {
                    0 => values.push(V::Bool(false)),
                    1 => values.push(V::Bool(true)),
                    2 => values.push(V::Null),
                    _ => return Err("a DvBool has a pattern of bits that is not valid"),
                }
            }
            Ok((values, size))
        }
        // The offsets (i16 minutes), then the ticks (i64).
        b"DateTimeOffset" | b"DvDateTimeZone" => {
            need(raw, 0, 10 * items)?;
            let values = (0..items).map(|k| V::When(word(raw, 2 * items + 8 * k, 8) as i64, i64::from(word(raw, 2 * k, 2) as u16 as i16))).collect();
            Ok((values, 10 * items))
        }
        b"TextSpan" => text(raw, items),
        b"VBuffer" if !inner => vbuffer(item, raw, items),
        _ => Err("the values of this codec are not decoded"),
    }
}

/// An unsigned LEB128 number of at most 32 bits.
fn leb(raw: &[u8], mut at: usize) -> Res<(usize, usize)> {
    let (mut value, mut shift) = (0usize, 0);
    loop {
        need(raw, at, 1)?;
        let byte = raw[at];
        at += 1;
        value |= usize::from(byte & 0x7f) << shift;
        if byte < 0x80 {
            return Ok((value, at));
        }
        shift += 7;
        if shift > 28 {
            return Err("a length in a text block is too long");
        }
    }
}

/// TextCodec: an i32 count, i32 end boundaries in UTF-16 units (the high bit: missing), then one string as BinaryWriter writes it.
fn text(raw: &[u8], items: usize) -> Res<(Vec<V>, usize)> {
    need(raw, 0, 4 + 4 * items)?;
    if i32_at(raw, 0) != items as i64 {
        return Err("a text block holds another number of values than its rows");
    }
    let (size, at) = leb(raw, 4 + 4 * items)?;
    need(raw, at, size)?;
    let units: Vec<u16> = String::from_utf8_lossy(&raw[at..at + size]).encode_utf16().collect();
    let (mut values, mut start) = (Vec::with_capacity(items), 0usize);
    for k in 0..items {
        let bound = word(raw, 4 + 4 * k, 4) as u32;
        let end = (bound & !TEXT_MISSING) as usize;
        if end < start || end > units.len() {
            return Err("the boundaries of the texts in a block do not increase within its string");
        }
        values.push(if bound & TEXT_MISSING != 0 { V::Null } else { V::Text(String::from_utf16_lossy(&units[start..end])) });
        start = end;
    }
    if start != units.len() {
        return Err("the boundaries of the texts in a block do not end at the end of its string");
    }
    Ok((values, at + size))
}

/// VBufferCodec: the count, a fixed length or 0 (then the lengths), the counts (-1: dense), the number of indices, the indices, the
/// values of the inner codec.
fn vbuffer(item: &[u8], raw: &[u8], items: usize) -> Res<(Vec<V>, usize)> {
    need(raw, 0, 8)?;
    let (count, fixed) = (i32_at(raw, 0), i32_at(raw, 4));
    if count != items as i64 || fixed < 0 {
        return Err("a block of vectors holds another number of them than its rows");
    }
    let mut at = 8;
    let lengths: Vec<i64> = if fixed > 0 {
        vec![fixed; items]
    } else {
        need(raw, at, 4 * items)?;
        at += 4 * items;
        (0..items).map(|k| i32_at(raw, 8 + 4 * k)).collect()
    };
    need(raw, at, 4 * items + 4)?;
    let counts: Vec<i64> = (0..items).map(|k| i32_at(raw, at + 4 * k)).collect();
    at += 4 * items;
    let total = i32_at(raw, at);
    at += 4;
    let active: i64 = counts.iter().filter(|c| **c >= 0).sum();
    if total != active || lengths.iter().any(|n| *n < 0) || counts.iter().zip(&lengths).any(|(c, n)| c > n) {
        return Err("the counts of a block of vectors do not add up");
    }
    let total = total as usize;
    need(raw, at, 4 * total)?;
    let indices: Vec<i64> = (0..total).map(|k| i32_at(raw, at + 4 * k)).collect();
    at += 4 * total;
    let inner: i64 = counts.iter().zip(&lengths).map(|(c, n)| if *c < 0 { *n } else { *c }).sum();
    if inner as u64 > MAX_VALUES {
        return Err("a block holds more values than are decoded");
    }
    let (values, used) = decode(item, b"", &raw[at..], inner as usize, true)?;
    let mut values = values.into_iter();
    let (mut out, mut i) = (Vec::with_capacity(items), 0usize);
    for (length, active) in lengths.into_iter().zip(counts) {
        if active < 0 {
            out.push(V::List(values.by_ref().take(length as usize).collect()));
        } else {
            let picked = &indices[i..i + active as usize];
            if picked.iter().any(|k| !(0..length).contains(k)) || picked.windows(2).any(|w| w[0] >= w[1]) {
                return Err("the indices of a sparse vector are outside it or not in order");
            }
            out.push(V::Sparse(length as u64, picked.iter().map(|k| *k as u64).collect(), values.by_ref().take(active as usize).collect()));
            i += active as usize;
        }
    }
    Ok((out, at + used))
}

/// The state of a node of values: the derived source, its length, and how many values are added.
#[derive(Default)]
pub struct Values {
    source: Option<u64>,
    length: Option<u64>,
    added: u64,
}

impl State for Values {
    fn decode(v: &Value, _: Span) -> Option<Values> {
        match v {
            Value::Null => Some(Values::default()),
            Value::List(l) => {
                let n = |i: usize| match l.get(i) {
                    Some(Value::Int(n)) => u64::try_from(*n).ok(),
                    _ => None,
                };
                Some(Values { source: n(0), length: n(1), added: n(2)? })
            }
            _ => None,
        }
    }
    fn encode(&self, _: &mut Pool) -> PV {
        PV::List(vec![self.source.map_or(PV::Null, PV::int), self.length.map_or(PV::Null, PV::int), PV::int(self.added)])
    }
}

fn reply<'a, 'b>(input: &'b Input<'a>, id: u64) -> Option<&'b ReplyResult<'a>> {
    input.replies.iter().find(|r| r.id == id).map(|r| &r.result)
}

/// One step of a node of values.
pub fn step(spec: &Spec, cx: &mut Cx, st: &mut Values, input: &Input) -> Flow {
    let span = input.span;
    let source = match (spec.compression, st.source) {
        (0, _) => span.source,
        (_, Some(s)) => s,
        (1 | 2, None) => {
            return match reply(input, R_DERIVE) {
                None => {
                    let format = if spec.compression == 1 { "raw" } else { "zlib" };
                    Flow::Wait(vec![PReq::Derive { id: R_DERIVE, codec: "deflate", params: PV::map(vec![("format", PV::Str(format))]), inputs: vec![span] }])
                }
                Some(ReplyResult::Source(s)) => {
                    st.source = Some(*s);
                    Flow::Again
                }
                Some(_) => Flow::Fail(ErrorCode::Unsupported, "the deflate codec is not available"),
            };
        }
        _ => return Flow::Fail(ErrorCode::Unsupported, "the block is compressed in a way that is not known"),
    };
    let (offset, length) = match (spec.compression, st.length) {
        (0, _) => (span.offset, span.length),
        (_, Some(n)) => (0, n),
        _ => {
            let Some(r) = reply(input, R_DERIVED) else { return Flow::Wait(vec![PReq::Derived { id: R_DERIVED, source }]) };
            let ReplyResult::Derived { length, error, .. } = r else { return Flow::Fail(ErrorCode::Internal, "unexpected reply") };
            if let Some(e) = error {
                let code = if e.code == ErrorCode::Truncated { ErrorCode::Truncated } else { ErrorCode::Malformed };
                return Flow::Fail(code, "the block does not inflate");
            }
            st.length = Some(*length);
            return Flow::Again;
        }
    };
    if spec.inflated.is_some_and(|n| n != length) {
        return Flow::Fail(ErrorCode::Malformed, "the block does not inflate to the length that its table says");
    }
    if length > MAX_BYTES {
        return Flow::Fail(ErrorCode::Limit, "the block is larger than the values that are decoded");
    }
    let Some(w) = input.windows.iter().find(|w| w.request == R_BYTES) else {
        return Flow::Wait(vec![PReq::Bytes { id: R_BYTES, ranges: vec![Range { source, offset, length }] }]);
    };
    if (w.data.len() as u64) < length {
        return Flow::Fail(ErrorCode::Truncated, "the file ends inside the block");
    }
    let count = if spec.one { 1 } else { spec.count };
    let values = match decode(&spec.codec, &spec.item, w.data, count as usize, false) {
        Ok((values, _)) => values,
        Err(m) => return Flow::Fail(ErrorCode::Malformed, m),
    };
    // The values are decoded again at each step, which adds the next of them.
    let mut values = values.into_iter().skip(st.added as usize);
    if spec.one {
        if let Some(v) = values.next() {
            put(cx, NodeTarget::SelfNode, v, true);
        }
        return Flow::Done(span.length);
    }
    for v in values {
        if cx.ops.len() >= STEP_NODES {
            return Flow::Again;
        }
        put(cx, NodeTarget::SelfNode, v, false);
        st.added += 1;
    }
    Flow::Done(span.length)
}

/// A value as a node under `parent`, or as `parent` itself when `here`.
fn put(cx: &mut Cx, parent: NodeTarget, v: V, here: bool) {
    let leaf = |cx: &mut Cx, kind: &'static str, value: PV| {
        if here {
            cx.ops.push(POp::Set { node: parent, path: Vec::new(), value });
        } else {
            let local = cx.ops.len() as u64;
            cx.ops.push(POp::Add { local, parent, kind, span: None, value });
        }
    };
    let node = |cx: &mut Cx, kind: &'static str| {
        if here {
            return parent;
        }
        let local = cx.ops.len() as u64;
        cx.ops.push(POp::Add { local, parent, kind, span: None, value: PV::Null });
        NodeTarget::Local(local)
    };
    let member = |cx: &mut Cx, of: NodeTarget, key: &'static str| {
        let local = cx.ops.len() as u64;
        cx.ops.push(POp::Add { local, parent: of, kind: "member", span: None, value: PV::Str(key) });
        NodeTarget::Local(local)
    };
    match v {
        V::Null => leaf(cx, "null", PV::Null),
        V::Bool(b) => leaf(cx, "bool", PV::Bool(b)),
        V::Int(n) => leaf(cx, "int", PV::Int(n)),
        V::F32(b) => leaf(cx, "float", PV::Float32(b)),
        V::F64(b) => leaf(cx, "float", PV::Float64(b)),
        V::Text(t) => {
            let value = cx.pool.text(t.as_bytes());
            leaf(cx, "string", value)
        }
        V::List(items) => {
            let n = node(cx, "array");
            for item in items {
                put(cx, n, item, false);
            }
        }
        V::Sparse(length, indices, values) => {
            let n = node(cx, "object");
            let m = member(cx, n, "length");
            put(cx, m, V::Int(length.into()), false);
            let m = member(cx, n, "indices");
            put(cx, m, V::List(indices.into_iter().map(|k| V::Int(k.into())).collect()), false);
            let m = member(cx, n, "values");
            put(cx, m, V::List(values), false);
        }
        V::When(ticks, minutes) => {
            let n = node(cx, "object");
            let m = member(cx, n, "ticks");
            put(cx, m, V::Int(ticks.into()), false);
            let m = member(cx, n, "offset_minutes");
            put(cx, m, V::Int(minutes.into()), false);
        }
    }
}
