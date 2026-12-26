//! The messages of a TensorFlow checkpoint (tensor_bundle.proto, saved_tensor_slice.proto, tensor.proto), and the keys of slices.

use alloc::vec::Vec;
use pparse_protodesc::wire::{Fields, Item};
use pparse_sdk::reads::{Miss, Reads};

/// Where a slice lies along one dimension: start and length, or all of it.
pub type Extent = (u64, Option<u64>);

/// More than numpy or TensorFlow take.
const MAX_RANK: usize = 254;
const MAX: u64 = i64::MAX as u64;

fn fields(data: &[u8], mut f: impl FnMut(u32, Item) -> Option<()>) -> Option<()> {
    for item in Fields::new(data) {
        let (number, item) = item.ok()?;
        f(number, item)?;
    }
    Some(())
}

pub struct Header {
    pub shards: u64,
    pub big_endian: bool,
    pub producer: u64,
    pub min_consumer: u64,
}

/// `BundleHeaderProto`.
pub fn header(data: &[u8]) -> Option<Header> {
    let mut h = Header { shards: 0, big_endian: false, producer: 0, min_consumer: 0 };
    let mut order = 0;
    fields(data, |n, item| {
        match (n, item) {
            (1, Item::Varint(v)) => h.shards = v,
            (2, Item::Varint(v)) => order = v,
            (3, Item::Bytes(b)) => fields(b, |n, item| {
                match (n, item) {
                    (1, Item::Varint(v)) => h.producer = v,
                    (2, Item::Varint(v)) => h.min_consumer = v,
                    _ => {}
                }
                Some(())
            })?,
            (1..=3, _) => return None,
            _ => {}
        }
        Some(())
    })?;
    h.big_endian = order == 1;
    ((1..=99_999).contains(&h.shards) && order < 2).then_some(h)
}

/// `TensorShapeProto`; `None` in `Some` is a shape of unknown rank.
fn shape(data: &[u8]) -> Option<Option<Vec<u64>>> {
    let (mut dims, mut unknown) = (Vec::new(), false);
    fields(data, |n, item| {
        match (n, item) {
            (2, Item::Bytes(b)) => {
                let mut size = 0;
                fields(b, |n, item| {
                    if let (1, Item::Varint(v)) = (n, item) {
                        size = v;
                    }
                    Some(())
                })?;
                if size > MAX || dims.len() == MAX_RANK {
                    return None;
                }
                dims.push(size);
            }
            (3, Item::Varint(v)) => unknown = v != 0,
            _ => {}
        }
        Some(())
    })?;
    Some((!unknown).then_some(dims))
}

/// `TensorSliceProto`.
fn slice(data: &[u8]) -> Option<Vec<Extent>> {
    let mut out = Vec::new();
    fields(data, |n, item| {
        let (1, Item::Bytes(b)) = (n, item) else { return Some(()) };
        let (mut start, mut length) = (0, None);
        fields(b, |n, item| {
            match (n, item) {
                (1, Item::Varint(v)) => start = v,
                (2, Item::Varint(v)) => length = Some(v),
                _ => {}
            }
            Some(())
        })?;
        // -1 is all of it.
        out.push(if length == Some(u64::MAX) { (0, None) } else { (start, length) });
        (start <= MAX && length.is_none_or(|n| n <= MAX || n == u64::MAX) && out.len() <= MAX_RANK).then_some(())
    })?;
    Some(out)
}

#[derive(Default)]
pub struct Entry {
    pub dtype: u64,
    pub shape: Option<Vec<u64>>,
    pub shard: u64,
    pub offset: u64,
    pub size: u64,
    pub crc: u64,
    pub slices: Vec<Vec<Extent>>,
}

/// `BundleEntryProto`.
pub fn entry(data: &[u8]) -> Option<Entry> {
    let mut e = Entry { shape: Some(Vec::new()), ..Entry::default() };
    fields(data, |n, item| {
        match (n, item) {
            (1, Item::Varint(v)) => e.dtype = v,
            (2, Item::Bytes(b)) => e.shape = shape(b)?,
            (3, Item::Varint(v)) => e.shard = v,
            (4, Item::Varint(v)) => e.offset = v,
            (5, Item::Varint(v)) => e.size = v,
            (6, Item::I32(v)) => e.crc = v.into(),
            (7, Item::Bytes(b)) => e.slices.push(slice(b)?),
            (1..=7, _) => return None,
            _ => {}
        }
        Some(())
    })?;
    e.offset.checked_add(e.size).filter(|n| *n <= MAX)?;
    Some(e)
}

/// The tensors a `SavedTensorSlices` with `meta` lists: names with the other fields as in a bundle's entry.
pub fn meta(data: &[u8]) -> Option<Vec<(Vec<u8>, Entry)>> {
    let mut out = None;
    fields(data, |n, item| {
        let (1, Item::Bytes(b)) = (n, item) else { return Some(()) };
        let list = out.get_or_insert_with(Vec::new);
        fields(b, |n, item| {
            let (1, Item::Bytes(b)) = (n, item) else { return Some(()) };
            let (mut name, mut e) = (Vec::new(), Entry { shape: Some(Vec::new()), ..Entry::default() });
            fields(b, |n, item| {
                match (n, item) {
                    (1, Item::Bytes(b)) => name = b.to_vec(),
                    (2, Item::Bytes(b)) => e.shape = shape(b)?,
                    (3, Item::Varint(v)) => e.dtype = v,
                    (4, Item::Bytes(b)) => e.slices.push(slice(b)?),
                    _ => {}
                }
                Some(())
            })?;
            list.push((name, e));
            Some(())
        })
    })?;
    out
}

/// The key of a slice: the tensor's name and the extents, in TensorFlow's ordered code. `None` if it is not one.
pub fn slice_key(key: &[u8]) -> Option<(Vec<u8>, Vec<Extent>)> {
    let mut b = key.strip_prefix(&[0])?;
    let mut name = Vec::new();
    loop {
        let (c, rest) = b.split_first()?;
        b = rest;
        if matches!(c, 0 | 255) {
            let (escape, rest) = b.split_first()?;
            b = rest;
            match (c, escape) {
                (0, 1) => break,
                (0, 255) | (255, 0) => {}
                _ => return None,
            }
        }
        name.push(*c);
    }
    let (width, rest) = b.split_first()?;
    let (rank, mut b) = rest.split_at_checked(*width as usize).filter(|_| *width <= 8)?;
    let rank = rank.iter().fold(0u64, |n, c| n << 8 | u64::from(*c));
    if rank > MAX_RANK as u64 {
        return None;
    }
    let mut out = Vec::new();
    for _ in 0..rank {
        let (start, length) = (signed(&mut b)?, signed(&mut b)?);
        out.push(if length == -1 { (0, None) } else { (u64::try_from(start).ok()?, Some(u64::try_from(length).ok()?)) });
    }
    b.is_empty().then_some((name, out))
}

/// The leading bits that equal the sign say how many bytes there are.
fn signed(b: &mut &[u8]) -> Option<i64> {
    let first = u16::from_be_bytes([*b.first()?, b.get(1).copied().unwrap_or(0)]);
    let positive = first & 0x8000 != 0;
    let length = (if positive { first } else { !first }).leading_ones() as usize;
    let (raw, rest) = b.split_at_checked(length).filter(|_| length <= 10)?;
    *b = rest;
    let bits = 7 * length as u32 - 1;
    let n = raw.iter().fold(0u128, |n, c| n << 8 | u128::from(*c)) & ((1 << bits) - 1);
    i64::try_from(if positive { n as i128 } else { n as i128 - (1 << bits) }).ok()
}

/// The numbers of a tensor in a `SavedTensorSlices`.
pub struct Numbers {
    pub at: u64,
    pub length: u64,
    /// `raw` (little endian), `varint`, or `proto`: the range is the whole `TensorProto`.
    pub encoding: &'static str,
    pub dtype: u64,
}

/// A field of a message that is not all in memory: its number, wire type, where its payload is and how long that is.
fn next(r: &Reads, at: &mut u64, end: u64) -> Result<Option<(u32, u8, u64, u64)>, Miss> {
    let b = r.near(*at, 20.min(end - *at), 256.min(end - *at))?;
    let varint = |b: &[u8]| if let pparse_protodesc::wire::Varint::Is(n, used) = pparse_protodesc::wire::varint(b) { Some((n, used)) } else { None };
    let Some((tag, used)) = varint(b) else { return Ok(None) };
    let (wire, from) = ((tag & 7) as u8, *at + used as u64);
    let (payload, length) = match wire {
        0 => match varint(&b[used..]) {
            Some((n, u)) => {
                *at = from + u as u64;
                return Ok(Some(((tag >> 3) as u32, 0, n, 0)));
            }
            None => return Ok(None),
        },
        1 => (from, 8),
        5 => (from, 4),
        2 => match varint(&b[used..]) {
            Some((n, u)) => (from + u as u64, n),
            None => return Ok(None),
        },
        _ => return Ok(None),
    };
    if payload.checked_add(length).is_none_or(|e| e > end) {
        return Ok(None);
    }
    *at = payload + length;
    Ok(Some(((tag >> 3) as u32, wire, payload, length)))
}

/// The last `number` field of a message, as its range.
fn sub(r: &Reads, mut at: u64, end: u64, number: u32) -> Result<Option<(u64, u64)>, Miss> {
    let mut found = None;
    while at < end {
        match next(r, &mut at, end)? {
            Some((n, 2, payload, length)) if n == number => found = Some((payload, payload + length)),
            Some(_) => {}
            None => return Ok(None),
        }
    }
    Ok(found)
}

/// Find the numbers without reading them.
pub fn numbers(r: &Reads, at: u64, end: u64) -> Result<Option<Numbers>, Miss> {
    let Some((at, end)) = sub(r, at, end, 2)? else { return Ok(None) };
    let Some((tensor, end)) = sub(r, at, end, 3)? else { return Ok(None) };
    let (mut at, mut dtype, mut found) = (tensor, 0, None);
    while at < end {
        let Some((n, wire, payload, length)) = next(r, &mut at, end)? else { return Ok(None) };
        let encoding = match (n, wire) {
            (1, 0) => {
                dtype = payload;
                continue;
            }
            (4..=6 | 9 | 12, 2) => "raw",
            (7 | 10 | 11 | 13 | 16 | 17, 2) => "varint",
            (5..=17, _) => "proto",
            _ => continue,
        };
        // In several pieces: whoever reads it needs all of the message.
        found = Some(if found.is_some() || encoding == "proto" { (tensor, end - tensor, "proto") } else { (payload, length, encoding) });
    }
    let (at, length, encoding) = found.unwrap_or((end, 0, "raw"));
    Ok(Some(Numbers { at, length, encoding, dtype }))
}
