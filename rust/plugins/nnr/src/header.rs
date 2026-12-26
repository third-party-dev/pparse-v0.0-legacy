//! The headers of the units. What was read before an error stays.

use crate::bits::{Bits, Res, Stop};
use alloc::collections::BTreeMap;
use alloc::vec::Vec;

/// Shapes by the name of the tensor.
pub type Shapes = BTreeMap<Vec<u8>, Vec<u64>>;

pub const STR: u64 = 0;
pub const MPS: u64 = 1;
pub const LPS: u64 = 2;
pub const TPL: u64 = 3;
pub const NDU: u64 = 5;
pub const KINDS: [&str; 7] = ["STR", "MPS", "LPS", "TPL", "QNT", "NDU", "AGG"];

pub const INT: u64 = 0;
pub const RAW: u64 = 2;
pub const BLOCK: u64 = 3;
pub const PAYLOADS: [&str; 4] = ["INT", "FLOAT", "RAW_FLOAT", "BLOCK"];

const MAX_NAMES: u64 = 4096;
const MAX_DIMS: u64 = 16;
const MAX_BOOK: u64 = 1 << 16;
const MAX_ENTRIES: u64 = 1 << 16;

/// What the units before say about this one.
#[derive(Clone, Copy, Default)]
pub struct Stream {
    pub profile: u64,
    pub indexed: bool,
    pub parents: bool,
}

#[derive(Default)]
pub struct Unit {
    pub length: u64,
    pub kind: u64,
    pub independent: bool,
    /// How many further parts of the same data unit follow, and one.
    pub part: Option<u64>,
    /// Bytes before what differs between units of a kind, and of the whole header.
    pub common: usize,
    pub header: usize,
}

#[derive(Default)]
pub struct Set {
    pub flags: u64,
    pub method: u64,
    pub indexed: bool,
    pub parents: bool,
    pub base_model: Option<Vec<u8>>,
    pub metric: Option<Vec<u8>>,
    /// The density and the parameter of the step size.
    pub step: Option<(u64, i64)>,
    pub performance: Option<f32>,
}

#[derive(Default)]
pub struct Data {
    pub payload: u64,
    pub names: Vec<Vec<u8>>,
    /// Device, parameter, depth.
    pub node: Option<(u64, u64, u64)>,
    pub parent: bool,
    /// The device of the parent, if it is named by that.
    pub above: Option<u64>,
    /// The levels of the update before choose the contexts.
    pub temporal: bool,
    pub book: Option<(Vec<i64>, u64)>,
    pub dependent: bool,
    pub parameters: u64,
    pub dims: Option<Vec<u64>>,
    pub flags: Option<u64>,
    pub order: u64,
}

/// Length and kind of a unit.
pub fn unit(b: &mut Bits) -> Res<Unit> {
    let long = b.flag()?;
    let length = b.u(if long { 31 } else { 15 })?;
    let (kind, independent) = (b.u(6)?, b.flag()?);
    let part = if b.flag()? { Some(b.u(8)?) } else { None };
    Ok(Unit { length, kind, independent, part, common: b.at / 8, header: b.at / 8 })
}

pub fn set(b: &mut Bits, s: &mut Set, profile: u64) -> Res<()> {
    s.flags = b.u(5)?;
    s.method = b.u(3)?;
    s.indexed = b.flag()?;
    let mut performance = false;
    if profile == 0 {
        b.u(7)?;
    } else {
        let (base, metric);
        (base, performance, metric, s.parents) = (b.flag()?, b.flag()?, b.flag()?, b.flag()?);
        b.u(3)?;
        if base {
            s.base_model = Some(b.string()?);
        }
        if performance || metric {
            s.metric = Some(b.string()?);
        }
    }
    if s.method & 3 != 0 {
        s.step = Some((b.u(3)?, b.i(13)?));
    }
    // All but the first flag bring tables with them.
    if s.flags & 15 != 0 {
        return Err(Stop::Unsupported("the tables of the model's performance are not read"));
    }
    if performance {
        s.performance = Some(f32::from_bits((b.u(32)? as u32).swap_bytes()));
    }
    b.align()
}

/// Names of tensors, two or more.
pub fn names(b: &mut Bits) -> Res<Vec<Vec<u8>>> {
    let n = b.ue(7)?;
    let n = b.count(n.saturating_add(2), MAX_NAMES, 8)?;
    b.align()?;
    (0..n).map(|_| b.string()).collect()
}

fn book(b: &mut Bits) -> Res<(Vec<i64>, u64)> {
    let k = b.u(4)? as usize;
    let n = b.ue(2)?;
    let n = b.count(n, MAX_BOOK, 1)?;
    let zero = (n >> 1) as i64 + b.ie(2)?;
    let zero = usize::try_from(zero).ok().filter(|z| *z < n).ok_or(Stop::Bad("the entry for zero is not in the codebook"))?;
    let first = b.ie(7)?;
    let mut out = alloc::vec![first; n];
    let mut v = first;
    for x in out[..zero].iter_mut().rev() {
        v -= b.ue(k)? as i64 + 1;
        *x = v;
    }
    v = first;
    for x in &mut out[zero + 1..] {
        v += b.ue(k)? as i64 + 1;
        *x = v;
    }
    Ok((out, zero as u64))
}

/// Where a data unit is in a tree of updates.
fn place(b: &mut Bits, d: &mut Data, parents: bool) -> Res<()> {
    if b.flag()? {
        d.node = Some((b.ue(1)?, b.ue(5)?, b.ue(4)?));
    }
    if !parents || !b.flag()? {
        return Ok(());
    }
    d.parent = true;
    let kind = b.u(2)?;
    d.temporal = b.flag()?;
    match kind {
        0 => {
            let device = b.ue(1)?;
            d.above = Some(device);
            if d.node.is_none() {
                d.node = Some((device, b.ue(5)?, b.ue(4)?));
            }
        }
        // A hash of the parent.
        1 | 2 => (0..kind * 8).try_for_each(|_| b.u(32).map(drop))?,
        _ => return Err(Stop::Bad("the unit names its parent in a way that is not known")),
    }
    Ok(())
}

pub fn data(b: &mut Bits, d: &mut Data, s: Stream, shapes: &Shapes) -> Res<()> {
    d.payload = b.u(5)?;
    if d.payload > BLOCK {
        return Err(Stop::Unsupported("the type of the payload is not known"));
    }
    let (many, format, parameters) = (b.flag()?, b.flag()?, b.flag()?);
    if s.indexed {
        return Err(Stop::Unsupported("the names of the tensors are numbers in a list that is not read"));
    }
    d.names = if many { names(b)? } else { alloc::vec![b.string()?] };
    if s.profile > 0 {
        place(b, d, s.parents)?;
    }
    if matches!(d.payload, 1 | BLOCK) && b.flag()? {
        d.book = Some(book(b)?);
    }
    if d.payload != RAW {
        d.dependent = b.flag()?;
    }
    if format {
        b.u(7)?;
    }
    if !parameters {
        return Err(Stop::Unsupported("the unit leaves out its parameters, and those of the model are not used"));
    }
    let (shape, flags) = (b.flag()?, b.flag()?);
    d.parameters = b.u(4)?;
    if d.parameters & 1 != 0 {
        return Err(Stop::Unsupported("tensors that are products of two are not supported"));
    }
    let dims = if shape {
        let n = b.ue(1)?;
        let n = b.count(n, MAX_DIMS, 8)?;
        (0..n).map(|_| b.ue(7)).collect::<Res<Vec<u64>>>()?
    } else {
        let given = d.names.first().and_then(|n| shapes.get(n)).cloned();
        given.ok_or(Stop::Unsupported("the shape is not in the file: it is that of the model which this updates (--shapes)"))?
    };
    let n = dims.len();
    let rows = dims.first().copied().unwrap_or(1);
    d.dims = Some(dims);
    if many && d.payload != BLOCK {
        return Err(Stop::Unsupported("several names for one tensor are not supported"));
    }
    if flags {
        d.flags = Some(b.u(8)?);
    }
    if n > 1 {
        if s.profile > 0 && b.ue(1)? != 0 {
            return Err(Stop::Unsupported("tensors whose first dimension was moved are not supported"));
        }
        d.order = b.u(4)?;
        if d.order > 0 {
            // Where the rows of blocks begin; the decoder reads them one after the other.
            let blocks = rows.saturating_add((4 << d.order) - 1) >> (2 + d.order);
            let n = b.count(blocks.saturating_sub(1), MAX_ENTRIES, 8)?;
            for i in 0..n {
                b.u(if d.dependent { 11 } else { 8 })?;
                if i == 0 { b.ue(11).map(drop)? } else { b.ie(7).map(drop)? }
            }
        }
    }
    b.align()
}

impl Data {
    /// The names' numbers in the order in which their values are coded: a block has its scales first, then the bias and the four of the
    /// normalization, and the weight at the end. None if there are not as many names as it says.
    pub fn coded(&self) -> Option<Vec<usize>> {
        if self.names.len() == 1 {
            return Some(alloc::vec![0]);
        }
        let (scale, normal, bias) = (self.parameters >> 1 & 1, self.parameters >> 2 & 1, self.parameters >> 3 & 1);
        let (scale, four) = (scale as usize, 4 * normal as usize);
        let mut out: Vec<usize> = (1..1 + scale).collect();
        out.extend((1 + scale + four..).take(bias as usize));
        out.extend(1 + scale..1 + scale + four);
        out.push(0);
        (out.len() == self.names.len()).then_some(out)
    }

    /// How many bytes the values have.
    pub fn total(&self) -> Res<u64> {
        let dims = self.dims.as_deref().unwrap_or(&[]);
        let Some(order) = self.coded() else { return Err(Stop::Bad("the block does not have as many names as tensors")) };
        let mut total = 0u64;
        for i in &order {
            let shape = if *i == 0 { dims } else { dims.get(..1).unwrap_or(&[]) };
            let n = shape.iter().try_fold(4u64, |n, d| n.checked_mul(*d)).and_then(|n| total.checked_add(n)).filter(|n| *n < 1 << 62);
            total = n.ok_or(Stop::Bad("the shape is too large"))?;
        }
        Ok(total)
    }
}
