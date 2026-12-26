//! DeepCABAC, the entropy coding of MPEG NNR (compressed neural networks), profiles 0 and 1: the payload of one data unit to the
//! values of its tensors.
//!
//! A port of the decoder of NNCodec (https://github.com/fraunhoferhhi/nncodec, commit 0e3dcd2961701572d253f175754c09952a4b44c7):
//! `DecLib/BinDecoder.cpp`, `DecLib/CABACDecoder.cpp`, `CommonLib/ContextModel.cpp`, `ContextModeler.cpp` and `Scan.h`. The rules of
//! profile 1 are those of nncodec2 (https://github.com/d-becking/nncodec2, commit 6274109aa84b283c0ed0bec055516234d2fe3c49), under
//! the same license, Copyright (c) 2019-2025. Those files carry this notice:
//
// The copyright in this software is being made available under the Clear BSD
// License, included below. No patent rights, trademark rights and/or
// other Intellectual Property Rights other than the copyrights concerning
// the Software are granted under this license.
//
// The Clear BSD License
//
// Copyright (c) 2019-2023, Fraunhofer-Gesellschaft zur Förderung der angewandten Forschung e.V. & The NNCodec Authors.
// All rights reserved.
//
// Redistribution and use in source and binary forms, with or without modification,
// are permitted (subject to the limitations in the disclaimer below) provided that
// the following conditions are met:
//
//      * Redistributions of source code must retain the above copyright notice,
//      this list of conditions and the following disclaimer.
//
//      * Redistributions in binary form must reproduce the above copyright
//      notice, this list of conditions and the following disclaimer in the
//      documentation and/or other materials provided with the distribution.
//
//      * Neither the name of the copyright holder nor the names of its
//      contributors may be used to endorse or promote products derived from this
//      software without specific prior written permission.
//
// NO EXPRESS OR IMPLIED LICENSES TO ANY PARTY'S PATENT RIGHTS ARE GRANTED BY
// THIS LICENSE. THIS SOFTWARE IS PROVIDED BY THE COPYRIGHT HOLDERS AND
// CONTRIBUTORS "AS IS" AND ANY EXPRESS OR IMPLIED WARRANTIES, INCLUDING, BUT NOT
// LIMITED TO, THE IMPLIED WARRANTIES OF MERCHANTABILITY AND FITNESS FOR A
// PARTICULAR PURPOSE ARE DISCLAIMED. IN NO EVENT SHALL THE COPYRIGHT HOLDER OR
// CONTRIBUTORS BE LIABLE FOR ANY DIRECT, INDIRECT, INCIDENTAL, SPECIAL,
// EXEMPLARY, OR CONSEQUENTIAL DAMAGES (INCLUDING, BUT NOT LIMITED TO,
// PROCUREMENT OF SUBSTITUTE GOODS OR SERVICES; LOSS OF USE, DATA, OR PROFITS; OR
// BUSINESS INTERRUPTION) HOWEVER CAUSED AND ON ANY THEORY OF LIABILITY, WHETHER
// IN CONTRACT, STRICT LIABILITY, OR TORT (INCLUDING NEGLIGENCE OR OTHERWISE)
// ARISING IN ANY WAY OUT OF THE USE OF THIS SOFTWARE, EVEN IF ADVISED OF THE
// POSSIBILITY OF SUCH DAMAGE.

#![no_std]
#![forbid(unsafe_code)]

extern crate alloc;

mod tables;

use alloc::vec;
use alloc::vec::Vec;
use pparse_codec::{Decoder, Error, Fault, Next, Out, Progress, Reader, malformed, put, put_bytes, truncated, unsupported};
use tables::{CURVE, SETS, WIDTH};

/// Output of one call, about.
const CHUNK: usize = 1 << 18;
/// Values of all tensors: zeros take next to no input.
const MAX_VALUES: u64 = 1 << 30;
/// Bytes of a row of blocks, which is held until it is complete.
const MAX_BLOCKS: u64 = 64 << 20;
/// Bits of a remainder's prefix; with more it is no `i32`.
const MAX_PREFIX: usize = 31;
/// With dependent quantization: the next state, by the state and whether the level is odd.
const NEXT: [[u8; 2]; 8] = [[0, 2], [7, 5], [1, 3], [6, 4], [2, 0], [5, 7], [3, 1], [4, 6]];

#[derive(Clone, Default)]
pub struct Params {
    /// Rows and columns.
    pub tensors: Vec<(u64, u64)>,
    /// Whether the values are `f32`, with a step size; else they are `i32`.
    pub quantized: bool,
    /// How many greater-than flags a level has.
    pub flags: usize,
    /// How many contexts of a remainder's prefix have a parameter: 32, or 31 as the test model of edition 2 writes it.
    pub shifts: usize,
    pub dependent: bool,
    /// 0 for rows, else blocks with a side of `4 << order`.
    pub order: u32,
    pub density: u32,
    pub parameter: i64,
    /// Of the last tensor, and which entry is for level 0.
    pub book: Option<(Vec<i64>, u64)>,
    pub profile: u32,
    /// The unit has a parent, whose values it changes.
    pub parent: bool,
    /// Of each tensor: the levels of the update before, as little endian `i32`.
    pub below: Option<Vec<Option<Vec<u8>>>>,
    /// Of each tensor: a byte for each value, not 0 where an earlier update changed it.
    pub history: Option<Vec<Option<Vec<u8>>>>,
    /// Give the levels instead of the values.
    pub levels: bool,
}

/// How likely a bit is: two states, and how fast they change.
#[derive(Clone, Copy, Default)]
struct Context {
    first: i32,
    sum: i32,
    shifts: [i32; 2],
}

fn context(set: usize) -> Context {
    let [a, b, sum, first] = SETS[set.min(SETS.len() - 1)];
    Context { first, sum, shifts: [a + 4, b] }
}

/// The arithmetic decoder.
#[derive(Clone, Default)]
struct Bins {
    at: usize,
    range: u32,
    value: u32,
    /// Bits until the next byte is needed, less 8.
    need: i32,
}

type Res<T> = Result<T, Error>;

impl Bins {
    fn byte(&mut self, data: &[u8]) -> Res<u32> {
        let b = data.get(self.at).ok_or(truncated("the data ends before the tensor does"))?;
        self.at += 1;
        Ok((*b).into())
    }

    fn bit(&mut self, data: &[u8], c: &mut Context) -> Res<bool> {
        let less = u32::from(WIDTH[((c.sum >> 7).unsigned_abs() + (self.range & 0xe0)) as usize & 255]);
        let mut range = self.range.wrapping_sub(less);
        let mut one = c.sum < 0;
        // The more probable symbol is 1 if the sum is not negative.
        one = !one;
        if self.value >= range << 7 {
            self.value -= range << 7;
            range = less;
            one = !one;
        }
        let shift = range.leading_zeros().saturating_sub(23);
        self.range = range << shift;
        self.value <<= shift;
        self.need += shift as i32;
        if self.need >= 0 {
            self.value = self.value.wrapping_add(self.byte(data)? << self.need);
            self.need -= 8;
        }
        let sign = if one { 1 } else { -1 };
        let mut second = c.sum - c.first * 16;
        c.first += sign * (CURVE[(16 + (sign * c.first >> 3)) as usize & 31] >> c.shifts[0]);
        second += sign * (CURVE[(16 + (sign * second >> 7)) as usize & 31] >> c.shifts[1]);
        c.sum = second + 16 * c.first;
        Ok(one)
    }

    /// Bits that are as likely 0 as 1.
    fn plain(&mut self, data: &[u8], count: usize) -> Res<u64> {
        let mut out = 0;
        for _ in 0..count {
            self.value <<= 1;
            self.need += 1;
            if self.need >= 0 {
                self.value = self.value.wrapping_add(self.byte(data)?);
                self.need = -8;
            }
            out <<= 1;
            if self.value >= self.range << 7 {
                self.value -= self.range << 7;
                out |= 1;
            }
        }
        Ok(out)
    }

    /// The bit and the stop bit at the end.
    fn end(&mut self, data: &[u8]) -> Res<()> {
        self.range -= 2;
        if self.value < self.range << 7 {
            return Err(malformed("there is no mark behind the last tensor"));
        }
        if u32::from(data[self.at - 1]) << (8 + self.need) & 0xff != 0x80 {
            return Err(malformed("there is no stop bit behind the last tensor"));
        }
        if self.at != data.len() { Err(malformed("bytes follow the last tensor")) } else { Ok(()) }
    }
}

/// The tensor that is being decoded.
#[derive(Clone, Default)]
struct Tensor {
    contexts: Vec<Context>,
    /// Their states at the beginning.
    initial: Vec<Context>,
    /// Rows of zeros.
    skipped: Option<Vec<u8>>,
    with_history: bool,
    /// Of quantization.
    step: f64,
    /// The next value, or with blocks the next row.
    at: u64,
    state: u8,
    /// Of the level before: 0 zero, 1 negative, 2 positive.
    previous: u8,
}

/// Where the contexts of each kind begin.
#[derive(Clone, Copy)]
struct Places {
    sign: usize,
    greater: usize,
    prefix: usize,
}

/// What does not change within a tensor.
struct Rules<'a> {
    p: &'a Params,
    places: Places,
    data: &'a [u8],
    below: Option<&'a [u8]>,
    history: Option<&'a [u8]>,
    /// Of the codebook: its length, and the entry for 0; the length is 0 if there is none.
    size: u64,
    zero: u64,
}

#[derive(Clone)]
pub struct DeepCabac {
    p: Params,
    index: usize,
    bins: Bins,
    tensor: Option<Tensor>,
}

/// 2^e.
fn power(e: i64) -> Option<f64> {
    match e {
        1024.. => None,
        -1022.. => Some(f64::from_bits(((e + 1023) as u64) << 52)),
        -1074.. => Some(f64::from_bits(1 << (e + 1074))),
        _ => Some(0.0),
    }
}

/// Whether the earlier values are as many as the tensors have.
fn fits(p: &Params) -> Res<()> {
    for (earlier, width) in [(&p.below, 4), (&p.history, 1)] {
        let Some(e) = earlier else { continue };
        let fits = e.len() == p.tensors.len() && e.iter().zip(&p.tensors).all(|(e, (r, c))| e.as_ref().is_none_or(|b| b.len() as u64 == r * c * width));
        if !fits {
            return Err(malformed("the earlier values are not as many as the tensors have"));
        }
    }
    Ok(())
}

impl DeepCabac {
    pub fn new(p: Params) -> Res<DeepCabac> {
        let total = p.tensors.iter().try_fold(0u64, |n, (r, c)| n.checked_add(r.checked_mul(*c)?));
        if total.is_none_or(|n| n > MAX_VALUES) {
            return Err((Fault::Limit, "the tensors have more values than are allowed"));
        }
        if p.flags > 256 || !(31..=32).contains(&p.shifts) || p.density > 24 || p.order > 16 || p.parameter.unsigned_abs() > 1 << 40 {
            return Err(unsupported("a parameter is not one that can be"));
        }
        if p.book.as_ref().is_some_and(|(b, zero)| *zero >= b.len() as u64) {
            return Err(malformed("the entry for zero is not in the codebook"));
        }
        fits(&p)?;
        if p.order > 0 && p.tensors.iter().any(|(r, c)| (4 << p.order).min(*r).saturating_mul(*c) * 4 > MAX_BLOCKS) {
            return Err((Fault::Limit, "a row of blocks is larger than is allowed"));
        }
        Ok(DeepCabac { p, index: 0, bins: Bins::default(), tensor: None })
    }

    /// Give it `below` and `history` when these are there later than the other parameters: before the first or the next piece of data.
    pub fn earlier(&mut self, below: Option<Vec<Option<Vec<u8>>>>, history: Option<Vec<Option<Vec<u8>>>>) -> Res<()> {
        (self.p.below, self.p.history) = (below, history);
        fits(&self.p)
    }

    fn places(&self) -> Places {
        let f = self.p.flags;
        if self.p.profile > 0 { Places { sign: 48, greater: 53, prefix: 53 + 4 * f } } else { Places { sign: 24, greater: 27, prefix: 27 + 2 * f } }
    }

    fn rules<'a>(&'a self, data: &'a [u8]) -> Rules<'a> {
        let new = self.p.profile > 0;
        let of = |e: &'a Option<Vec<Option<Vec<u8>>>>| e.as_ref().filter(|_| new).and_then(|e| e[self.index].as_deref());
        let book = self.p.book.as_ref().filter(|_| new && self.index + 1 == self.p.tensors.len());
        let (size, zero) = book.map_or((0, 0), |(b, zero)| (b.len() as u64, *zero));
        Rules { p: &self.p, places: self.places(), data, below: of(&self.p.below), history: of(&self.p.history), size, zero }
    }
}

impl Rules<'_> {
    fn one_sided(&self) -> bool {
        self.size > 0 && (self.zero == 0 || self.zero == self.size - 1)
    }

    /// What comes before the levels.
    fn begin(&self, bins: &mut Bins, (rows, columns): (u64, u64)) -> Res<Tensor> {
        let (p, data, Places { sign, greater, prefix }) = (self.p, self.data, self.places);
        let new = p.profile > 0;
        let mut t = Tensor::default();
        if p.quantized {
            let bits = 6 + p.density as usize;
            let v = bins.plain(data, bits)? as i64;
            let q = p.parameter + if v >> (bits - 1) != 0 { v - (1 << bits) } else { v };
            let unit = 1i64 << p.density;
            let scale = power((q >> p.density) - i64::from(p.density)).ok_or(malformed("the step size is too large"))?;
            t.step = (unit + (q & (unit - 1))) as f64 * scale;
        }
        let extra = prefix + 32;
        t.contexts = vec![context(0); extra + if new { 5 } else { 4 }];
        let chooser = extra + 2;
        if new && columns > 1 && rows > 1 && self.size != 1 {
            if p.parent {
                t.with_history = bins.plain(data, 1)? == 1;
                if t.with_history && self.history.is_none() {
                    return Err(unsupported("the contexts depend on earlier updates, which are not there (--earlier)"));
                }
            }
            if bins.plain(data, 1)? == 1 {
                let mut skipped = Vec::new();
                for _ in 0..rows {
                    skipped.push(bins.bit(data, &mut t.contexts[extra + 4])?.into());
                }
                t.skipped = Some(skipped);
            }
        }
        // A codebook limits the levels, so some contexts are never used.
        let limit = if self.size > 0 { Some(self.zero.max(self.size - 1 - self.zero)) } else { None };
        let under = |n: u64| limit.is_none_or(|l| n < l);
        let below = self.below.is_some();
        let mut set = |i: usize| -> Res<()> {
            let other = bins.bit(data, &mut t.contexts[chooser])?;
            t.contexts[i] = context(if other { 1 + bins.plain(data, 3)? as usize } else { 0 });
            Ok(())
        };
        if self.size != 1 {
            (0..if p.dependent { 24 } else { 3 }).try_for_each(&mut set)?;
        }
        if below {
            (24..if p.dependent { 40 } else { 26 }).try_for_each(&mut set)?;
        }
        if t.with_history {
            (40..if p.dependent { 48 } else { 41 }).try_for_each(&mut set)?;
        }
        if !self.one_sided() && self.size != 1 {
            (sign..sign + if below { 5 } else { 3 }).try_for_each(&mut set)?;
        }
        (0..2 * p.flags).filter(|i| under(*i as u64 / 2)).try_for_each(|i| set(greater + i))?;
        if below {
            // A level less than without one below.
            (0..2 * p.flags).filter(|i| under(*i as u64 / 2 + 1)).try_for_each(|i| set(greater + 2 * p.flags + i))?;
        }
        for i in 0..if new { 31 } else { p.shifts } {
            // The first remainder that the context is for.
            if under((p.flags as u64 + (2 << i)).saturating_sub(2)) {
                set(prefix + i)?;
            }
        }
        t.initial = t.contexts.clone();
        Ok(t)
    }

    /// The value at `position`: its level, before the codebook.
    fn level(&self, bins: &mut Bins, t: &mut Tensor, position: usize) -> Res<i32> {
        let (data, Places { sign, greater, prefix }, flags) = (self.data, self.places, self.p.flags);
        let under = self.below.and_then(|b| b.get(position * 4..position * 4 + 4)).map_or(0, |b| i32::from_le_bytes([b[0], b[1], b[2], b[3]]));
        let state = usize::from(t.state);
        let changed = t.with_history && self.history.is_some_and(|h| h[position] != 0);
        let some = if changed {
            40 + state
        } else if under != 0 {
            24 + 2 * state + usize::from(under.unsigned_abs() > 1)
        } else {
            3 * state + usize::from(t.previous)
        };
        let mut level = 0i64;
        if self.size != 1 && bins.bit(data, &mut t.contexts[some])? {
            let negative = if self.p.profile > 0 && self.one_sided() {
                self.zero > 0
            } else {
                let i = match under {
                    0 => usize::from(t.previous),
                    ..0 => 3,
                    _ => 4,
                };
                bins.bit(data, &mut t.contexts[sign + i])?
            };
            let (base, cut) = if under != 0 { (greater + 2 * flags, under.unsigned_abs() as usize) } else { (greater + usize::from(negative), flags) };
            let most = match self.size {
                0 => i64::MAX,
                _ if negative => self.zero as i64,
                n => (n - self.zero) as i64 - 1,
            };
            level = 1;
            if most > 1 {
                let mut more = flags == 0 || bins.bit(data, &mut t.contexts[base])?;
                let mut done = 1;
                while more && done < flags && most > level + 1 {
                    level += 1;
                    more = bins.bit(data, &mut t.contexts[base + 2 * done + usize::from(done > cut)])?;
                    done += 1;
                }
                if more && flags > 0 {
                    level += 1;
                    if most > level {
                        level += self.remainder(bins, &mut t.contexts[prefix..], most - level)?;
                    }
                }
            }
            // Dependent quantization doubles it. Test streams of the standard have levels above 2^30 (the variances of batch norms).
            if level > if self.p.dependent { 0x3fff_ffff } else { 0x7fff_ffff } {
                return Err(malformed("a level is no 32 bit number"));
            }
            if negative {
                level = -level;
            }
        }
        t.previous = match level {
            0 => 0,
            ..0 => 1,
            _ => 2,
        };
        if !self.p.dependent {
            return Ok(level as i32);
        }
        let odd = level & 1 != 0;
        let half = i64::from(t.state & 1);
        t.state = NEXT[state][usize::from(odd)];
        Ok((2 * level - level.signum() * half) as i32)
    }

    fn remainder(&self, bins: &mut Bins, contexts: &mut [Context], room: i64) -> Res<i64> {
        let (mut value, mut bits) = (0i64, 0);
        while bins.bit(self.data, &mut contexts[bits])? {
            value += 1 << bits;
            bits += 1;
            if bits > MAX_PREFIX {
                return Err(malformed("the prefix of a level is too long"));
            }
            if room < value + (1 << bits) {
                break;
            }
        }
        Ok(value + bins.plain(self.data, bits)? as i64)
    }

    /// Whether the row has only zeros; then the state is as behind them.
    fn skips(&self, t: &mut Tensor, row: u64, columns: u64) -> bool {
        if t.skipped.as_ref().is_none_or(|s| s[row as usize] == 0) {
            return false;
        }
        if self.p.dependent {
            // After four zeros each state is itself again.
            (0..columns % 4).for_each(|_| t.state = NEXT[usize::from(t.state)][0]);
        }
        true
    }

    /// The four bytes of a value.
    fn value(&self, t: &Tensor, level: i32, last: bool) -> Res<[u8; 4]> {
        if !self.p.quantized || self.p.levels {
            return Ok(level.to_le_bytes());
        }
        let v = match &self.p.book {
            Some((book, zero)) if last => {
                let i = usize::try_from(i64::from(level) + *zero as i64).ok();
                i.and_then(|i| book.get(i)).copied().ok_or(malformed("a level is not in the codebook"))?
            }
            _ => level.into(),
        };
        let v = (v as f64 * t.step) as f32;
        if v.is_infinite() { Err(malformed("a value is too large for its type")) } else { Ok(v.to_le_bytes()) }
    }

    /// Go on with a tensor; true at its end.
    fn go(&self, bins: &mut Bins, t: &mut Tensor, (rows, columns): (u64, u64), last: bool, out: &mut Out) -> Res<bool> {
        let begin = out.len();
        if self.p.order == 0 || rows <= 1 || columns <= 1 {
            while t.at < rows * columns {
                if out.len() - begin >= CHUNK {
                    return Ok(false);
                }
                let (row, column) = (t.at / columns, t.at % columns);
                if t.skipped.is_some() && column == 0 && self.skips(t, row, columns) {
                    t.skipped.as_mut().into_iter().for_each(|s| s[row as usize] = 2);
                }
                let level = match &t.skipped {
                    Some(s) if s[row as usize] != 0 => 0,
                    _ => self.level(bins, t, t.at as usize)?,
                };
                out.extend(&self.value(t, level, last)?);
                t.at += 1;
            }
            return Ok(true);
        }
        let side = 4u64 << self.p.order;
        while t.at < rows {
            if out.len() - begin >= CHUNK {
                return Ok(false);
            }
            let (top, bottom) = (t.at, (t.at + side).min(rows));
            // The writers of edition 2 leave the range alone if there is one row of blocks.
            if rows > side || (self.p.shifts == 32 && self.p.profile == 0) {
                bins.range = 256;
            }
            if top > 0 {
                for (c, i) in t.contexts.iter_mut().zip(&t.initial) {
                    (c.first, c.sum) = (i.first, i.sum);
                }
                t.previous = 0;
            }
            let mut levels = vec![0i32; ((bottom - top) * columns) as usize];
            for left in (0..columns).step_by(side as usize) {
                for row in top..bottom {
                    // Once for each block, but for the whole row.
                    if self.skips(t, row, columns) {
                        continue;
                    }
                    for column in left..(left + side).min(columns) {
                        levels[((row - top) * columns + column) as usize] = self.level(bins, t, (row * columns + column) as usize)?;
                    }
                }
            }
            for level in levels {
                out.extend(&self.value(t, level, last)?);
            }
            t.at = bottom;
        }
        Ok(true)
    }
}

impl Decoder for DeepCabac {
    fn decode(&mut self, data: &[u8], last: bool, out: &mut Out) -> Progress {
        // A unit is short, and its values lie in it in any order.
        if !last {
            return Ok((0, Next::More(data.len() + 1)));
        }
        let mut bins = self.bins.clone();
        if bins.at == 0 {
            let [a, b, ..] = data else { return Err(truncated("the data is shorter than two bytes")) };
            bins = Bins { at: 2, range: 510, value: u32::from(*a) << 8 | u32::from(*b), need: -8 };
        }
        if let Some(shape) = self.p.tensors.get(self.index).copied() {
            let before = self.tensor.take();
            let rules = self.rules(data);
            let mut t = match before {
                Some(t) => t,
                None => rules.begin(&mut bins, shape)?,
            };
            let done = rules.go(&mut bins, &mut t, shape, self.index + 1 == self.p.tensors.len(), out)?;
            if done {
                self.index += 1;
            } else {
                self.tensor = Some(t);
            }
            self.bins = bins;
            return Ok((0, Next::Again));
        }
        bins.end(data)?;
        Ok((data.len(), Next::Done))
    }

    fn save(&self, w: &mut Vec<u8>) {
        let b = &self.bins;
        for n in [self.index as u64, b.at as u64, b.range.into(), b.value.into(), (b.need + 8) as u64, self.tensor.is_some().into()] {
            put(w, n);
        }
        let Some(t) = &self.tensor else { return };
        for n in [t.with_history.into(), t.step.to_bits(), t.at, t.state.into(), t.previous.into(), t.skipped.is_some().into()] {
            put(w, n);
        }
        put_bytes(w, t.skipped.as_deref().unwrap_or(&[]));
        for c in t.contexts.iter().chain(&t.initial) {
            for n in [c.first, c.sum, c.shifts[0], c.shifts[1]] {
                w.extend_from_slice(&n.to_le_bytes());
            }
        }
    }

    fn load(&mut self, r: &mut Reader) -> Option<()> {
        self.index = r.size()?;
        self.bins = Bins { at: r.size()?, range: r.u64()? as u32, value: r.u64()? as u32, need: r.u64()? as i32 - 8 };
        self.tensor = None;
        if r.u64()? == 0 {
            return Some(());
        }
        let mut t = Tensor { with_history: r.u64()? == 1, step: f64::from_bits(r.u64()?), at: r.u64()?, state: r.u64()? as u8 & 7, previous: r.u64()? as u8, ..Tensor::default() };
        let some = r.u64()? == 1;
        t.skipped = Some(r.bytes()?.to_vec()).filter(|_| some);
        let n = self.places().prefix + if self.p.profile > 0 { 37 } else { 36 };
        for list in [&mut t.contexts, &mut t.initial] {
            for _ in 0..n {
                let mut int = || r.u32().map(|n| n as i32);
                list.push(Context { first: int()?, sum: int()?, shifts: [int()?, int()?] });
            }
        }
        self.tensor = Some(t);
        Some(())
    }
}
