//! The DeepCABAC codec plugin, for the data units of MPEG NNR. The output is the values of the tensors, one after the other.
//!
//! Params, of which the first five have to be there: `tensors`, a list of `[rows, columns]`; `quantized` (`f32` values, else `i32`);
//! `unary_flags`; `dependent`; `scan_order`; `qp_density` and `quantization_parameter`; `prefix_shifts` (32 or 31); `codebook` and
//! `codebook_zero`, for the last tensor; `profile`; `parent`; `levels` (give the `i32` levels
//! instead of the values).
//!
//! The first input is the data. The others are levels of earlier updates, and `below` and `history` say for what they are: `below` has for
//! each tensor the number of the input (from 1) with its levels in the update before, or null; `history` a list with the inputs that have
//! its levels in each earlier update.
//!
//! The programs that write profile 0 differ in `unary_flags` and `prefix_shifts`, and the data does not say which one it was. With `writer`: null
//! in the place of `prefix_shifts`, `unary_flags` is the number that the unit stores, and the first way of reading that ends where the data does is taken.
#![cfg_attr(target_arch = "wasm32", no_std)]
#![deny(unsafe_code)]

extern crate alloc;

use alloc::vec::Vec;
use pparse_codec::{Decoder, Next, Out, Progress, Reader, malformed, put};
use pparse_deepcabac::{DeepCabac, Params};
use pparse_sdk::cbor::Value;
use pparse_sdk::codec::Make;

/// What to add to the flags, and the shifts: NNCodec, and the test models of the standard's editions 1 and 2.
const WRITERS: [(usize, usize); 3] = [(0, 32), (1, 32), (1, 31)];

#[derive(Clone)]
pub struct Codec {
    /// Those that are possible.
    ways: Vec<DeepCabac>,
    /// The one that is tried or, if it is `known`, the right one.
    way: usize,
    known: bool,
    now: DeepCabac,
    /// How many values each tensor has.
    counts: Vec<u64>,
    /// The inputs with the levels of the update before, and of all earlier ones.
    below: Option<Vec<Option<usize>>>,
    history: Option<Vec<Vec<usize>>>,
}

impl Codec {
    fn take(&mut self, way: usize, known: bool) {
        if let Some(d) = self.ways.get(way) {
            (self.way, self.known, self.now) = (way, known, d.clone());
        }
    }
}

impl Decoder for Codec {
    fn decode(&mut self, data: &[u8], last: bool, out: &mut Out) -> Progress {
        if self.known || !last {
            return self.now.decode(data, last, out);
        }
        match self.now.decode(data, last, &mut Out::new()) {
            Ok((_, Next::Done)) => self.take(self.way, true),
            Ok(_) => {}
            Err(_) if self.way + 1 < self.ways.len() => self.take(self.way + 1, false),
            // Damaged data, or a writer that is not known: values read in a wrong way would look like values.
            Err(_) => return Err(malformed("the values are coded in none of the known ways, or damaged")),
        }
        Ok((0, Next::Pause))
    }
    fn save(&self, w: &mut Vec<u8>) {
        put(w, self.way as u64);
        put(w, self.known.into());
        self.now.save(w);
    }
    fn load(&mut self, r: &mut Reader) -> Option<()> {
        let (way, known) = (r.size()?, r.u64()? == 1);
        self.ways.get(way)?;
        self.take(way, known);
        self.now.load(r)
    }
}

fn int<T: TryFrom<i128>>(v: &Value) -> Option<T> {
    match v {
        Value::Int(n) => T::try_from(*n).ok(),
        Value::Bool(b) => T::try_from(i128::from(*b)).ok(),
        _ => None,
    }
}

fn list<T>(v: &Value, f: impl FnMut(&Value) -> Option<T>) -> Option<Vec<T>> {
    if let Value::List(l) = v { l.iter().map(f).collect() } else { None }
}

type Inputs = (Option<Vec<Option<usize>>>, Option<Vec<Vec<usize>>>);

/// The parameters, whether the writer is not known, and what the other inputs are for.
fn read(params: &[(Value, Value)]) -> Option<(Params, bool, Inputs)> {
    let mut p = Params { shifts: 32, ..Params::default() };
    let (mut below, mut history) = (None, None);
    let (mut book, mut zero, mut seen, mut unknown) = (None, 0, 0, false);
    for (k, v) in params {
        let Value::Text(k) = k else { return None };
        match *k {
            "tensors" => p.tensors = list(v, |t| if let Value::List(t) = t { Some((int(t.first()?)?, int(t.get(1)?)?)) } else { None })?,
            "quantized" => p.quantized = int::<u8>(v)? != 0,
            "unary_flags" => p.flags = int(v)?,
            "dependent" => p.dependent = int::<u8>(v)? != 0,
            "scan_order" => p.order = int(v)?,
            "qp_density" => p.density = int(v)?,
            "quantization_parameter" => p.parameter = int(v)?,
            "writer" if *v == Value::Null => unknown = true,
            "prefix_shifts" => p.shifts = int(v)?,
            "codebook" if *v == Value::Null => {}
            "codebook" => book = Some(list(v, int)?),
            "codebook_zero" if *v == Value::Null => {}
            "codebook_zero" => zero = int(v)?,
            "profile" => p.profile = int(v)?,
            "parent" => p.parent = int::<u8>(v)? != 0,
            "below" => below = Some(list(v, |v| if *v == Value::Null { Some(None) } else { int(v).map(Some) })?),
            "history" => history = Some(list(v, |v| list(v, int))?),
            "levels" => p.levels = int::<u8>(v)? != 0,
            _ => return None,
        }
        seen += u32::from(matches!(*k, "tensors" | "quantized" | "unary_flags" | "dependent" | "scan_order"));
    }
    p.book = book.map(|b| (b, zero));
    (seen == 5).then_some((p, unknown, (below, history)))
}

impl Make for Codec {
    fn make(params: &[(Value, Value)]) -> Result<Self, &'static str> {
        let (p, unknown, (below, history)) = read(params).ok_or("the parameters are not those of a data unit")?;
        let writers = if unknown { &WRITERS[..] } else { &[(0, p.shifts)][..] };
        let one = |(more, shifts): &(usize, usize)| DeepCabac::new(Params { flags: p.flags + more, shifts: *shifts, ..p.clone() }).map_err(|(_, why)| why);
        let ways = writers.iter().map(one).collect::<Result<Vec<_>, _>>()?;
        let now = ways.first().ok_or("there is no way to read it")?.clone();
        let counts = p.tensors.iter().map(|(r, c)| r * c).collect();
        Ok(Codec { ways, way: 0, known: !unknown, now, counts, below, history })
    }

    fn inputs(&mut self, more: Vec<Vec<u8>>) -> Result<(), &'static str> {
        const OTHER: &str = "an earlier update has another shape";
        let input = |i: usize| i.checked_sub(1).and_then(|i| more.get(i)).ok_or("the parameters name an input that is not there");
        let one = |i: &Option<usize>| i.map(|i| input(i).cloned()).transpose();
        let below = self.below.as_ref().map(|l| l.iter().map(one).collect::<Result<Vec<_>, _>>()).transpose()?;
        let mut history = None;
        if let Some(lists) = &self.history {
            let mut all = Vec::new();
            for (list, n) in lists.iter().zip(&self.counts) {
                let mut changed = alloc::vec![0u8; *n as usize];
                for i in list {
                    let levels = input(*i)?;
                    if levels.len() as u64 != 4 * n {
                        return Err(OTHER);
                    }
                    changed.iter_mut().zip(levels.chunks_exact(4)).for_each(|(c, l)| *c |= u8::from(l != [0; 4]));
                }
                all.push(Some(changed));
            }
            history = Some(all);
        }
        for d in self.ways.iter_mut().chain([&mut self.now]) {
            d.earlier(below.clone(), history.clone()).map_err(|_| OTHER)?;
        }
        Ok(())
    }
}

pparse_sdk::codec_plugin!(pparse_plugin_v1_deepcabac, "deepcabac", Codec, 4096);
