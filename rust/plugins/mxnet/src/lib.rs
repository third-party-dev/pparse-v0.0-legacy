//! The parser for the arrays of MXNet (`.params`, `.nd`): a list of arrays, dense or sparse, and after them their names.
//! Format notes: `packages/thirdparty_pparse/docs/formats/FORMAT-mxnet.md`.
//!
//! The root is `{count}`. Each array is a `tensor` child, `{name, index, version, storage, dtype, shape, stored_shape, device, device_id, nbytes}`, whose span is its data; one of a file without
//! names has its number as its name. The indices of a sparse array are its `index` children, `{name, dtype, shape, nbytes}`. An array that was never made is a `none` child.
//! The names are at the end, so there is nothing before the parser has found it.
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

const MAGIC: [u8; 16] = [0x12, 1, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0];
/// The first four bytes of an array, from its first version on. Older ones begin with the number of dimensions.
const V1: u64 = 0xF993_FAC8;
const V3: u64 = V1 + 2;
const MAX_RANK: u64 = 1024;
const MAX_NAME: u64 = 1 << 20;
const TYPES: [(&str, u64); 13] =
    [("F32", 4), ("F64", 8), ("F16", 2), ("U8", 1), ("I32", 4), ("I8", 1), ("I64", 8), ("BOOL", 1), ("I16", 2), ("U16", 2), ("U32", 4), ("U64", 8), ("BF16", 2)];
/// How an array is stored, and what its indices are.
const STORAGE: [(&str, &[&str]); 3] = [("dense", &[]), ("row_sparse", &["indices"]), ("csr", &["indptr", "indices"])];

/// `at`: the next array. `name`: where the next name is; 0 while the parser looks for the end of the arrays.
#[derive(Default)]
struct St {
    at: u64,
    count: u64,
    done: u64,
    name: u64,
    names: u64,
}

impl State for St {
    fn decode(v: &Value, _: Span) -> Option<St> {
        if *v == Value::Null {
            return Some(St::default());
        }
        let mut r = StateReader::new(v, "m")?;
        Some(St { at: r.u64()?, count: r.u64()?, done: r.u64()?, name: r.u64()?, names: r.u64()? })
    }
    fn encode(&self, _: &mut Pool) -> PV {
        PV::List(vec![PV::Str("m"), PV::int(self.at), PV::int(self.count), PV::int(self.done), PV::int(self.name), PV::int(self.names)])
    }
}

struct Part {
    dtype: &'static str,
    shape: Vec<i64>,
    nbytes: u64,
}

struct Array {
    version: u64,
    storage: usize,
    shape: Vec<i64>,
    device: (i32, i32),
    /// The numbers, and then the indices. Without any there is no array.
    parts: Vec<Part>,
    data: u64,
    end: u64,
}

/// A shape with its number of dimensions before it, and where it ends. -1 dimensions are none.
fn shape(f: &File, at: u64) -> Result<(Option<Vec<i64>>, u64), Stop> {
    let rank = f.i32(at)?;
    if rank == -1 {
        return Ok((None, at + 4));
    }
    let Some(rank) = u64::try_from(rank).ok().filter(|n| *n <= MAX_RANK) else {
        return bad("the number of dimensions cannot be right");
    };
    Ok((Some(f.get(at + 4, 8 * rank)?.as_chunks::<8>().0.iter().map(|c| i64::from_le_bytes(*c)).collect()), at + 4 + 8 * rank))
}

fn part(dtype: i32, shape: Vec<i64>) -> Result<Part, Stop> {
    let Some((dtype, width)) = usize::try_from(dtype).ok().and_then(|n| TYPES.get(n)) else {
        return unsupported("nothing says how large an element of this type is");
    };
    match shape.iter().try_fold(*width, |n, d| n.checked_mul(u64::try_from(*d).ok()?)).filter(|n| *n < 1 << 62) {
        Some(nbytes) => Ok(Part { dtype, shape, nbytes }),
        None => bad("the dimensions of an array cannot be right"),
    }
}

fn array(f: &File, start: u64) -> Result<Array, Stop> {
    f.near(start, 4, 4096)?;
    let first = f.u32(start)?;
    let version = if (V1..=V3).contains(&first) { first - V1 + 1 } else { 0 };
    let (mut at, mut storage, mut stored) = (start + 4, 0, None);
    if version >= 2 {
        let n = f.u32(at)?;
        if n > 2 || (version == 3 && n != 0) {
            return unsupported("nothing says how an array is stored in this way");
        }
        (storage, at) = (n as usize, at + 4);
        if storage > 0 {
            (stored, at) = shape(f, at)?;
        }
    }
    let dims = if version > 0 {
        let (found, next) = shape(f, at)?;
        at = next;
        found
    } else if first > MAX_RANK {
        return bad("the number of dimensions cannot be right");
    } else {
        at += 4 * first;
        Some(f.get(start + 4, 4 * first)?.as_chunks::<4>().0.iter().map(|c| u32::from_le_bytes(*c).into()).collect())
    };
    // Only from version 3 on an array can have no dimensions and be one.
    let none = match &dims {
        Some(d) => (d.is_empty() && version < 3) || (version == 3 && d.contains(&-1)),
        None => true,
    };
    let mut out = Array { version, storage, shape: dims.unwrap_or_default(), device: (0, 0), parts: Vec::new(), data: at, end: at };
    if none {
        return Ok(out);
    }
    out.device = (f.i32(at)?, f.i32(at + 4)?);
    let dtype = f.i32(at + 8)?;
    at += 12;
    if storage > 0 && stored.is_none() {
        return bad("a sparse array does not say how many numbers it has");
    }
    out.parts.push(part(dtype, stored.unwrap_or_else(|| out.shape.clone()))?);
    for _ in STORAGE[storage].1 {
        let dtype = f.i32(at)?;
        let (Some(dims), next) = shape(f, at + 4)? else {
            return bad("the indices of an array have no shape");
        };
        out.parts.push(part(dtype, dims)?);
        at = next;
    }
    out.data = at;
    out.end = out.parts.iter().fold(at, |n, p| n.saturating_add(p.nbytes));
    f.has(at, out.end - at)?;
    Ok(out)
}

impl Array {
    fn add(self, out: &mut Out, name: PV, index: u64, start: u64) {
        let ints = |v: &[i64]| PV::List(v.iter().map(|n| PV::Int((*n).into())).collect());
        let mut value = vec![("name", name), ("index", PV::int(index)), ("version", PV::int(self.version))];
        let Some(first) = self.parts.first() else {
            out.add(NodeTarget::SelfNode, "none", Some((start, self.end - start)), PV::map(value));
            return;
        };
        let (storage, roles) = STORAGE[self.storage];
        value.extend([("storage", PV::Str(storage)), ("dtype", PV::Str(first.dtype)), ("shape", ints(&self.shape))]);
        if self.storage > 0 {
            value.push(("stored_shape", ints(&first.shape)));
        }
        value.extend([("device", PV::Int(self.device.0.into())), ("device_id", PV::Int(self.device.1.into())), ("nbytes", PV::int(first.nbytes))]);
        let node = out.add(NodeTarget::SelfNode, "tensor", Some((self.data, first.nbytes)), PV::map(value));
        let mut at = self.data + first.nbytes;
        for (p, role) in self.parts[1..].iter().zip(roles) {
            out.add(node, "index", Some((at, p.nbytes)), PV::map(vec![("name", PV::Str(role)), ("dtype", PV::Str(p.dtype)), ("shape", ints(&p.shape)), ("nbytes", PV::int(p.nbytes))]));
            at += p.nbytes;
        }
    }
}

impl Walk for St {
    const CUT: &'static str = "the file ends inside an array or before the names";

    fn next(&mut self, f: &File, out: &mut Out) -> Result<bool, Stop> {
        if self.at == 0 {
            if f.get(0, 16)? != MAGIC {
                return bad("it does not begin as a list of arrays");
            }
            self.count = f.u64(16)?;
            f.has(24, self.count.saturating_mul(4).saturating_add(8))?;
            out.root(PV::map(vec![("count", PV::int(self.count))]));
            self.at = 24;
        } else if self.name == 0 && self.done < self.count {
            (self.at, self.done) = (array(f, self.at)?.end, self.done + 1);
        } else if self.name == 0 {
            let names = f.u64(self.at)?;
            if names != 0 && names != self.count {
                return bad("there are not as many names as arrays");
            }
            f.has(self.at + 8, names.saturating_mul(8))?;
            *self = St { at: 24, count: self.count, done: 0, name: self.at + 8, names };
        } else if self.done < self.count {
            let found = array(f, self.at)?;
            let (name, next) = if self.names > 0 {
                let n = f.u64(self.name)?;
                if n > MAX_NAME {
                    return bad("a name is too long");
                }
                (out.text(f.get(self.name + 8, n)?), self.name + 8 + n)
            } else {
                (out.text(&digits(self.done)), self.name)
            };
            let (start, end) = (self.at, found.end);
            found.add(out, name, self.done, start);
            (self.at, self.name, self.done) = (end, next, self.done + 1);
        } else {
            let left = f.end().saturating_sub(self.name);
            if left > 0 {
                out.add(NodeTarget::SelfNode, "rest", Some((self.name, left)), PV::Null);
            }
            return Ok(true);
        }
        Ok(false)
    }
}

#[derive(Default)]
pub struct Mxnet(Walker<St>);

impl Plugin for Mxnet {
    fn manifest() -> Manifest<'static> {
        Manifest {
            id: "mxnet",
            version: "0.1.0",
            kind: Kind::Native,
            abi_version: 1,
            architecture: None,
            roles: vec![Role::Parser],
            identification: Identification {
                extensions: vec![".params", ".nd"],
                magic: vec![(0, &MAGIC)],
                rank: Rank::Structure,
                supersedes: vec![],
                load_policy: LoadPolicy::Full,
                claims: vec![],
                container: Some(Container { enumerates: true, random_access: false }),
            },
            profiles: vec![],
            unipath_drivers: vec!["ns+mxnet"],
            value_layout_cddl: None,
            runtime_requirements: vec![],
            inputs: 1,
            takes: vec![],
        }
    }

    fn new() -> Self {
        Mxnet::default()
    }

    fn probe(&mut self, _name: &str, input: &Input) -> Probe {
        probe_head(input, 16, |b| Probe::Is(b == MAGIC))
    }

    fn step<'a>(&'a mut self, input: &'a Input<'a>) -> Output<'a> {
        self.0.step(input)
    }
}

export_plugin!(pparse_plugin_v1_mxnet, Mxnet);
