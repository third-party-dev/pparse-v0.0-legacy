//! The parser for arrays of ND4J, which hold the parameters of a model of Deeplearning4j (`coefficients.bin`, `updaterState.bin`).
//! Format notes: `packages/thirdparty_pparse/docs/formats/FORMAT-dl4j.md`.
//!
//! The root is `{allocation, shape_type, strides}`, with one `tensor` `{name, dtype, type, shape, count, order}`, whose span is the data, big endian. An array has no name, so it is always `data`. `order` is `c` or `f`, for the
//! first dimension that changes last or first. `type` is ND4J's name; `dtype` is null if it is a type without a size here.
#![cfg_attr(target_arch = "wasm32", no_std)]
#![deny(unsafe_code)]

extern crate alloc;

use alloc::vec;
use alloc::vec::Vec;
use pparse_sdk::cbor::Value;
use pparse_sdk::live::State;
use pparse_sdk::msg::*;
use pparse_sdk::pool::*;
use pparse_sdk::reads::Miss;
use pparse_sdk::walk::*;
use pparse_sdk::{Plugin, Probe, export_plugin};
/// How the memory was got. The first three write their lengths with 32 bits.
const MODES: [&[u8]; 5] = [b"DIRECT", b"HEAP", b"JAVACPP", b"LONG_SHAPE", b"MIXED_DATA_TYPES"];
const TYPES: [(&[u8], &str, u64); 13] = [
    (b"FLOAT", "F32", 4), (b"DOUBLE", "F64", 8), (b"HALF", "F16", 2), (b"BFLOAT16", "BF16", 2), (b"INT", "I32", 4), (b"LONG", "I64", 8), (b"SHORT", "I16", 2), (b"BYTE", "I8", 1), (b"UBYTE", "U8", 1),
    (b"UINT16", "U16", 2), (b"UINT32", "U32", 4), (b"UINT64", "U64", 8), (b"BOOL", "BOOL", 1),
];
const MOST: u64 = 32;

#[derive(Default)]
struct St {
    end: u64,
}

impl State for St {
    fn decode(v: &Value, _: Span) -> Option<St> {
        if *v == Value::Null {
            return Some(St::default());
        }
        let mut r = StateReader::new(v, "j")?;
        Some(St { end: r.u64()? })
    }
    fn encode(&self, _: &mut Pool) -> PV {
        PV::List(vec![PV::Str("j"), PV::int(self.end)])
    }
}

/// The header of a buffer: the mode, the number of elements, the type, and where the elements are.
fn buffer<'f>(f: &'f File, at: u64) -> Result<(&'f [u8], u64, &'f [u8], u64), Stop> {
    let text = |at: u64| -> Result<&'f [u8], Stop> {
        let n = f.number(at, 2, true)?;
        if n > 64 { bad("a name in the header is too long") } else { Ok(f.around(at + 2, n)?) }
    };
    let mode = text(at)?;
    let Some(i) = MODES.iter().position(|m| *m == mode) else { return bad("the array does not begin as one of ND4J") };
    let (at, width) = (at + 2 + mode.len() as u64, if i < 3 { 4 } else { 8 });
    let count = f.number(at, width, true)?;
    if count >> (8 * width - 1) != 0 {
        return bad("the number of elements is negative");
    }
    let kind = text(at + width)?;
    Ok((mode, count, kind, at + width + 2 + kind.len() as u64))
}

impl Walk for St {
    const CUT: &'static str = "the file ends inside the array";

    fn next(&mut self, f: &File, out: &mut Out) -> Result<bool, Stop> {
        if self.end > 0 {
            return Ok(true);
        }
        let (mode, count, shape_type, at) = buffer(f, 0)?;
        let width = match shape_type {
            b"INT" => 4,
            b"LONG" => 8,
            _ => return bad("the shape has no type that it can have"),
        };
        if !(4..=2 * MOST + 4).contains(&count) {
            return bad("the shape has a length that it cannot have");
        }
        let shift = 64 - 8 * width as u32;
        let info = (0..count).map(|i| f.number(at + i * width, width, true).map(|n| (n << shift) as i64 >> shift)).collect::<Result<Vec<_>, _>>()?;
        let rank = info[0] as usize;
        let order = info[count as usize - 1];
        if info[0] < 0 || count != 2 * info[0] as u64 + 4 || !matches!(order, 0x63 | 0x66) || info[1..=rank].iter().any(|n| *n < 0) {
            return bad("the shape is damaged");
        }
        let (_, n, kind, data) = buffer(f, at + count * width)?;
        let known = TYPES.iter().find(|t| t.0 == kind);
        let length = match known {
            Some(t) => n.checked_mul(t.2).ok_or(Miss::Cut)?,
            None => f.end() - data,
        };
        f.has(data, length)?;
        let list = |v: &[i64]| PV::List(v.iter().map(|n| PV::Int((*n).into())).collect());
        let root = vec![("allocation", out.text(mode)), ("shape_type", out.text(shape_type)), ("strides", list(&info[1 + rank..1 + 2 * rank]))];
        out.root(PV::map(root));
        let v = vec![
            ("name", PV::Str("data")), ("dtype", known.map_or(PV::Null, |t| PV::Str(t.1))), ("type", out.text(kind)), ("shape", list(&info[1..=rank])), ("count", PV::int(n)),
            ("order", PV::Str(if order == 0x63 { "c" } else { "f" })),
        ];
        let node = out.add(NodeTarget::SelfNode, "tensor", Some((data, length)), PV::map(v));
        if known.is_none() {
            out.error(node, ErrorCode::Unsupported, "elements of this type are not known");
        }
        self.end = data + length;
        Ok(false)
    }

    fn length(&self, _: u64) -> u64 {
        self.end
    }
}

fn look(b: &[u8]) -> bool {
    MODES.iter().any(|m| {
        let at = 2 + m.len() + if m.len() < 8 { 4 } else { 8 };
        b.starts_with(&[0, m.len() as u8]) && b[2..].starts_with(m) && b.get(at..).is_some_and(|t| t.starts_with(b"\0\x03INT") || t.starts_with(b"\0\x04LONG"))
    })
}

const FIRST: [(u64, &[u8]); 5] = [(0, b"\0\x06DIRECT"), (0, b"\0\x04HEAP"), (0, b"\0\x07JAVACPP"), (0, b"\0\x0aLONG_SHAPE"), (0, b"\0\x10MIXED_DATA_TYPES")];

#[derive(Default)]
pub struct Nd4j(Walker<St>);

impl Plugin for Nd4j {
    fn manifest() -> Manifest<'static> {
        Manifest {
            id: "nd4j",
            version: "0.1.0",
            kind: Kind::Native,
            abi_version: 1,
            architecture: None,
            roles: vec![Role::Parser],
            identification: Identification {
                extensions: vec![],
                magic: FIRST.to_vec(),
                rank: Rank::Structure,
                supersedes: vec![],
                load_policy: LoadPolicy::Full,
                claims: vec![],
                container: Some(Container { enumerates: true, random_access: false }),
            },
            profiles: vec![],
            unipath_drivers: vec!["ns+nd4j"],
            value_layout_cddl: None,
            runtime_requirements: vec![],
            inputs: 1,
            takes: vec![],
        }
    }

    fn new() -> Self {
        Nd4j::default()
    }

    fn probe(&mut self, _name: &str, input: &Input) -> Probe {
        probe_head(input, 64, |b| Probe::Is(look(b)))
    }

    fn step<'a>(&'a mut self, input: &'a Input<'a>) -> Output<'a> {
        self.0.step(input)
    }
}

export_plugin!(pparse_plugin_v1_nd4j, Nd4j);
