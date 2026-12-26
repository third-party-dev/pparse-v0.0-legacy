//! The parser for models of Unity's Barracuda (`.nn`), versions 16 to 20.
//! Format notes: `packages/thirdparty_pparse/docs/formats/FORMAT-barracuda.md`.
//!
//! The root is `{version, inputs, outputs, memories, layer_count}`. Each layer is a `layer` child, `{name, type, activation, pads, strides, pool, axis, alpha, beta, inputs, tensors}`, with the numbers that
//! the format has for types and activations; `tensors` are `{name, shape, offset, itemsize, length}`, counted in elements from the start of the weights. After the layers come the `weights`, one child
//! `{name, dtype, itemsize}`, and `about`, `{ir_source, ir_version, producer_name, warnings, metadata}`.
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

const MAX_STRING: u64 = 1 << 20;
const MAX_LIST: u64 = 1 << 16;
const MAX_LAYERS: u64 = 1 << 20;
const MAX_ELEMENTS: u64 = 1 << 48;

/// `elements`: how many the weights have to have. `width`: the size of one, if a tensor has said that.
#[derive(Default)]
struct St {
    at: u64,
    version: u64,
    layers: u64,
    done: u64,
    elements: u64,
    width: u64,
}

impl State for St {
    fn decode(v: &Value, _: Span) -> Option<St> {
        if *v == Value::Null {
            return Some(St::default());
        }
        let mut r = StateReader::new(v, "b")?;
        Some(St { at: r.u64()?, version: r.u64()?, layers: r.u64()?, done: r.u64()?, elements: r.u64()?, width: r.u64()? })
    }
    fn encode(&self, _: &mut Pool) -> PV {
        PV::List(vec![PV::Str("b"), PV::int(self.at), PV::int(self.version), PV::int(self.layers), PV::int(self.done), PV::int(self.elements), PV::int(self.width)])
    }
}

/// Reads one thing after another.
struct Cur<'f, 'r> {
    f: &'f File<'r>,
    at: u64,
}

impl Cur<'_, '_> {
    fn count(&mut self, most: u64) -> Result<u64, Stop> {
        let n = self.f.u32(self.at)?;
        if n > most {
            return bad("a list or a text is too long");
        }
        self.at += 4;
        Ok(n)
    }
    /// The length is in units of UTF-16, and the text in UTF-8.
    fn text(&mut self, out: &mut Out) -> Result<PV, Stop> {
        let units = self.count(MAX_STRING)?;
        let b = self.f.up_to(self.at, 3 * units)?;
        let (mut found, mut end) = (0, 0);
        for c in b {
            // A byte that goes on with a character adds nothing, and the first of four bytes adds two.
            let n = if c & 0xC0 == 0x80 { 0 } else { 1 + u64::from(*c >= 0xF0) };
            if found >= units && n > 0 {
                break;
            }
            (found, end) = (found + n, end + 1);
        }
        if found < units {
            return Err(Stop::Miss(match self.f.get(self.at, 3 * units) {
                Err(m) => m,
                Ok(_) => return bad("a text is not UTF-8"),
            }));
        }
        // The file can end inside the last character.
        if end == b.len() && core::str::from_utf8(b).is_err_and(|e| e.error_len().is_none()) {
            self.f.get(self.at, end as u64 + 1)?;
        }
        let text = out.text(&b[..end]);
        self.at += end as u64;
        Ok(text)
    }
    fn texts(&mut self, out: &mut Out) -> Result<PV, Stop> {
        let n = self.count(MAX_LIST)?;
        (0..n).map(|_| self.text(out)).collect::<Result<_, _>>().map(PV::List)
    }
    fn int(&mut self) -> Result<PV, Stop> {
        self.at += 4;
        Ok(PV::Int(self.f.i32(self.at - 4)?.into()))
    }
    fn float(&mut self) -> Result<PV, Stop> {
        self.at += 4;
        Ok(PV::Float32(self.f.u32(self.at - 4)? as u32))
    }
    fn ints(&mut self) -> Result<PV, Stop> {
        let n = self.count(MAX_LIST)?;
        let list = self.f.get(self.at, 4 * n)?.as_chunks::<4>().0.iter().map(|c| PV::Int(i32::from_le_bytes(*c).into())).collect();
        self.at += 4 * n;
        Ok(PV::List(list))
    }
}

impl St {
    fn header(&mut self, f: &File, out: &mut Out) -> Result<(), Stop> {
        let raw = f.u64(0)? as i64;
        let version = raw.rem_euclid(0xFF) as u64;
        if !(16..=20).contains(&version) {
            return unsupported("the version is not one from 16 to 20");
        }
        let mut c = Cur { f, at: 8 };
        let mut value = vec![("version", PV::int(version))];
        if raw != version as i64 {
            value.push(("version_word", PV::Int(raw.into())));
        }
        let n = c.count(MAX_LIST)?;
        let inputs = (0..n).map(|_| Ok(PV::map(vec![("name", c.text(out)?), ("shape", c.ints()?)]))).collect::<Result<_, Stop>>()?;
        let outputs = c.texts(out)?;
        let n = c.count(MAX_LIST)?;
        let memories = (0..n).map(|_| Ok(PV::map(vec![("shape", c.ints()?), ("input", c.text(out)?), ("output", c.text(out)?)]))).collect::<Result<_, Stop>>()?;
        let layers = c.count(MAX_LAYERS)?;
        value.extend([("inputs", PV::List(inputs)), ("outputs", outputs), ("memories", PV::List(memories)), ("layer_count", PV::int(layers))]);
        out.root(PV::map(value));
        *self = St { at: c.at, version, layers, ..St::default() };
        Ok(())
    }

    fn layer(&mut self, f: &File, out: &mut Out) -> Result<(), Stop> {
        f.near(self.at, 4, 4096)?;
        let mut c = Cur { f, at: self.at };
        let (name, kind, activation) = (c.text(out)?, c.int()?, c.int()?);
        // Two lists that are always empty.
        (c.ints()?, c.ints()?);
        let (pads, strides, pool) = (c.ints()?, c.ints()?, c.ints()?);
        let (axis, alpha, beta) = (c.int()?, c.float()?, c.float()?);
        c.ints()?;
        let inputs = c.texts(out)?;
        let (mut tensors, mut elements, mut width) = (Vec::new(), self.elements, self.width);
        for _ in 0..c.count(MAX_LIST)? {
            let (name, shape) = (c.text(out)?, c.ints()?);
            let (offset, size, length) = (f.u64(c.at)?, f.u32(c.at + 8)?, f.u32(c.at + 12)?);
            c.at += 16;
            if ![1, 2, 4, 8].contains(&size) || length > i32::MAX as u64 || offset >= MAX_ELEMENTS {
                return bad("the place of a tensor cannot be right");
            }
            if self.version < 20 && width != 0 && width != size {
                return bad("the elements of two tensors do not have the same size");
            }
            (elements, width) = (elements.max(offset + length), size);
            tensors.push(PV::map(vec![("name", name), ("shape", shape), ("offset", PV::int(offset)), ("itemsize", PV::int(size)), ("length", PV::int(length))]));
        }
        let value = vec![
            ("name", name),
            ("type", kind),
            ("activation", activation),
            ("pads", pads),
            ("strides", strides),
            ("pool", pool),
            ("axis", axis),
            ("alpha", alpha),
            ("beta", beta),
            ("inputs", inputs),
            ("tensors", PV::List(tensors)),
        ];
        out.add(NodeTarget::SelfNode, "layer", Some((self.at, c.at - self.at)), PV::map(value));
        (self.at, self.done, self.elements, self.width) = (c.at, self.done + 1, elements, width);
        Ok(())
    }

    /// From version 19 on there are 1 to 16 bytes before the weights, up to a multiple of 16.
    fn weights(&mut self, f: &File, out: &mut Out) -> Result<(), Stop> {
        let (mut at, mut width) = (self.at, if self.width == 0 { 4 } else { self.width });
        if self.version >= 20 {
            width = match f.u32(at)? {
                0 => 4,
                1 => 2,
                _ => return unsupported("nothing says how large an element of this type is"),
            };
            at += 4;
        }
        if self.version >= 19 {
            at += 16 - at % 16;
        }
        let size = self.elements * width;
        f.has(at, size)?;
        let mut value = vec![("name", PV::Str("weights"))];
        if width == 2 || width == 4 {
            value.push(("dtype", PV::Str(if width == 2 { "F16" } else { "F32" })));
        }
        value.push(("itemsize", PV::int(width)));
        out.add(NodeTarget::SelfNode, "weights", Some((at, size)), PV::map(value));
        (self.at, self.done) = (at + size, self.done + 1);
        Ok(())
    }

    fn about(&mut self, f: &File, out: &mut Out) -> Result<(), Stop> {
        let mut c = Cur { f, at: self.at };
        if self.version >= 18 && self.at < f.end() {
            let mut value = vec![("ir_source", c.text(out)?), ("ir_version", c.text(out)?), ("producer_name", c.text(out)?)];
            for name in ["warnings", "metadata"] {
                let n = c.count(MAX_LIST)?;
                value.push((name, PV::List((0..n).map(|_| Ok(PV::List(vec![c.text(out)?, c.text(out)?]))).collect::<Result<_, Stop>>()?)));
            }
            out.add(NodeTarget::SelfNode, "about", Some((self.at, c.at - self.at)), PV::map(value));
        }
        let left = f.end().saturating_sub(c.at);
        if left > 0 {
            out.add(NodeTarget::SelfNode, "rest", Some((c.at, left)), PV::Null);
        }
        Ok(())
    }
}

impl Walk for St {
    const CUT: &'static str = "the file ends inside a layer or the weights";

    fn next(&mut self, f: &File, out: &mut Out) -> Result<bool, Stop> {
        if self.version == 0 {
            self.header(f, out)?;
        } else if self.done < self.layers {
            self.layer(f, out)?;
        } else if self.done == self.layers {
            self.weights(f, out)?;
        } else {
            return self.about(f, out).map(|()| true);
        }
        Ok(false)
    }
}

/// The version, and then the first input: a name and a shape.
fn is(b: &[u8]) -> bool {
    let word = |at: usize| b.get(at..).and_then(|b| b.first_chunk::<4>()).map_or(u32::MAX, |c| u32::from_le_bytes(*c)) as usize;
    let (version, inputs, length) = (word(0), word(8), word(12));
    let name = b.get(16..).and_then(|b| b.get(..length));
    (16..=20).contains(&(version % 0xFF)) && version < 1 << 16 && word(4) == 0 && (1..=1024).contains(&inputs) && name.is_some_and(|n| !n.is_empty() && n.iter().all(|c| (b' '..=b'~').contains(c)))
        && (1..=8).contains(&word(16 + length))
}

#[derive(Default)]
pub struct Barracuda(Walker<St>);

impl Plugin for Barracuda {
    fn manifest() -> Manifest<'static> {
        Manifest {
            id: "barracuda",
            version: "0.1.0",
            kind: Kind::Native,
            abi_version: 1,
            architecture: None,
            roles: vec![Role::Parser],
            identification: Identification {
                extensions: vec![".nn"],
                magic: vec![],
                rank: Rank::Structure,
                supersedes: vec![],
                load_policy: LoadPolicy::Full,
                claims: vec![],
                container: Some(Container { enumerates: true, random_access: false }),
            },
            profiles: vec![],
            unipath_drivers: vec!["ns+barracuda"],
            value_layout_cddl: None,
            runtime_requirements: vec![],
            inputs: 1,
            takes: vec![],
        }
    }

    fn new() -> Self {
        Barracuda::default()
    }

    fn probe(&mut self, _name: &str, input: &Input) -> Probe {
        probe_head(input, 2048, |b| Probe::Is(is(b)))
    }

    fn step<'a>(&'a mut self, input: &'a Input<'a>) -> Output<'a> {
        self.0.step(input)
    }
}

export_plugin!(pparse_plugin_v1_barracuda, Barracuda);
