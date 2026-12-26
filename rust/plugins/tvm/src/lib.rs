//! The parser for what Apache TVM writes itself: parameters, programs of the Relax VM, and the list of modules in a compiled library.
//! Format notes: `packages/thirdparty_pparse/docs/formats/FORMAT-tvm.md`.
//!
//! The root is `{format, ...}`, and its children are arrays:
//!
//! * `params`: `"tensors"` of `tensor` `{name, dtype, shape}`, whose span is the data. Without a dtype, `{code, bits, lanes}` say what the type is;
//! * `vm` `{version, layout}`: `"functions"` of `function` `{name, kind, start, end, arguments, registers, parameters}`; `"scopes"` of `scope` `{constant, scope}`; `"constants"` of `tensor`, `int`, `float`,
//!   `string`, `shape` and `type`; `"instructions"` of `instruction` `{op, code, operands}`;
//! * `library`, what the symbol `__tvm_dev_mblob` stands for: `"modules"` of `module` `{kind}`, `"tensors"`, and `"graphs"` with the JSON of the graph executor. A module that is not of TVM's own ends the list, since
//!   nothing says how long it is.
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
const PARAMS: [u8; 8] = [0xb7, 0x9c, 0x04, 0x05, 0x4f, 0x8d, 0xe5, 0xf7];
const NDARRAY: [u8; 8] = [0x3f, 0xa1, 0xb4, 0x96, 0xf0, 0x40, 0x5e, 0xdd];
const VM: [u8; 8] = [0x1d, 0x15, 0x14, 0x42, 0x2f, 0xde, 0x25, 0xd2];
const VM2: [u8; 8] = [0x1e, 0x15, 0x14, 0x42, 0x2f, 0xde, 0x25, 0xd2];
const LONGEST: u64 = 1 << 20;
const MOST: u64 = 1024;

#[derive(Clone, Copy, PartialEq, Default)]
enum Phase {
    #[default]
    Start,
    /// Passes the names, to find where the tensors are.
    Names,
    Tensors,
    Functions,
    Scopes,
    Constants,
    Code,
    Instructions,
    Modules,
    /// The name of a module, after its tensors.
    Name,
    Done,
}

const PHASES: [Phase; 11] =
    [Phase::Start, Phase::Names, Phase::Tensors, Phase::Functions, Phase::Scopes, Phase::Constants, Phase::Code, Phase::Instructions, Phase::Modules, Phase::Name, Phase::Done];

#[derive(Default)]
struct St {
    lists: Lists,
    phase: Phase,
    at: u64,
    /// Where the next name is, and where the names begin.
    name: u64,
    names: u64,
    index: u64,
    count: u64,
    /// Modules that are left, in a library.
    modules: u64,
    layout: u64,
}

impl State for St {
    fn decode(v: &Value, _: Span) -> Option<St> {
        if *v == Value::Null {
            return Some(St::default());
        }
        let mut r = StateReader::new(v, "t")?;
        let mut n = || r.u64();
        Some(St { lists: Lists::after(n()?), phase: *PHASES.get(n()? as usize)?, at: n()?, name: n()?, names: n()?, index: n()?, count: n()?, modules: n()?, layout: n()? })
    }
    fn encode(&self, _: &mut Pool) -> PV {
        let phase = PHASES.iter().position(|p| *p == self.phase).unwrap_or(0) as u64;
        let mut out = vec![PV::Str("t")];
        out.extend([self.lists.count(), phase, self.at, self.name, self.names, self.index, self.count, self.modules, self.layout].map(PV::int));
        PV::List(out)
    }
}

/// What reads one field after the other.
struct Fields<'f, 'r> {
    f: &'f File<'r>,
    at: u64,
}

impl<'f> Fields<'f, '_> {
    fn n(&mut self, length: u64) -> Result<u64, Stop> {
        self.at += length;
        Ok(self.f.number(self.at - length, length, false)?)
    }
    fn i32(&mut self) -> Result<i64, Stop> {
        Ok(i64::from(self.n(4)? as u32 as i32))
    }
    fn i64(&mut self) -> Result<i64, Stop> {
        Ok(self.n(8)? as i64)
    }
    fn text(&mut self) -> Result<&'f [u8], Stop> {
        let n = self.n(8)?;
        if n > LONGEST {
            return Err(Stop::Bad(ErrorCode::Limit, "a text is longer than 1 MiB"));
        }
        self.at += n;
        Ok(self.f.around(self.at - n, n)?)
    }
    /// How many things follow, each of at least `least` bytes.
    fn count(&mut self, least: u64) -> Result<u64, Stop> {
        let n = self.n(8)?;
        self.f.has(self.at, n.checked_mul(least).ok_or(Miss::Cut)?)?;
        Ok(n)
    }
}

struct Tensor {
    value: Vec<(&'static str, PV)>,
    data: (u64, u64),
}

fn tensor(r: &mut Fields) -> Result<Tensor, Stop> {
    if r.f.around(r.at, 8)? != NDARRAY {
        return bad("there is no tensor where one should be");
    }
    r.at += 16;
    let (device, _, rank) = (r.i32()?, r.i32()?, r.i32()?);
    let (code, bits, lanes) = (r.n(1)?, r.n(1)?, r.n(2)?);
    if device != 1 || !(0..=MOST as i64).contains(&rank) || bits == 0 || lanes == 0 {
        return bad("the header of a tensor is damaged");
    }
    let shape = (0..rank).map(|_| r.i64()).collect::<Result<Vec<_>, _>>()?;
    let length = r.i64()?;
    if length < 0 || shape.iter().any(|n| *n < 0) {
        return bad("the shape or the size of a tensor is damaged");
    }
    let data = (r.at, length as u64);
    r.f.has(data.0, data.1)?;
    r.at += data.1;
    let dtype = match (code, bits, lanes) {
        (0, 4, 1) => "I4",
        (0, 8, 1) => "I8",
        (0, 16, 1) => "I16",
        (0, 32, 1) => "I32",
        (0, 64, 1) => "I64",
        (1, 1, 1) | (6, 8, 1) => "BOOL",
        (1, 8, 1) => "U8",
        (1, 16, 1) => "U16",
        (1, 32, 1) => "U32",
        (1, 64, 1) => "U64",
        (2, 16, 1) => "F16",
        (2, 32, 1) => "F32",
        (2, 64, 1) => "F64",
        (4, 16, 1) => "BF16",
        (5, 64, 1) => "C64",
        (5, 128, 1) => "C128",
        _ => "",
    };
    let mut value = vec![("dtype", if dtype.is_empty() { PV::Null } else { PV::Str(dtype) }), ("shape", PV::List(shape.iter().map(|n| PV::Int((*n).into())).collect()))];
    if dtype.is_empty() {
        value.extend([("code", PV::int(code)), ("bits", PV::int(bits)), ("lanes", PV::int(lanes))]);
    }
    Ok(Tensor { value, data })
}

fn named(name: PV, mut rest: Vec<(&'static str, PV)>) -> PV {
    rest.insert(0, ("name", name));
    PV::map(rest)
}

impl St {
    /// The next phase, which has this many records.
    fn to(&mut self, phase: Phase, count: u64, at: u64) {
        (self.phase, self.count, self.index, self.at) = (phase, count, 0, at);
    }

    fn start(&mut self, f: &File, out: &mut Out) -> Result<(), Stop> {
        let mut r = Fields { f, at: 8 };
        let magic = f.around(0, 8)?;
        if magic == PARAMS {
            if r.n(8)? != 0 {
                return bad("the header of the parameters is damaged");
            }
            let n = r.count(8)?;
            out.root(PV::map(vec![("format", PV::Str("params"))]));
            self.lists.add(out, PV::Str("tensors"));
            (self.names, self.name) = (r.at, r.at);
            self.to(Phase::Names, n, r.at);
        } else if magic == VM || magic == VM2 {
            let layout = if magic == VM { 1 } else { 2 };
            let version = r.text()?;
            let known = version == b"0.14";
            let functions = if known { r.count(52)? } else { 0 };
            let value = vec![("format", PV::Str("vm")), ("version", out.text(version)), ("layout", PV::int(layout))];
            out.root(PV::map(value));
            if !known {
                return unsupported("only programs of version 0.14 of the VM are read");
            }
            for name in ["functions", "scopes", "constants", "instructions"] {
                self.lists.add(out, PV::Str(name));
            }
            self.layout = layout;
            self.to(Phase::Functions, functions, r.at);
        } else {
            r.at = 0;
            let (length, modules) = (r.n(8)?, r.n(8)?);
            if length < 8 || modules > (length - 8) / 8 {
                return bad("the file begins as nothing that TVM writes");
            }
            f.has(8, length)?;
            out.root(PV::map(vec![("format", PV::Str("library"))]));
            for name in ["modules", "tensors", "graphs"] {
                self.lists.add(out, PV::Str(name));
            }
            self.modules = modules;
            self.to(Phase::Modules, 0, r.at);
        }
        Ok(())
    }

    fn module(&mut self, f: &File, out: &mut Out) -> Result<(), Stop> {
        if self.modules == 0 {
            self.phase = Phase::Done;
            return Ok(());
        }
        let mut r = Fields { f, at: self.at };
        let kind = r.text()?;
        match kind {
            b"GraphExecutorFactory" => {
                let n = r.n(8)?;
                let graph = (r.at, n);
                f.has(graph.0, n)?;
                r.at += n;
                let count = r.count(8)?;
                let to = self.lists.at(out, 2);
                out.open(to, "json", "", graph);
                (self.names, self.name) = (r.at + 8, r.at + 8);
                // The number of names is that of the tensors.
                if r.n(8)? != count {
                    return bad("there are not as many names as tensors");
                }
                self.to(Phase::Names, count, r.at);
                return Ok(());
            }
            b"_lib" | b"_import_tree" => {
                let mut v = vec![("kind", out.text(kind))];
                if kind == b"_import_tree" {
                    for name in ["rows", "children"] {
                        let n = r.count(8)?;
                        if n > 1 << 16 {
                            return Err(Stop::Bad(ErrorCode::Limit, "there are more than 65536 modules"));
                        }
                        v.push((name, PV::List((0..n).map(|_| r.n(8).map(PV::int)).collect::<Result<_, _>>()?)));
                    }
                }
                let to = self.lists.at(out, 0);
                out.add(to, "module", Some((self.at, r.at - self.at)), PV::map(v));
                self.modules -= 1;
                self.at = r.at;
            }
            _ => {
                let to = self.lists.at(out, 0);
                let v = PV::map(vec![("kind", out.text(kind))]);
                let node = out.add(to, "module", Some((self.at, f.end().saturating_sub(self.at))), v);
                out.error(node, ErrorCode::Unsupported, "a module of this kind is not read, nor what is after it");
                self.phase = Phase::Done;
            }
        }
        Ok(())
    }

    fn constant(&mut self, f: &File, out: &mut Out) -> Result<(), Stop> {
        let mut r = Fields { f, at: self.at };
        let name = digits(self.index);
        let from = r.at + 4;
        let (kind, value, data) = match r.i32()? {
            70 => {
                let t = tensor(&mut r)?;
                ("tensor", named(out.text(&name), t.value), t.data)
            }
            1 => ("int", PV::Int(r.i64()?.into()), (from, 8)),
            3 => ("float", PV::Float64(r.n(8)?), (from, 8)),
            5 => ("type", PV::map(vec![("code", PV::int(r.n(1)?)), ("bits", PV::int(r.n(1)?)), ("lanes", PV::int(r.n(2)?))]), (from, 4)),
            65 => {
                let text = r.text()?;
                ("string", out.text(text), (from + 8, text.len() as u64))
            }
            69 => {
                let n = r.count(8)?;
                if n > MOST {
                    return Err(Stop::Bad(ErrorCode::Limit, "a shape has more than 1024 dimensions"));
                }
                ("shape", PV::List((0..n).map(|_| r.i64().map(|n| PV::Int(n.into()))).collect::<Result<_, _>>()?), (from + 8, 8 * n))
            }
            _ => return unsupported("there is a constant of a kind that is not known"),
        };
        let to = self.lists.at(out, 2);
        out.add(to, kind, Some(data), value);
        self.at = r.at;
        self.index += 1;
        Ok(())
    }

    fn instruction(&mut self, f: &File, out: &mut Out) -> Result<(), Stop> {
        let (i, words) = (self.index, self.at + 8 * self.count + 8);
        let total = f.number(words - 8, 8, false)?;
        let at = |i: u64| f.number(self.at + 8 * i, 8, false);
        let (from, to) = (at(i)?, if i + 1 < self.count { at(i + 1)? } else { total });
        if i == 0 && from != 0 || from >= to || to > total || to - from > 1 << 16 {
            return bad("the places of the instructions are damaged");
        }
        let mut r = Fields { f, at: words + 8 * from };
        let code = r.i64()?;
        let operands = (from + 1..to).map(|_| r.i64()).collect::<Result<Vec<_>, _>>()?;
        let op = match code {
            1 => "Call",
            2 => "Ret",
            3 => "Goto",
            4 => "If",
            _ => "",
        };
        let v = vec![("op", if op.is_empty() { PV::Null } else { PV::Str(op) }), ("code", PV::Int(code.into())), ("operands", PV::List(operands.iter().map(|n| PV::Int((*n).into())).collect()))];
        let list = self.lists.at(out, 3);
        out.add(list, "instruction", Some((words + 8 * from, 8 * (to - from))), PV::map(v));
        self.index += 1;
        Ok(())
    }
}

impl Walk for St {
    const CUT: &'static str = "the file ends before what is in it";

    fn begin(&mut self) {
        self.lists.begin();
    }

    fn next(&mut self, f: &File, out: &mut Out) -> Result<bool, Stop> {
        let mut r = Fields { f, at: self.at };
        let over = self.index >= self.count;
        match self.phase {
            Phase::Start => self.start(f, out)?,
            Phase::Names if over => {
                let mut at = self.at;
                if self.modules == 0 {
                    if r.count(40)? != self.count {
                        return bad("there are not as many names as tensors");
                    }
                    at = r.at;
                }
                self.to(Phase::Tensors, self.count, at);
            }
            Phase::Names => {
                r.text()?;
                self.at = r.at;
                self.index += 1;
            }
            Phase::Tensors if over => self.phase = if self.modules > 0 { Phase::Name } else { Phase::Done },
            Phase::Tensors => {
                let mut names = Fields { f, at: self.name };
                let name = names.text()?;
                let t = tensor(&mut r)?;
                let value = named(out.text(name), t.value);
                let to = self.lists.at(out, u64::from(self.modules > 0));
                out.add(to, "tensor", Some(t.data), value);
                (self.name, self.at) = (names.at, r.at);
                self.index += 1;
            }
            Phase::Functions if over => {
                let n = if self.layout == 2 { r.count(16)? } else { 0 };
                self.to(Phase::Scopes, n, r.at);
            }
            Phase::Functions => {
                let kind = r.i32()?;
                let name = r.text()?;
                let numbers = [r.i64()?, r.i64()?, r.i64()?, r.i64()?];
                let n = r.count(8)?;
                if n > 1 << 14 {
                    return Err(Stop::Bad(ErrorCode::Limit, "a function has more than 16384 parameters"));
                }
                let names = (0..n).map(|_| r.text()).collect::<Result<Vec<_>, _>>()?;
                let mut v = vec![("name", out.text(name)), ("kind", PV::Int(kind.into()))];
                v.extend(["start", "end", "arguments", "registers"].into_iter().zip(numbers.map(|n| PV::Int(n.into()))));
                v.push(("parameters", PV::List(names.into_iter().map(|n| out.text(n)).collect())));
                let to = self.lists.at(out, 0);
                out.add(to, "function", Some((self.at, r.at - self.at)), PV::map(v));
                self.at = r.at;
                self.index += 1;
            }
            Phase::Scopes if over => {
                let n = r.count(4)?;
                self.to(Phase::Constants, n, r.at);
            }
            Phase::Scopes => {
                let constant = r.i64()?;
                let scope = r.text()?;
                let v = vec![("constant", PV::Int(constant.into())), ("scope", out.text(scope))];
                let to = self.lists.at(out, 1);
                out.add(to, "scope", Some((self.at, r.at - self.at)), PV::map(v));
                self.at = r.at;
                self.index += 1;
            }
            Phase::Constants if over => self.to(Phase::Code, 0, self.at),
            Phase::Constants => self.constant(f, out)?,
            Phase::Code => {
                let n = r.count(8)?;
                let at = r.at;
                r.at += 8 * n;
                r.count(8)?;
                self.to(Phase::Instructions, n, at);
            }
            Phase::Instructions if over => {
                r.at += 8 * self.count;
                self.at = r.at + 8 + 8 * r.n(8)?;
                self.phase = Phase::Done;
            }
            Phase::Instructions => self.instruction(f, out)?,
            Phase::Modules => self.module(f, out)?,
            Phase::Name => {
                let name = r.text()?;
                let v = vec![("kind", PV::Str("GraphExecutorFactory")), ("name", out.text(name))];
                let to = self.lists.at(out, 0);
                out.add(to, "module", None, PV::map(v));
                self.modules -= 1;
                self.to(Phase::Modules, 0, r.at);
            }
            Phase::Done => return Ok(true),
        }
        Ok(false)
    }

    fn length(&self, _: u64) -> u64 {
        self.at
    }
}

const FIRST: [(u64, &[u8]); 3] = [(0, &PARAMS), (0, &VM), (0, &VM2)];

#[derive(Default)]
pub struct Tvm(Walker<St>);

impl Plugin for Tvm {
    fn manifest() -> Manifest<'static> {
        Manifest {
            id: "tvm",
            version: "0.1.0",
            kind: Kind::Native,
            abi_version: 1,
            architecture: None,
            roles: vec![Role::Parser],
            identification: Identification {
                extensions: vec![".ro"],
                magic: FIRST.to_vec(),
                rank: Rank::Structure,
                supersedes: vec![],
                load_policy: LoadPolicy::Full,
                claims: vec![],
                container: Some(Container { enumerates: true, random_access: false }),
            },
            profiles: vec![],
            unipath_drivers: vec!["ns+tvm"],
            value_layout_cddl: None,
            runtime_requirements: vec![],
            inputs: 1,
            takes: vec![],
        }
    }

    fn new() -> Self {
        Tvm::default()
    }

    fn probe(&mut self, _name: &str, input: &Input) -> Probe {
        probe_head(input, 16, |b| Probe::Is(b.starts_with(&PARAMS) && b.get(8..16).is_none_or(|r| r == [0; 8]) || b.starts_with(&VM) || b.starts_with(&VM2)))
    }

    fn step<'a>(&'a mut self, input: &'a Input<'a>) -> Output<'a> {
        self.0.step(input)
    }
}

export_plugin!(pparse_plugin_v1_tvm, Tvm);
