//! The parser for networks of NNabla for its C runtime (NNB, versions 2 and 3).
//! Format notes: `packages/thirdparty_pparse/docs/formats/FORMAT-nnabla.md`.
//!
//! The root is `{version, api_level, byte_order}`, and its children are arrays:
//!
//! * `"variables"`: `variable` `{name, shape, dtype, fp_pos}`, and `buffer` if it has no data; the span is its data. The name is its number;
//! * `"functions"`: `function` `{name, type_id, type, implementation, inputs, outputs, arguments}`; inputs and outputs are numbers of variables. The names of the arguments are from `table.txt`, which was made from the
//!   schema of NNabla's exporter; those of a function that is not in it, or has others, are only a span, `argument_bytes`;
//! * `"buffers"`: `int`, the size of each; `"inputs"` and `"outputs"`: `int`, the numbers of variables.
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
/// For each type of function: number, name, code of the arguments, the level it is there from, and the arguments, with the choices of those that are an enumeration. The code has a letter for each
/// argument: `i`, `f` and `B` are numbers and `iI` a list. `-` has none, `?` is not known, and the names of `*` are not.
const TABLE: &str = include_str!("table.txt");
const HEADER: u64 = 56;
const LISTS: [&str; 5] = ["buffers", "variables", "functions", "inputs", "outputs"];
/// The order in which they are in the tree, by their place in the header.
const ORDER: [usize; 5] = [1, 2, 0, 3, 4];
const DTYPES: [(&str, u64); 4] = [("F32", 32), ("I16", 16), ("I8", 8), ("SIGN", 1)];
const BATCH: u64 = 16;

#[derive(Default)]
struct St {
    lists: Lists,
    /// Which list is next, and which of its items.
    phase: u64,
    index: u64,
}

impl State for St {
    fn decode(v: &Value, _: Span) -> Option<St> {
        if *v == Value::Null {
            return Some(St::default());
        }
        let mut r = StateReader::new(v, "n")?;
        Some(St { lists: Lists::after(r.u64()?), phase: r.u64()?, index: r.u64()? })
    }
    fn encode(&self, _: &mut Pool) -> PV {
        PV::List(vec![PV::Str("n"), PV::int(self.lists.count()), PV::int(self.phase), PV::int(self.index)])
    }
}

struct Places<'f, 'r> {
    f: &'f File<'r>,
    big: bool,
    version: u64,
    api: u64,
    lists: [(u64, u64); 5],
    /// How many places the table of memory has, and how long what they are in is.
    count: u64,
    size: u64,
}

fn header(at: &impl Fn(usize) -> u64) -> Option<([(u64, u64); 5], u64, u64)> {
    let (count, size) = (at(12), at(13));
    let lists: [(u64, u64); 5] = core::array::from_fn(|i| (at(2 + 2 * i), at(3 + 2 * i)));
    let fits = matches!(at(0), 2 | 3) && (1..5000).contains(&at(1)) && (1..=1_000_000).contains(&count) && size % 4 == 0;
    (fits && lists.iter().all(|(n, i)| *n <= size / 4 && *i < count)).then_some((lists, count, size))
}

fn word(b: &[u8], i: usize, big: bool) -> u64 {
    let w = [b[4 * i], b[4 * i + 1], b[4 * i + 2], b[4 * i + 3]];
    u64::from(if big { u32::from_be_bytes(w) } else { u32::from_le_bytes(w) })
}

fn signed(n: u64) -> i64 {
    i64::from(n as u32 as i32)
}

impl<'f, 'r> Places<'f, 'r> {
    fn open(f: &'f File<'r>) -> Result<Self, Stop> {
        let b = f.around(0, HEADER)?;
        let big = !matches!(b[0], 2 | 3);
        let Some((lists, count, size)) = header(&|i| word(b, i, big)) else { return bad("the header does not fit NNB") };
        Ok(Places { f, big, version: word(b, 0, big), api: word(b, 1, big), lists, count, size })
    }
    fn n(&self, at: u64) -> Result<u64, Stop> {
        Ok(self.f.number(at, 4, self.big)?)
    }
    /// Where the memory with this number is, and how long: up to the next place that is another one.
    fn memory(&self, index: u64) -> Result<(u64, u64), Stop> {
        if index >= self.count {
            return bad("something is at a place that is not in the table of memory");
        }
        let at = self.n(HEADER + 4 * index)?;
        let mut end = self.size;
        for i in index + 1..self.count.min(index + 4096) {
            let next = self.n(HEADER + 4 * i)?;
            if next != at {
                end = next;
                break;
            }
        }
        if at % 4 != 0 || at > end || end > self.size {
            return bad("the table of memory is not in order");
        }
        Ok((HEADER + 4 * self.count + at, end - at))
    }
    fn array(&self, count: u64, index: u64) -> Result<Vec<u64>, Stop> {
        let (at, room) = self.memory(index)?;
        if count > room / 4 || count > 1 << 16 {
            return bad("a list is longer than its memory");
        }
        (0..count).map(|i| self.n(at + 4 * i)).collect()
    }
    fn item(&self, list: usize, i: u64) -> Result<u64, Stop> {
        let (count, index) = self.lists[list];
        let (at, room) = self.memory(index)?;
        if count > room / 4 {
            return bad("a list is longer than its memory");
        }
        self.n(at + 4 * i)
    }
}

fn numbers(v: &[u64]) -> PV {
    PV::List(v.iter().map(|n| PV::Int(signed(*n).into())).collect())
}

/// The arguments by the table: names and values, and what is wrong with them.
fn arguments(e: &Places, out: &mut Out, op: u64, at: u64, room: u64) -> Result<(Vec<(PV, PV)>, Option<&'static str>, bool), Stop> {
    let mut row = TABLE.lines().map(|l| l.split(' ')).find(|r| r.clone().next().and_then(|n| n.parse().ok()) == Some(op));
    let mut next = || row.as_mut().and_then(|r| r.next());
    let (_, _, code, level) = (next(), next(), next().unwrap_or("?"), next().and_then(|n| n.parse::<u64>().ok()));
    let known = code == "-" || code.bytes().all(|c| b"iIBf".contains(&c));
    if !known {
        return Ok((Vec::new(), (room > 0).then_some("the arguments of this function are not known"), false));
    }
    let (mut values, mut wrong, mut used, mut letters) = (Vec::new(), None, 0u64, code.bytes().filter(|c| *c != b'-').peekable());
    let mut named = true;
    while let Some(c) = letters.next() {
        let list = c == b'i' && letters.next_if_eq(&b'I').is_some();
        let name = if named { next() } else { None }.filter(|n| *n != "*");
        named = name.is_some();
        let width = if c == b'B' { 1 } else { 4 };
        used = used.next_multiple_of(width);
        if used + width * (1 + u64::from(list)) > room {
            return Ok((Vec::new(), Some("the arguments of this function need more bytes than it has"), false));
        }
        let n = e.f.number(at + used, width, e.big)?;
        let (name, choices) = name.map_or((None, None), |n| n.split_once('=').map_or((Some(n), None), |(n, c)| (Some(n), Some(c))));
        let value = if list {
            let index = e.n(at + used + 4)?;
            match e.array(n, index) {
                Ok(v) => numbers(&v),
                Err(Stop::Bad(..)) => {
                    wrong = Some("an argument is a list that is not in its memory");
                    PV::Null
                }
                Err(miss) => return Err(miss),
            }
        } else if let Some(choices) = choices {
            match choices.split('|').nth(n as usize) {
                Some(c) => PV::Str(c),
                None => {
                    wrong = Some("an argument is none of the choices");
                    PV::int(n)
                }
            }
        } else {
            match c {
                b'f' => PV::Float32(n as u32),
                b'B' if n < 2 => PV::Bool(n == 1),
                b'B' => PV::int(n),
                _ => PV::Int(signed(n).into()),
            }
        };
        used += width * (1 + u64::from(list));
        let place = values.len() as u64;
        values.push((name.map_or_else(|| out.text(&[b"arg", &digits(place)[..]].concat()), PV::Str), value));
    }
    if room - used > 3 {
        wrong = Some("there are bytes after the arguments");
    } else if level.is_some_and(|l| l > e.api) {
        wrong = Some("this function is newer than the level that the file says");
    }
    Ok((values, wrong, true))
}

impl St {
    fn variable(&mut self, e: &Places, out: &mut Out, i: u64) -> Result<(), Stop> {
        let (at, room) = e.memory(e.item(1, i)?)?;
        if room < 20 {
            return bad("a variable is longer than its memory");
        }
        let (id, rank, dims, dtype, data) = (e.n(at)?, e.n(at + 4)?, e.n(at + 8)?, e.f.number(at + 12, 1, false)?, signed(e.n(at + 16)?));
        if id != i || rank > 64 {
            return bad("a variable does not have its number, or more than 64 dimensions");
        }
        let shape = e.array(rank, dims)?;
        let name = digits(i);
        let known = DTYPES.get(dtype as usize & 15);
        let count = shape.iter().try_fold(1u64, |a, n| a.checked_mul(*n));
        let mut place = None;
        let mut wrong = None;
        if let Ok(index) = u64::try_from(data) {
            let (from, room) = e.memory(index)?;
            match (known, count.and_then(|n| n.checked_mul(known.map_or(1, |k| k.1)))) {
                (Some(_), Some(bits)) if bits.div_ceil(8) <= room => {
                    e.f.has(from, bits.div_ceil(8))?;
                    place = Some((from, bits.div_ceil(8)));
                }
                (None, _) => wrong = Some((ErrorCode::Unsupported, "numbers of this type are not known")),
                _ => wrong = Some((ErrorCode::Malformed, "its data is longer than its memory")),
            }
        }
        let mut v = vec![("name", out.text(&name)), ("shape", PV::List(shape.iter().map(|n| PV::int(*n)).collect())), ("dtype", known.map_or(PV::int(dtype & 15), |k| PV::Str(k.0))), ("fp_pos", PV::int(dtype >> 4))];
        if data < 0 {
            v.push(("buffer", PV::Int(i128::from(-data - 1))));
        }
        let list = self.lists.at(out, 0);
        let node = out.add(list, "variable", place, PV::map(v));
        if let Some((code, m)) = wrong {
            out.error(node, code, m);
        }
        Ok(())
    }

    fn function(&mut self, e: &Places, out: &mut Out, i: u64) -> Result<(), Stop> {
        let (at, room) = e.memory(e.item(2, i)?)?;
        if room < 20 {
            return bad("a function is longer than its memory");
        }
        let (op, implementation) = (e.f.number(at, 2, e.big)?, e.f.number(at + 2, 2, e.big)?);
        let reads = e.array(e.n(at + 4)?, e.n(at + 8)?)?;
        let writes = e.array(e.n(at + 12)?, e.n(at + 16)?)?;
        if reads.iter().chain(&writes).any(|n| *n >= e.lists[1].0) {
            return bad("a function uses a variable that is not there");
        }
        let room = room - 20;
        let (values, wrong, read) = arguments(e, out, op, at + 20, room)?;
        e.f.has(at, 20 + room)?;
        let name = digits(i);
        let kind = TABLE.lines().find_map(|l| {
            let mut r = l.split(' ');
            (r.next()?.parse() == Ok(op)).then(|| r.next())?
        });
        let mut v = vec![("name", out.text(&name)), ("type_id", PV::int(op)), ("type", kind.map_or(PV::Null, PV::Str)), ("implementation", PV::int(implementation)), ("inputs", numbers(&reads)), ("outputs", numbers(&writes))];
        if read {
            v.push(("arguments", PV::Map(values)));
        } else if room > 0 {
            v.push(("argument_bytes", PV::Span(out.place(at + 20, room))));
        }
        let list = self.lists.at(out, 1);
        let node = out.add(list, "function", Some((at, 20 + room)), PV::map(v));
        if let Some(m) = wrong {
            out.error(node, if read { ErrorCode::Malformed } else { ErrorCode::Unsupported }, m);
        }
        Ok(())
    }
}

impl Walk for St {
    const CUT: &'static str = "the file ends before what its table of memory says";

    fn begin(&mut self) {
        self.lists.begin();
    }

    fn next(&mut self, f: &File, out: &mut Out) -> Result<bool, Stop> {
        let e = Places::open(f)?;
        if self.lists.count() == 0 {
            out.root(PV::map(vec![("version", PV::int(e.version)), ("api_level", PV::int(e.api)), ("byte_order", PV::Str(if e.big { "big" } else { "little" }))]));
            for i in ORDER {
                self.lists.add(out, PV::Str(LISTS[i]));
            }
            return Ok(false);
        }
        let Some(list) = ORDER.get(self.phase as usize).copied() else {
            f.has(0, HEADER + 4 * e.count + e.size)?;
            return Ok(true);
        };
        let count = e.lists[list].0;
        if self.index >= count {
            (self.phase, self.index) = (self.phase + 1, 0);
            return Ok(false);
        }
        match list {
            1 => self.variable(&e, out, self.index)?,
            2 => self.function(&e, out, self.index)?,
            _ => {
                let end = count.min(self.index + BATCH);
                let items = (self.index..end).map(|i| e.item(list, i)).collect::<Result<Vec<_>, _>>()?;
                if list > 2 && items.iter().any(|n| *n >= e.lists[1].0) {
                    return bad("the network uses a variable that is not there");
                }
                let to = self.lists.at(out, self.phase);
                for n in items {
                    out.add(to, "int", None, PV::int(n));
                }
                self.index = end - 1;
            }
        }
        self.index += 1;
        Ok(false)
    }

    fn length(&self, whole: u64) -> u64 {
        whole
    }
}

/// The length of the file is that of its parts, and the table of memory begins with 0.
fn look(b: &[u8], size: u64) -> Probe {
    if b.len() < 60 {
        return Probe::Is(false);
    }
    Probe::Is([false, true].into_iter().any(|big| {
        header(&|i| word(b, i, big)).is_some_and(|(_, count, length)| HEADER + 4 * count + length == size && word(b, 14, big) == 0)
    }))
}

#[derive(Default)]
pub struct Nnb(Walker<St>);

impl Plugin for Nnb {
    fn manifest() -> Manifest<'static> {
        Manifest {
            id: "nnb",
            version: "0.1.0",
            kind: Kind::Native,
            abi_version: 1,
            architecture: None,
            roles: vec![Role::Parser],
            identification: Identification {
                extensions: vec![".nnb"],
                magic: vec![(0, &[2, 0, 0, 0]), (0, &[3, 0, 0, 0]), (0, &[0, 0, 0, 2]), (0, &[0, 0, 0, 3])],
                rank: Rank::Structure,
                supersedes: vec![],
                load_policy: LoadPolicy::Full,
                claims: vec![],
                container: Some(Container { enumerates: true, random_access: false }),
            },
            profiles: vec![],
            unipath_drivers: vec!["ns+nnb"],
            value_layout_cddl: None,
            runtime_requirements: vec![],
            inputs: 1,
            takes: vec![],
        }
    }

    fn new() -> Self {
        Nnb::default()
    }

    fn probe(&mut self, _name: &str, input: &Input) -> Probe {
        probe_head(input, 60, |b| look(b, input.span.length))
    }

    fn step<'a>(&'a mut self, input: &'a Input<'a>) -> Output<'a> {
        self.0.step(input)
    }
}

export_plugin!(pparse_plugin_v1_nnb, Nnb);
