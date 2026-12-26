//! What an update needs of other files: the updates before it and the shapes of the model. The user names them (`--earlier`,
//! `--shapes`), and the fixed state has their spans.

use crate::bits::{Bits, Res, Stop};
use crate::header::{self, Data, Shapes, Stream};
use crate::{Body, MAX_COMMON, MAX_HEADER, count, header as read_header};
use alloc::collections::{BTreeMap, BTreeSet};
use alloc::vec::Vec;
use pparse_sdk::cbor::Value;
use pparse_sdk::msg::*;
use pparse_sdk::pool::*;
use pparse_sdk::reads::{Miss, Reads};

/// Headers are short. All that is read stays, so it is not more than needed.
const AHEAD: u64 = 512;
/// The requests for the bytes of the files count from here.
pub const R_FILE: u64 = 16;

#[derive(Default)]
pub struct Given {
    pub earlier: Vec<Span>,
    pub shapes: Option<Span>,
}

impl Given {
    /// From the fixed state: null, or `{earlier: [span], shapes: [span]}`.
    pub fn read(v: &Value) -> Option<Given> {
        let mut out = Given::default();
        let pairs = match v {
            Value::Null => return Some(out),
            Value::Map(m) => m,
            _ => return None,
        };
        for (k, v) in pairs {
            let Value::List(l) = v else { return None };
            let one = |v: &Value| if let Value::Span { source, offset, length } = *v { Some(Span { source, offset, length }) } else { None };
            let spans = l.iter().map(one).collect::<Option<Vec<Span>>>()?;
            match k {
                Value::Text("earlier") => out.earlier = spans,
                Value::Text("shapes") => out.shapes = spans.first().copied(),
                _ => return None,
            }
        }
        Some(out)
    }
}

/// A data unit.
pub struct Entry {
    pub d: Data,
    pub parts: Vec<Span>,
    /// How many parts are still to come.
    left: u64,
    wrong: bool,
}

/// The data units of a file.
pub struct File {
    pub span: Span,
    pub reads: Reads,
    pub entries: Vec<Entry>,
    pub stream: Stream,
    pub step: Option<(u64, i64)>,
    pub local: bool,
    /// The bytes of the header that the parts which are to come have as well.
    open: Vec<u8>,
    at: u64,
    pub done: bool,
}

impl File {
    pub fn new(span: Span, reads: Reads) -> File {
        File { span, reads, entries: Vec::new(), stream: Stream::default(), step: None, local: false, open: Vec::new(), at: 0, done: false }
    }

    /// Read the headers. The error says what is wrong with the file.
    pub fn index(&mut self, shapes: &Shapes) -> Result<Result<(), Stop>, Miss> {
        let bad = |m| Ok(Err(Stop::Bad(m)));
        while !self.done {
            let left = self.span.length - self.at;
            if left == 0 {
                self.done = true;
                break;
            }
            let offset = self.span.offset + self.at;
            let Ok(size) = header::unit(&mut Bits { data: self.reads.near(offset, MAX_COMMON.min(left), AHEAD)?, at: 0 }).map(|u| u.length) else {
                return bad("a file that was given (--earlier, --shapes) is no NNR file, or it is not whole");
            };
            if size < 3 || size > left {
                return bad("a file that was given (--earlier, --shapes) is no NNR file, or it is not whole");
            }
            let most = size.min(MAX_HEADER);
            let mut want = AHEAD.min(most);
            let (u, body, wrong) = loop {
                match read_header(self.reads.near(offset, want, AHEAD.min(left))?, self.stream, shapes) {
                    Err(Stop::More) if want < most => want = (want * 8).min(most),
                    Ok((u, body, wrong)) => break (u, body, wrong.is_some()),
                    Err(_) => return bad("a file that was given (--earlier, --shapes) is no NNR file, or it is not whole"),
                }
            };
            match body {
                Body::Start(profile) => self.stream.profile = profile,
                _ if self.at == 0 => return bad("a file that was given (--earlier, --shapes) is no NNR file, or it is not whole"),
                Body::Set(s) => {
                    self.stream.indexed |= s.indexed;
                    self.stream.parents |= s.parents;
                    self.step = self.step.or(s.step);
                }
                Body::Data(d) => {
                    let part = Span { source: self.span.source, offset: offset + u.header as u64, length: size - u.header as u64 };
                    let own = self.reads.get(offset + u.common as u64, u.header.saturating_sub(u.common) as u64)?.to_vec();
                    match self.entries.last_mut().filter(|e| e.left > 0 && u.part == Some(e.left) && self.open == own) {
                        Some(e) => {
                            e.parts.push(part);
                            e.left -= 1;
                        }
                        None => {
                            let left = u.part.unwrap_or(1).saturating_sub(1);
                            self.entries.push(Entry { d, parts: Vec::from([part]), left, wrong: wrong || u.part.is_some() && u.independent });
                            self.open = own;
                        }
                    }
                }
                Body::Other | Body::Topology { .. } => self.local |= u.kind == header::LPS,
            }
            self.at += size;
        }
        Ok(Ok(()))
    }

    /// The shapes of its tensors, by name.
    pub fn shapes(&self) -> Shapes {
        let mut out = Shapes::new();
        for d in self.entries.iter().map(|e| &e.d) {
            let Some(dims) = &d.dims else { continue };
            for (i, name) in d.names.iter().enumerate() {
                out.insert(name.clone(), if i == 0 { dims.clone() } else { dims[..1.min(dims.len())].to_vec() });
            }
        }
        out
    }
}

/// A source that was asked for: the file, its data unit, and whether it is the levels of that or its parts as one.
pub type Key = (u64, u64, bool);

/// What a data unit is decoded with besides its payload.
#[derive(Default)]
pub struct Needs {
    pub inputs: Vec<Span>,
    /// For each tensor in the order of the code the number of an input, or null.
    pub below: Option<PV>,
    /// For each tensor in the order of the code the numbers of inputs.
    pub history: Option<PV>,
}

impl Needs {
    fn input(&mut self, s: Span) -> PV {
        let i = self.inputs.iter().position(|o| *o == s).unwrap_or_else(|| {
            self.inputs.push(s);
            self.inputs.len() - 1
        });
        PV::int(i as u64 + 1)
    }
}

pub enum Ask {
    For(Key, PReq),
    No(Stop),
}

impl From<Stop> for Ask {
    fn from(s: Stop) -> Ask {
        Ask::No(s)
    }
}

const MISSING: Stop = Stop::Unsupported("the values cannot be read without the update before this one, which is another file (--earlier)");

/// The updates, and what was made of them.
pub struct Chain<'a> {
    pub files: &'a [File],
    /// None if the source could not be made.
    pub made: &'a BTreeMap<Key, Option<u64>>,
}

impl Chain<'_> {
    /// The updates of a parameter below a depth, by depth.
    fn updates(&self, parameter: u64, depth: u64, device: u64) -> Res<BTreeMap<u64, (usize, usize)>> {
        let mut found: BTreeMap<u64, Vec<(usize, usize, u64)>> = BTreeMap::new();
        for (f, file) in self.files.iter().enumerate() {
            for (e, entry) in file.entries.iter().enumerate() {
                if let Some((dev, p, at)) = entry.d.node.filter(|n| n.1 == parameter && n.2 < depth) {
                    debug_assert_eq!(p, parameter);
                    found.entry(at).or_default().push((f, e, dev));
                }
            }
        }
        let mut out = BTreeMap::new();
        for (at, mut of) in found {
            if of.len() > 1 {
                of.retain(|o| o.2 == device);
            }
            let [(f, e, _)] = of[..] else {
                return Err(Stop::Bad("several of the earlier updates (--earlier) are at the same depth for this tensor: give those of one chain"));
            };
            out.insert(at, (f, e));
        }
        Ok(out)
    }

    /// What is needed to decode `d`, if all of it is there.
    pub fn needs(&self, d: &Data, profile: u64) -> Result<Needs, Ask> {
        let mut out = Needs::default();
        let order = d.coded().unwrap_or_default();
        let (Some(dims), true) = (d.dims.as_deref(), profile > 0 && d.parent) else { return Ok(out) };
        let Some((device, parameter, depth)) = d.node else {
            return if d.temporal { Err(Stop::Unsupported("the unit does not say where it is in the tree of updates").into()) } else { Ok(out) };
        };
        if d.temporal {
            let from = self.updates(parameter, depth, d.above.unwrap_or(device))?;
            let (f, e) = depth.checked_sub(1).and_then(|at| from.get(&at)).copied().ok_or(MISSING)?;
            let source = self.levels(f, e)?;
            let mut below = Vec::new();
            for i in &order {
                let s = self.within(f, e, source, &d.names[*i]).ok_or(Stop::Bad("the update before this one (--earlier) does not have the same tensors"))?;
                if s.length != 4 * count(d, dims, *i) {
                    return Err(Stop::Bad("the update before this one (--earlier) has another shape").into());
                }
                below.push(out.input(s));
            }
            out.below = Some(PV::List(below));
        }
        // Only the payload says whether it needs these. A tensor may be left out of an update, so all tensors say which updates there are.
        let there: BTreeSet<u64> = self.files.iter().flat_map(|f| &f.entries).filter_map(|e| e.d.node.map(|n| n.2)).filter(|at| (1..depth).contains(at)).collect();
        if depth < 2 || there.len() as u64 != depth - 1 {
            return Ok(out);
        }
        let mut history: Vec<Vec<PV>> = order.iter().map(|_| Vec::new()).collect();
        for (f, e) in self.updates(parameter, depth, device)?.into_values() {
            let source = match self.levels(f, e) {
                Ok(s) => s,
                Err(Ask::No(_)) => return Ok(out),
                Err(ask) => return Err(ask),
            };
            for (i, list) in order.iter().zip(&mut history) {
                if let Some(s) = self.within(f, e, source, &d.names[*i]) {
                    list.push(out.input(s));
                }
            }
        }
        out.history = Some(PV::List(history.into_iter().map(PV::List).collect()));
        Ok(out)
    }

    /// Where the levels of a tensor are in the source of its data unit.
    fn within(&self, f: usize, e: usize, source: u64, name: &[u8]) -> Option<Span> {
        let d = &self.files[f].entries[e].d;
        let mut offset = 0;
        for i in d.coded()? {
            let length = 4 * count(d, d.dims.as_deref()?, i);
            if d.names[i] == name {
                return Some(Span { source, offset, length });
            }
            offset += length;
        }
        None
    }

    /// The source with the levels of an earlier data unit.
    fn levels(&self, f: usize, e: usize) -> Result<u64, Ask> {
        const LOST: Stop = Stop::Unsupported("the levels of an earlier update (--earlier) cannot be read");
        let key = (f as u64, e as u64, true);
        if let Some(s) = self.made.get(&key) {
            return s.ok_or(LOST.into());
        }
        let file = &self.files[f];
        let entry = &file.entries[e];
        if entry.wrong || entry.left > 0 || matches!(entry.d.payload, header::RAW) {
            return Err(LOST.into());
        }
        entry.d.total()?;
        let needs = self.needs(&entry.d, file.stream.profile)?;
        let payload = match entry.parts[..] {
            [one] => one,
            _ => {
                let key = (key.0, key.1, false);
                let source = match self.made.get(&key) {
                    None => return Err(Ask::For(key, PReq::Derive { id: crate::R_LEVELS, codec: "join", params: PV::Null, inputs: entry.parts.clone() })),
                    Some(s) => s.ok_or(LOST)?,
                };
                Span { source, offset: 0, length: entry.parts.iter().map(|p| p.length).sum() }
            }
        };
        let request = crate::derive(crate::R_LEVELS, &entry.d, file.stream.profile, file.step.filter(|_| !file.local), payload, needs, true)?;
        Err(Ask::For(key, request))
    }
}
