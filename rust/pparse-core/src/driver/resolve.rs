//! Following a unipath over a driver (spec/unipath.md). Only what the path goes through is loaded, and
//! nothing about the path is kept in the store.

use super::*;
use crate::scanner::{Entry, ScanPolicy};
use crate::unipath::{Part, PartKind, UnipathError, decimal, parse_part, parse_unipath};
use alloc::borrow::Cow;
use alloc::format;
use alloc::string::ToString;
use deref::Role;
use pparse_digest::{Crc32, Sha256};

/// How many references to other files one path may go through.
const MAX_REFS: usize = 8;
/// How much is read at a time to check an object's bytes.
const CHUNK: u64 = 1 << 20;

type Res<T> = core::result::Result<T, UnipathError>;
/// Adds the file at a path (as the file system spells it) to the store and the sources; returns the source and
/// its length, or why it cannot be opened.
pub type OpenFile<'a, S> = &'a mut dyn FnMut(&mut Store, &mut S, &[u8]) -> core::result::Result<(u64, u64), String>;

/// Where a path has led: a node, or a range of a source that nothing has opened.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct At {
    pub place: Place,
    /// What the object is called there, for identification.
    pub name: String,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Place {
    Node(NodeRef),
    Bytes(Extent),
}

#[derive(Clone)]
enum Hop {
    Part(Part),
    /// Made for a reference to another file: open what is there with the parser that identifies it, and
    /// select `name` in it.
    Reference { name: Vec<u8>, text: String },
}

impl Hop {
    fn text(&self) -> &str {
        match self {
            Hop::Part(p) => &p.text,
            Hop::Reference { text, .. } => text,
        }
    }
}

enum Reached {
    At(At),
    /// A reference: the parts to follow instead.
    Chain(Vec<Hop>),
}

fn fail<T>(part: &str, message: impl Into<String>) -> Res<T> {
    Err(UnipathError::new(part, message))
}

fn field<'v, 'a>(value: &'v Value<'a>, key: &str) -> Option<&'v Value<'a>> {
    match value {
        Value::Map(pairs) => pairs.iter().find(|(k, _)| matches!(k, Value::Text(t) if *t == key)).map(|(_, v)| v),
        _ => None,
    }
}

/// How a path writes a value: names, keys and what `id.*` compares with.
fn spelled<'v>(v: &'v Value) -> Option<Cow<'v, [u8]>> {
    Some(match v {
        Value::Bool(true) => Cow::Borrowed(b"true"),
        Value::Bool(false) => Cow::Borrowed(b"false"),
        Value::Int(i) => Cow::Owned(i.to_string().into_bytes()),
        Value::Text(s) => Cow::Borrowed(s.as_bytes()),
        Value::EncodedText { raw, .. } => Cow::Borrowed(raw),
        _ => return None,
    })
}

fn shown(name: &[u8]) -> String {
    format!("\"{}\"", String::from_utf8_lossy(name))
}

fn last_name(name: &[u8]) -> String {
    String::from_utf8_lossy(name.rsplit(|c| *c == b'/').next().unwrap_or(name)).into_owned()
}

fn hex(b: &[u8]) -> String {
    b.iter().map(|x| format!("{x:02x}")).collect()
}

/// The parts up to the last one that names something among others: a file, or an entry of an archive.
fn place(before: &[Hop]) -> &[Hop] {
    let names = |h: &Hop| match h {
        Hop::Part(p) => p.kind == PartKind::File || (p.kind == PartKind::Ns && p.driver != "pparse" && !p.name.is_empty()),
        Hop::Reference { .. } => false,
    };
    before.iter().rposition(names).map_or(&[], |i| &before[..=i])
}

/// The place of a file named relative to the one at `place`.
fn beside(place: &[Hop], file: &[u8]) -> Vec<Hop> {
    let mut out = place.to_vec();
    if let Some(Hop::Part(last)) = out.last_mut() {
        let dir = last.name.iter().rposition(|c| *c == b'/').map_or(0, |i| i + 1);
        last.name.truncate(dir);
        last.name.extend_from_slice(file);
        last.filters.clear();
    }
    out
}

/// Is an absolute reference the file that the relative one means?
fn same_file(base: &[Hop], name: &[u8], url: &str) -> bool {
    let Ok(there) = parse_part(url) else { return false };
    matches!(&beside(base, name)[..], [Hop::Part(p)] if there.kind == PartKind::File && p.name == there.name)
}

/// Follows unipaths over one driver.
pub struct Resolver<'d, P: Plugins, S: Sources> {
    driver: &'d mut Driver<P, S, ScanPolicy>,
    open_file: OpenFile<'d, S>,
    files: BTreeMap<Vec<u8>, Extent>,
    unchecked: Vec<String>,
}

impl<'d, P: Plugins, S: Sources> Resolver<'d, P, S> {
    /// `open_file` is called once for each file that paths go through.
    pub fn new(driver: &'d mut Driver<P, S, ScanPolicy>, open_file: OpenFile<'d, S>) -> Self {
        Resolver { driver, open_file, files: BTreeMap::new(), unchecked: Vec::new() }
    }

    /// The `is.*` keys of the last path that pparse has no way to check.
    pub fn unchecked(&self) -> &[String] {
        &self.unchecked
    }

    // ---------- what a caller asks for ----------

    /// Follow the chain. Nothing but what it goes through is loaded.
    pub fn resolve(&mut self, chain: &[&str]) -> Res<At> {
        let parts = parse_unipath(chain)?.into_iter().map(Hop::Part).collect();
        self.unchecked.clear();
        self.on_the_path(|r| r.follow_all(parts))
    }

    /// The node a chain leads to. One that ends at bytes (a file, a slice) gives the root of what they are
    /// identified as.
    pub fn node(&mut self, chain: &[&str]) -> Res<NodeRef> {
        let at = self.resolve(chain)?;
        if let Place::Node(n) = at.place {
            return Ok(n);
        }
        let parts = parse_unipath(chain)?;
        let text = parts.last().map_or("", |p| &p.text);
        self.on_the_path(|r| r.open_identified(&at, text))
    }

    /// The bytes of the object: decoded for an archive's entry, the elements for a tensor.
    pub fn data(&mut self, at: &At) -> Res<Extent> {
        Ok(self.on_the_path(|r| r.data_of(at, ""))?.1)
    }

    /// Hand the bytes of a range to `f`, a piece at a time, until it returns false; it ends early where the
    /// source does. Returns how many bytes there were.
    pub fn pieces(&mut self, range: Extent, mut f: impl FnMut(&[u8]) -> bool) -> u64 {
        let mut done = 0;
        while done < range.length {
            let r = Extent { source: range.source, offset: range.offset + done, length: (range.length - done).min(CHUNK) };
            let b = self.driver.read_range(r);
            done += b.len() as u64;
            if b.is_empty() || !f(&b) {
                break;
            }
        }
        done
    }

    /// Run `f` with a policy that loads only what is asked for.
    fn on_the_path<T>(&mut self, f: impl FnOnce(&mut Self) -> T) -> T {
        let depth = self.driver.policy.depth.replace(0);
        let out = f(self);
        self.driver.policy.depth = depth;
        out
    }

    // ---------- the walk ----------

    fn follow_all(&mut self, mut parts: Vec<Hop>) -> Res<At> {
        for _ in 0..=MAX_REFS {
            match self.follow(&parts)? {
                Reached::At(at) => return Ok(at),
                Reached::Chain(next) => parts = next,
            }
        }
        let text = parts.last().map_or("", Hop::text);
        fail(text, format!("it leads through more than {MAX_REFS} references to other files"))
    }

    fn follow(&mut self, parts: &[Hop]) -> Res<Reached> {
        let mut at = At { place: Place::Bytes(Extent { source: 0, offset: 0, length: 0 }), name: String::new() };
        for (i, hop) in parts.iter().enumerate() {
            let reached = match hop {
                Hop::Reference { name, text } => {
                    let root = self.open_identified(&at, text)?;
                    self.select(root, name, &[], text, &parts[..i])?
                }
                Hop::Part(p) => self.step(p, &at, &parts[..i])?,
            };
            match reached {
                Reached::At(next) => at = next,
                Reached::Chain(mut chain) => {
                    chain.extend_from_slice(&parts[i + 1..]);
                    return Ok(Reached::Chain(chain));
                }
            }
            if let Hop::Part(p) = hop {
                self.check(p, &at)?;
            }
        }
        Ok(Reached::At(at))
    }

    fn step(&mut self, p: &Part, at: &At, before: &[Hop]) -> Res<Reached> {
        let name = at.name.clone();
        Ok(Reached::At(match (p.kind, p.driver.as_str()) {
            (PartKind::File, _) => self.file(p)?,
            (PartKind::Dat, "") => {
                no_ids(p)?;
                at.clone()
            }
            (PartKind::Dat, "slice") => {
                no_ids(p)?;
                let range = self.data_of(at, &p.text)?.1;
                At { place: Place::Bytes(slice(p, range)?), name }
            }
            (_, "pparse") => self.indexes(p, at)?,
            _ => {
                let table = self.driver.table();
                let Some(entry) = table.as_ref().and_then(|t| t.driver(p.kind.name(), &p.driver)) else {
                    return fail(&p.text, format!("no plugin provides {}+{}", p.kind.name(), p.driver));
                };
                let root = self.open(at, entry, &p.text)?;
                if p.kind == PartKind::Dat {
                    self.decoded(root, p, name)?
                } else if p.name.is_empty() {
                    no_ids(p)?;
                    At { place: Place::Node(root), name }
                } else {
                    let ids: Vec<_> = p.ids().collect();
                    return self.select(root, &p.name, &ids, &p.text, before);
                }
            }
        }))
    }

    fn file(&mut self, p: &Part) -> Res<At> {
        no_ids(p)?;
        let range = match self.files.get(&p.name) {
            Some(r) => *r,
            None => {
                let (source, length) =
                    (self.open_file)(&mut self.driver.store, &mut self.driver.sources, &p.name).map_err(|e| UnipathError::new(&p.text, e))?;
                let r = Extent { source, offset: 0, length };
                self.files.insert(p.name.clone(), r);
                r
            }
        };
        Ok(At { place: Place::Bytes(range), name: last_name(&p.name) })
    }

    // ---------- the tree ----------

    fn children(&self, n: NodeRef) -> Vec<NodeRef> {
        self.driver.store.children(n).map(Iterator::collect).unwrap_or_default()
    }

    fn value(&self, n: NodeRef) -> Value<'_> {
        self.driver.store.value_of(n).unwrap_or(Value::Null)
    }

    fn is_data(&self, n: NodeRef) -> bool {
        self.driver.store.kind_of(n) == Ok("data")
    }

    fn is_thunk(&self, n: NodeRef) -> bool {
        matches!(self.driver.store.thunk(n), Ok(Some(_)))
    }

    /// Run the node, if it has not: its children are there after it.
    fn settle(&mut self, n: NodeRef, part: &str) -> Res<()> {
        if self.is_thunk(n) && self.driver.run_state(n) == RunState::Idle {
            self.driver.load(n).map_err(|_| UnipathError::new(part, "it cannot be loaded"))?;
        }
        Ok(())
    }

    /// The bytes an object stands for, with the node that holds them if there is one.
    fn data_of(&mut self, at: &At, part: &str) -> Res<(Option<NodeRef>, Extent)> {
        let node = match at.place {
            Place::Bytes(r) => return Ok((None, r)),
            Place::Node(n) => n,
        };
        let mut n = self.driver.value_node(node).unwrap_or(node);
        self.settle(n, part)?;
        if !self.is_data(n) {
            if let Some(c) = self.children(n).into_iter().find(|c| self.is_data(*c)) {
                self.settle(c, part)?;
                n = c;
            }
        }
        match self.driver.store.node(n).ok().and_then(|v| v.span) {
            Some(range) => Ok((Some(n), range)),
            None => fail(part, "it has no bytes of its own"),
        }
    }

    /// The node that already holds the object's bytes opened with a parser (any, for `None`).
    fn opened(&mut self, at: &At, part: &str, parser: Option<(&str, Digest)>) -> Res<(Option<NodeRef>, Extent)> {
        let (data, range) = self.data_of(at, part)?;
        let mut around = Vec::new();
        if let Some(d) = data {
            around = self.children(d);
            if at.place != Place::Node(d) {
                if let Place::Node(n) = at.place {
                    around.extend(self.children(n));
                }
            }
        }
        around.extend(self.driver.store.roots());
        let store = &self.driver.store;
        let found = around.into_iter().find(|c| {
            let Ok(Some(t)) = store.thunk(*c) else { return false };
            // The range it was opened with: a parser may have set the node's own span to less.
            !self.is_data(*c)
                && t.span == range
                && parser.as_ref().is_none_or(|(id, fixed)| t.parser.id == *id && t.parser.fixed == *fixed)
        });
        Ok((found, range))
    }

    /// The object's bytes read as one format: what the tree has of it, or else a new root.
    fn open(&mut self, at: &At, entry: &Entry, part: &str) -> Res<NodeRef> {
        let Some(raw) = self.driver.profile_fixed(&entry.plugin, &entry.name) else {
            return fail(part, format!("the schema bundle of {} is not there", entry.name));
        };
        let fixed = dec(&raw);
        let (found, range) = self.opened(at, part, Some((&entry.plugin, crate::store::fixed_digest(&fixed))))?;
        let node = match found {
            Some(n) => n,
            None => self.driver.add_root(&entry.plugin, &fixed, &Value::Null, range).map_err(|_| UnipathError::new(part, "it cannot be loaded"))?,
        };
        self.settle(node, part)?;
        Ok(node)
    }

    fn open_identified(&mut self, at: &At, part: &str) -> Res<NodeRef> {
        let (found, range) = self.opened(at, part, None)?;
        if let Some(n) = found {
            self.settle(n, part)?;
            return Ok(n);
        }
        let kinds = self.driver.identify(&at.name, range);
        let names: Vec<&str> = kinds.iter().map(|(plugin, profile)| profile.as_deref().unwrap_or(plugin)).collect();
        match (&names[..], self.driver.table()) {
            ([name], Some(table)) => match table.entry(name) {
                Some(entry) => self.open(at, entry, part),
                None => fail(part, "no plugin identifies it"),
            },
            ([], _) | (_, None) => fail(part, "no plugin identifies it"),
            _ => fail(part, format!("several parsers fit it ({}): name one with an ns+ part", names.join(", "))),
        }
    }

    /// What went wrong while reading a format, to add to a message.
    fn problem(&self, n: NodeRef) -> String {
        match self.driver.store.errors(n).unwrap_or_default().first() {
            Some((_, e)) => format!(" (reading it failed: {})", e.message),
            None => String::new(),
        }
    }

    fn fits(&self, n: NodeRef, ids: &[(&str, &str)], base: &[Hop], companions: &[String]) -> bool {
        let value = self.value(n);
        ids.iter().all(|(key, want)| {
            let Some(have) = field(&value, key).and_then(spelled) else { return false };
            *have == *want.as_bytes() || (companions.iter().any(|c| c == key) && same_file(base, &have, want))
        })
    }

    /// The bytes a codec gives: those of its only stream, or of the one `id.*` chooses.
    fn decoded(&mut self, root: NodeRef, p: &Part, name: String) -> Res<At> {
        let ids: Vec<_> = p.ids().collect();
        let streams: Vec<_> = self.children(root).into_iter().filter(|c| self.fits(*c, &ids, &[], &[])).collect();
        let stream = match streams[..] {
            [one] => one,
            [] => return fail(&p.text, format!("there is no such stream{}", self.problem(root))),
            _ => return fail(&p.text, format!("it holds {} streams: choose one with id.index", streams.len())),
        };
        match self.data_of(&At { place: Place::Node(stream), name: String::new() }, &p.text)?.0 {
            Some(data) if self.is_data(data) => Ok(At { place: Place::Node(data), name }),
            _ => fail(&p.text, format!("the stream could not be decoded{}", self.problem(stream))),
        }
    }

    fn named(&self, nodes: &[NodeRef], name: &[u8]) -> Vec<NodeRef> {
        let is = |n: &NodeRef| field(&self.value(*n), "name").and_then(spelled).is_some_and(|s| *s == *name);
        nodes.iter().copied().filter(is).collect()
    }

    /// The object called `name` in a format, or the parts to follow if it is a reference.
    fn select(&mut self, root: NodeRef, name: &[u8], ids: &[(&str, &str)], part: &str, before: &[Hop]) -> Res<Reached> {
        let plugin = self.driver.store.node(root).map(|v| v.parser.id.to_string()).unwrap_or_default();
        let companions = self.driver.table().and_then(|t| t.entry(&plugin).map(|e| e.companions.clone())).unwrap_or_default();
        let ordinal = ids.iter().find(|(k, _)| *k == "occurrence").map_or("last", |(_, v)| v);
        let ids: Vec<_> = ids.iter().copied().filter(|(k, _)| *k != "occurrence").collect();
        let mut top = root;
        loop {
            self.settle(top, part)?;
            let children = self.children(top);
            let mut named = self.named(&children, name);
            if named.is_empty() {
                // A list beside the named things: an archive's entries in a format built on it.
                for c in children.iter().filter(|c| self.driver.role(**c) == Role::Array) {
                    named.extend(self.named(&self.children(*c), name));
                }
            }
            if !named.is_empty() {
                let found: Vec<_> = named.iter().copied().filter(|c| self.fits(*c, &ids, place(before), &companions)).collect();
                if found.is_empty() {
                    return fail(part, format!("none of the {} named {} fits the id. keys", named.len(), shown(name)));
                }
                let nth = if ordinal == "last" { Some(found.len() as u64) } else { decimal(ordinal.as_bytes()) };
                let node = nth.and_then(|n| n.checked_sub(1)).and_then(|n| found.get(usize::try_from(n).ok()?));
                let Some(node) = node else {
                    return fail(part, format!("id.occurrence is \"last\" or a number from 1 to {} here", found.len()));
                };
                return self.reached(*node, name, &companions, part, before);
            }
            if matches!(self.driver.role(top), Role::Object | Role::Array) {
                let Some(node) = self.pointer(top, name, part)? else { break };
                if !ids.is_empty() || ordinal != "last" {
                    return fail(part, format!("id.{} has nothing to choose here", ids.first().map_or("occurrence", |(k, _)| k)));
                }
                return Ok(Reached::At(At { place: Place::Node(node), name: last_name(name) }));
            }
            // A format whose objects have no names goes on in the one part that holds something: a document's
            // root, an archive's list of entries, the value of a pickle beside its opcodes.
            if children.iter().any(|c| field(&self.value(*c), "name").is_some()) {
                break;
            }
            let holds = |c: &NodeRef| self.is_thunk(*c) || self.driver.store.child_count(*c).unwrap_or(0) > 0;
            let inner: Vec<_> = children.into_iter().filter(holds).collect();
            match inner[..] {
                [one] if !self.is_data(one) => top = one,
                _ => break,
            }
        }
        fail(part, format!("nothing is named {}{}", shown(name), self.problem(root)))
    }

    fn reached(&self, n: NodeRef, name: &[u8], companions: &[String], part: &str, before: &[Hop]) -> Res<Reached> {
        let value = self.value(n);
        for key in companions {
            let Some(Value::Text(file)) = field(&value, key) else { continue };
            // A file names its companions: it must not lead out of its own directory.
            if file.is_empty() || file.starts_with('/') || file.contains('\0') || file.split(['/', '\\']).any(|s| s == "..") {
                return fail(part, format!("it refers to {}, which is not a file beside this one", shown(file.as_bytes())));
            }
            let mut chain = beside(place(before), file.as_bytes());
            chain.push(Hop::Reference { name: name.to_vec(), text: part.to_string() });
            return Ok(Reached::Chain(chain));
        }
        Ok(Reached::At(At { place: Place::Node(n), name: last_name(name) }))
    }

    /// Walk keys and positions, separated by `/` as in a JSON pointer (`~1` is a `/` in a key and `~0` a `~`).
    fn pointer(&mut self, top: NodeRef, name: &[u8], part: &str) -> Res<Option<NodeRef>> {
        let mut cur = top;
        for step in name.split(|c| *c == b'/') {
            let Some(n) = self.driver.value_node(cur) else { return Ok(None) };
            cur = n;
            self.settle(cur, part)?;
            while self.driver.role(cur) == Role::Leaf {
                // What was parsed from a value goes on inside it.
                let kids = self.children(cur);
                let [one] = kids[..] else { return Ok(None) };
                cur = one;
                self.settle(cur, part)?;
            }
            let number = decimal(step);
            let next = if self.driver.role(cur) == Role::Array {
                number.and_then(|i| self.driver.store.child_at(cur, usize::try_from(i).ok()?).ok().flatten())
            } else {
                let key = core::str::from_utf8(step).ok().map(|s| s.replace("~1", "/").replace("~0", "~"));
                key.and_then(|k| self.driver.member(cur, &k)).or_else(|| self.driver.member_at(cur, &Value::Int(number?.into())))
            };
            let Some(next) = next else { return Ok(None) };
            cur = next;
        }
        Ok(Some(cur))
    }

    /// `ns+pparse:/I0/I1`: positions in the tree of a parser.
    fn indexes(&mut self, p: &Part, at: &At) -> Res<At> {
        let known = p.ids().all(|(k, _)| ["parser", "pversion", "fixed"].contains(&k));
        let (Some(plugin), Some(version), true) = (p.id("parser").filter(|s| !s.is_empty()), p.id("pversion").filter(|s| !s.is_empty()), known) else {
            return fail(&p.text, "ns+pparse takes id.parser, id.pversion and perhaps id.fixed");
        };
        if self.driver.plugins.version(plugin).as_deref() != Some(version) {
            return fail(&p.text, format!("there is no plugin {plugin} of version {version}"));
        }
        let fixed = p.id("fixed").filter(|s| !s.is_empty());
        let table = self.driver.table();
        let entry = table.as_ref().and_then(|t| {
            t.entries().iter().find(|e| {
                let raw = if e.plugin == plugin { self.driver.profile_fixed(plugin, &e.name) } else { None };
                raw.is_some_and(|raw| match fixed {
                    Some(want) => hex(&sha256(&raw)) == want,
                    None => raw == enc(&Value::Null),
                })
            })
        });
        let Some(entry) = entry else { return fail(&p.text, format!("no profile of {plugin} has this fixed state")) };
        let mut node = self.open(at, entry, &p.text)?;
        for step in p.name.split(|c| *c == b'/').filter(|_| !p.name.is_empty()) {
            let Some(index) = decimal(step) else { return fail(&p.text, "the path of ns+pparse is child positions") };
            self.settle(node, &p.text)?;
            let child = usize::try_from(index).ok().and_then(|i| self.driver.store.child_at(node, i).ok().flatten());
            match child {
                Some(c) => node = c,
                None => return fail(&p.text, format!("there is no child {index}{}", self.problem(node))),
            }
        }
        Ok(At { place: Place::Node(node), name: at.name.clone() })
    }

    // ---------- is.* ----------

    fn unchecked_key(&mut self, key: String) {
        if !self.unchecked.contains(&key) {
            self.unchecked.push(key);
        }
    }

    fn check(&mut self, p: &Part, at: &At) -> Res<()> {
        for (key, want) in &p.filters {
            match key.as_str() {
                "is.size" => {
                    let have = self.data_of(at, &p.text)?.1.length;
                    if decimal(want.as_bytes()) != Some(have) {
                        return fail(&p.text, format!("is.size is {want}, but it has {have} bytes"));
                    }
                }
                "is.hash" => {
                    for one in want.split(',') {
                        self.check_hash(p, at, one)?;
                    }
                }
                k if k.starts_with("is.") => self.unchecked_key(key.clone()),
                _ => {}
            }
        }
        Ok(())
    }

    fn check_hash(&mut self, p: &Part, at: &At, one: &str) -> Res<()> {
        let fields: Vec<&str> = one.split(':').collect();
        let (algo, length, offset, want) = match fields[..] {
            [a, l, o, v] => (a, l, o, v),
            [a, v] => (a, "", "", v),
            _ => ("", "", "", ""),
        };
        let (size, start) = (decimal(length.as_bytes()), decimal(offset.as_bytes()));
        if algo.is_empty() || (!length.is_empty() && size.is_none()) || (!offset.is_empty() && start.is_none()) {
            return fail(&p.text, "is.hash is algorithm:length:offset:value");
        }
        if algo != "sha256" && algo != "crc32" {
            self.unchecked_key(format!("is.hash={algo}"));
            return Ok(());
        }
        let range = self.data_of(at, &p.text)?.1;
        let start = start.unwrap_or(0);
        let size = size.unwrap_or(range.length.saturating_sub(start));
        if start.checked_add(size).is_none_or(|end| end > range.length) {
            return fail(&p.text, format!("is.hash covers more than the {} bytes there are", range.length));
        }
        let (mut sha, mut crc) = (Sha256::new(), Crc32::new());
        let got = self.pieces(Extent { source: range.source, offset: range.offset + start, length: size }, |b| {
            if algo == "sha256" { sha.update(b) } else { crc.update(b) }
            true
        });
        let have = if algo == "sha256" { hex(&sha.finalize()) } else { format!("{:08x}", crc.value()) };
        if got != size || have != want {
            return fail(&p.text, format!("is.hash does not match: the {algo} is {have}"));
        }
        Ok(())
    }
}

fn no_ids(p: &Part) -> Res<()> {
    match p.ids().next() {
        Some((k, _)) => fail(&p.text, format!("id.{k} has nothing to choose here")),
        None => Ok(()),
    }
}

fn slice(p: &Part, range: Extent) -> Res<Extent> {
    let key = |k: &str| p.native.iter().find(|(n, _)| n == k).and_then(|(_, v)| decimal(v.as_bytes()));
    let (2, Some(offset), Some(length)) = (p.native.len(), key("offset"), key("length")) else {
        return fail(&p.text, "a slice has one offset and one length, both decimal");
    };
    if offset > range.length || length > range.length - offset {
        return fail(&p.text, format!("the slice reaches past the end: there are {} bytes", range.length));
    }
    Ok(Extent { source: range.source, offset: range.offset + offset, length })
}
