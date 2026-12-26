//! What the plugin keeps between steps, and its form as a Value for when the host saves it.

use alloc::collections::BTreeMap;
use alloc::vec;
use alloc::vec::Vec;
use pparse_sdk::cbor::Value;
use pparse_sdk::live::State;
use pparse_sdk::msg::{NodeRef, Span};
use pparse_sdk::pool::*;

/// No object of the HDF5 tree.
pub const NONE: u64 = u64::MAX;

#[derive(Clone, Copy, PartialEq, Default)]
pub enum Phase {
    #[default]
    Head,
    /// The parser of the file is running.
    Zip,
    Hdf5,
    Json,
    /// The archive: its entries, `metadata.json`, the tree of `model.weights.h5`.
    Entries,
    Metadata,
    Weights,
    /// The HDF5 tree: the sources of the configs are being made, then its objects and links.
    Configs,
    Objects,
    Links,
    Tensors,
    /// The index: a page of it, the lists in the page, and the files at the end.
    Index,
    Lists,
    Shards,
}

const PHASES: [Phase; 14] = [
    Phase::Head,
    Phase::Zip,
    Phase::Hdf5,
    Phase::Json,
    Phase::Entries,
    Phase::Metadata,
    Phase::Weights,
    Phase::Configs,
    Phase::Objects,
    Phase::Links,
    Phase::Tensors,
    Phase::Index,
    Phase::Lists,
    Phase::Shards,
];

/// A configuration: which one, where it is if in one piece, how long it is.
#[derive(Clone, Copy)]
pub struct Config {
    pub which: u64,
    pub span: Option<Span>,
    pub length: u64,
}

/// An object of the HDF5 tree: its place there.
#[derive(Clone, Copy)]
pub struct Object {
    pub index: u64,
    pub dataset: bool,
}

pub struct Tensor {
    pub name: Vec<u8>,
    pub layer: Option<Vec<u8>>,
    pub role: u8,
    /// Of the dataset, or `NONE`.
    pub index: u64,
}

#[derive(Default)]
pub struct St {
    pub phase: Phase,
    /// The next item to ask for (of a list, or of `tensors`), and how many together.
    pub from: u64,
    pub page: u64,
    /// The archive's node, or that of the index's JSON.
    pub zip: NodeRef,
    pub hdf5: NodeRef,
    /// The file ends too early: what is there was read.
    pub cut: bool,
    pub legacy: bool,
    /// The places of `model.weights.h5` and `metadata.json` in the archive.
    pub entry: Option<u64>,
    pub metadata: Option<u64>,
    /// There is a `model.weights.npz`.
    pub npz: bool,
    /// `keras_version`, `backend`, `date_saved`.
    pub info: [Option<Vec<u8>>; 3],
    pub configs: Vec<Config>,
    pub objects: BTreeMap<Vec<u8>, Object>,
    pub links: BTreeMap<Vec<u8>, Vec<u8>>,
    /// The group with `layer_names`, and those; `weight_names` by group; the names of `vars` groups.
    pub layers: Option<(Vec<u8>, Vec<Vec<u8>>)>,
    pub weights: BTreeMap<Vec<u8>, Vec<Vec<u8>>>,
    pub vars: BTreeMap<Vec<u8>, Vec<u8>>,
    pub tensors: Vec<Tensor>,
    /// The index: was that its last page; the variables of the page, their files, whether all is well; how many there
    /// were; the files so far.
    pub last: bool,
    pub places: Vec<(Vec<u8>, Vec<Vec<u8>>, bool)>,
    pub count: u64,
    pub files: Vec<(Vec<u8>, u64)>,
}

/// Numbers and byte strings, one after the other.
#[derive(Default)]
struct Writer(Vec<u8>);

impl Writer {
    fn int(&mut self, n: u64) {
        self.0.extend_from_slice(&n.to_le_bytes());
    }
    fn bytes(&mut self, b: &[u8]) {
        self.int(b.len() as u64);
        self.0.extend_from_slice(b);
    }
    fn maybe(&mut self, b: &Option<Vec<u8>>) {
        self.int(b.is_some() as u64);
        self.bytes(b.as_deref().unwrap_or(b""));
    }
    fn list(&mut self, l: &[Vec<u8>]) {
        self.int(l.len() as u64);
        l.iter().for_each(|b| self.bytes(b));
    }
}

struct Reader<'a>(&'a [u8]);

impl Reader<'_> {
    fn int(&mut self) -> Option<u64> {
        let (n, rest) = self.0.split_first_chunk::<8>()?;
        self.0 = rest;
        Some(u64::from_le_bytes(*n))
    }
    fn bytes(&mut self) -> Option<Vec<u8>> {
        let n = usize::try_from(self.int()?).ok()?;
        let (b, rest) = self.0.split_at_checked(n)?;
        self.0 = rest;
        Some(b.to_vec())
    }
    fn maybe(&mut self) -> Option<Option<Vec<u8>>> {
        let is = self.int()? != 0;
        let b = self.bytes()?;
        Some(is.then_some(b))
    }
    fn many<T>(&mut self, mut one: impl FnMut(&mut Self) -> Option<T>) -> Option<Vec<T>> {
        let n = self.int()?;
        (0..n).map(|_| one(self)).collect()
    }
    fn list(&mut self) -> Option<Vec<Vec<u8>>> {
        self.many(Self::bytes)
    }
}

impl State for St {
    fn decode(v: &Value, _span: Span) -> Option<St> {
        if *v == Value::Null {
            return Some(St { page: crate::PAGE, ..St::default() });
        }
        let mut r = StateReader::new(v, "keras")?;
        let nodes = r.list()?;
        let node = |i: usize| match nodes.get(i)? {
            Value::NodeRef { id, generation } => Some(NodeRef { id: *id, generation: *generation }),
            _ => Some(NodeRef::default()),
        };
        let bytes = r.chunks()?;
        let mut r = Reader(&bytes);
        let place = |n: u64| Some(n).filter(|n| *n != NONE);
        Some(St {
            zip: node(0)?,
            hdf5: node(1)?,
            phase: *PHASES.get(r.int()? as usize)?,
            from: r.int()?,
            page: r.int()?,
            cut: r.int()? != 0,
            legacy: r.int()? != 0,
            last: r.int()? != 0,
            count: r.int()?,
            npz: r.int()? != 0,
            entry: place(r.int()?),
            metadata: place(r.int()?),
            info: [r.maybe()?, r.maybe()?, r.maybe()?],
            configs: r.many(|r| {
                let (which, one, source, offset, length) = (r.int()?, r.int()?, r.int()?, r.int()?, r.int()?);
                Some(Config { which, span: (one != 0).then_some(Span { source, offset, length }), length })
            })?,
            objects: r.many(|r| Some((r.bytes()?, Object { index: r.int()?, dataset: r.int()? != 0 })))?.into_iter().collect(),
            links: r.many(|r| Some((r.bytes()?, r.bytes()?)))?.into_iter().collect(),
            layers: r.many(|r| Some((r.bytes()?, r.list()?)))?.pop(),
            weights: r.many(|r| Some((r.bytes()?, r.list()?)))?.into_iter().collect(),
            vars: r.many(|r| Some((r.bytes()?, r.bytes()?)))?.into_iter().collect(),
            tensors: r.many(|r| Some(Tensor { name: r.bytes()?, layer: r.maybe()?, role: (r.int()? as u8).min(2), index: r.int()? }))?,
            places: r.many(|r| Some((r.bytes()?, r.list()?, r.int()? != 0)))?,
            files: r.many(|r| Some((r.bytes()?, r.int()?)))?,
        })
    }

    fn encode(&self, pool: &mut Pool) -> PV {
        let mut w = Writer::default();
        let phase = PHASES.iter().position(|p| *p == self.phase).unwrap_or(0) as u64;
        for n in [phase, self.from, self.page, self.cut as u64, self.legacy as u64, self.last as u64, self.count, self.npz as u64, self.entry.unwrap_or(NONE), self.metadata.unwrap_or(NONE)] {
            w.int(n);
        }
        self.info.iter().for_each(|i| w.maybe(i));
        w.int(self.configs.len() as u64);
        for c in &self.configs {
            let s = c.span.unwrap_or(Span { source: 0, offset: 0, length: c.length });
            [c.which, c.span.is_some() as u64, s.source, s.offset, s.length].into_iter().for_each(|n| w.int(n));
        }
        w.int(self.objects.len() as u64);
        for (name, o) in &self.objects {
            w.bytes(name);
            w.int(o.index);
            w.int(o.dataset as u64);
        }
        w.int(self.links.len() as u64);
        for (a, b) in &self.links {
            w.bytes(a);
            w.bytes(b);
        }
        w.int(self.layers.is_some() as u64);
        if let Some((a, l)) = &self.layers {
            w.bytes(a);
            w.list(l);
        }
        w.int(self.weights.len() as u64);
        for (a, l) in &self.weights {
            w.bytes(a);
            w.list(l);
        }
        w.int(self.vars.len() as u64);
        for (a, b) in &self.vars {
            w.bytes(a);
            w.bytes(b);
        }
        w.int(self.tensors.len() as u64);
        for t in &self.tensors {
            w.bytes(&t.name);
            w.maybe(&t.layer);
            w.int(t.role as u64);
            w.int(t.index);
        }
        w.int(self.places.len() as u64);
        for (path, files, good) in &self.places {
            w.bytes(path);
            w.list(files);
            w.int(*good as u64);
        }
        w.int(self.files.len() as u64);
        for (f, n) in &self.files {
            w.bytes(f);
            w.int(*n);
        }
        let bytes = pool.chunks(&w.0);
        PV::List(vec![PV::Str("keras"), PV::List([self.zip, self.hdf5].map(|n| if n.id == 0 { PV::Null } else { PV::Node(n) }).to_vec()), bytes])
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// A saved state gives the same state again.
    #[test]
    fn saved_and_read() {
        let b = |s: &str| s.as_bytes().to_vec();
        for full in [false, true] {
            let mut st = St::default();
            if full {
                st = St {
                    phase: Phase::Shards,
                    from: 1,
                    page: 2,
                    zip: NodeRef { id: 3, generation: 4 },
                    hdf5: NodeRef { id: 5, generation: 6 },
                    cut: true,
                    legacy: true,
                    npz: true,
                    entry: Some(7),
                    metadata: Some(0),
                    info: [Some(b("a")), None, Some(b(""))],
                    configs: vec![Config { which: 1, span: Some(Span { source: 1, offset: 2, length: 3 }), length: 3 }, Config { which: 0, span: None, length: 9 }],
                    objects: [(b("x/y"), Object { index: 8, dataset: true })].into(),
                    links: [(b("l"), b("x"))].into(),
                    layers: Some((b("g"), vec![b("1"), b("2")])),
                    weights: [(b("g/1"), vec![b("w")]), (b("g/2"), vec![])].into(),
                    vars: [(b("v"), b("n"))].into(),
                    tensors: vec![Tensor { name: b("t"), layer: Some(b("1")), role: 2, index: NONE }],
                    last: true,
                    places: vec![(b("p"), vec![b("f")], true)],
                    count: 10,
                    files: vec![(b("f"), 11)],
                };
            }
            let (mut one, mut two) = (Pool::default(), Pool::default());
            let saved = st.encode(&mut one);
            let v = saved.build(&one);
            let again = St::decode(&v, Span { source: 1, offset: 0, length: 0 }).expect("it can be read").encode(&mut two);
            assert_eq!(again.build(&two), v);
        }
    }
}
