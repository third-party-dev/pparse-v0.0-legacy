//! What the plugin keeps between steps, and its form as a Value for when the host saves it.

use alloc::collections::BTreeMap;
use alloc::vec;
use alloc::vec::Vec;
use pparse_sdk::cbor::Value;
use pparse_sdk::live::State;
use pparse_sdk::msg::{NodeRef, Span};
use pparse_sdk::pool::*;

/// A member of the archive: where its data is in the file, its size, its method.
#[derive(Clone, Copy)]
pub struct Entry {
    /// Its place in the archive.
    pub index: u64,
    pub offset: u64,
    /// `u64::MAX`: not known, the file was cut in it.
    pub size: u64,
    pub method: u64,
}

/// A container of the pickled object that is still to be looked at.
#[derive(Clone)]
pub struct Visit {
    pub node: NodeRef,
    pub what: What,
    /// The next child, and how many there are.
    pub from: u64,
    pub len: u64,
    /// The name of a tensor found here.
    pub path: Vec<u8>,
}

#[derive(Clone, Copy, PartialEq)]
pub enum What {
    /// A dict: its keys are parts of the names.
    Dict = 0,
    /// A list or tuple: the positions are.
    Seq = 1,
    /// The parts of an object (its state, a call's arguments): they add nothing to the names.
    Parts = 2,
    Call = 3,
    /// A storage outside of a tensor (looked at in the legacy stream only, to know its size).
    Storage = 4,
}

/// A tensor as the pickled object describes it.
#[derive(Clone, Default)]
pub struct Tensor {
    pub name: Vec<u8>,
    pub class: Vec<u8>,
    pub key: Vec<u8>,
    pub location: Vec<u8>,
    pub numel: i128,
    pub offset: i128,
    pub size: Vec<i128>,
    pub stride: Option<Vec<i128>>,
    pub requires_grad: Option<bool>,
    pub dtype: Option<Vec<u8>>,
    pub quantized: bool,
    /// The arguments were not those of a tensor.
    pub bad: bool,
}

pub enum Todo {
    Visit(Visit),
    Found(Tensor),
}

#[derive(Clone, Copy, PartialEq)]
pub enum Phase {
    Zip = 0,
    Entries = 1,
    Pickle = 2,
    Walk = 3,
    /// What the file starts with.
    Head = 4,
    /// The legacy stream: its pickles, the keys of its storages, where the storages are, the tensors, and a node
    /// per storage. The storages come last, so a cut file has the same nodes at the front.
    Parts = 5,
    Keys = 6,
    Storages = 7,
    Tensors = 8,
    Nodes = 9,
}

pub struct St {
    pub phase: Phase,
    /// The archive's node, and the entries read from it so far.
    pub zip: NodeRef,
    pub from: u64,
    pub page: u64,
    pub entries: BTreeMap<Vec<u8>, Entry>,
    /// The name of `data.pkl` without that.
    pub prefix: Vec<u8>,
    /// What is left of the object, the first thing last; the requests out are for the last `asked`.
    pub todo: Vec<Todo>,
    pub asked: usize,
    pub count: u64,
    pub elided: bool,
    /// The file ends too early: what is there was read.
    pub cut: bool,
    pub legacy: Legacy,
}

/// What only the legacy stream needs.
#[derive(Default)]
pub struct Legacy {
    pub is: bool,
    /// The pickles read, and where the next part starts.
    pub part: u64,
    pub pos: u64,
    /// The node of the pickled list of keys.
    pub list: Option<NodeRef>,
    /// The size of an element and the number of them, by storage key, as the object says.
    pub sizes: BTreeMap<Vec<u8>, (u64, u64)>,
    /// The keys in file order, and how many of their storages were found.
    pub keys: Vec<Vec<u8>>,
    pub at: u64,
    /// The tensors, kept until the storages are known.
    pub tensors: Vec<Tensor>,
}

const NO_NODE: NodeRef = NodeRef { id: 0, generation: 0 };

fn ints(v: &[i128]) -> PV {
    PV::List(v.iter().map(|n| PV::Int(*n)).collect())
}

fn get_ints(v: &Value) -> Option<Vec<i128>> {
    let Value::List(l) = v else { return None };
    l.iter().map(|x| if let Value::Int(n) = x { Some(*n) } else { None }).collect()
}

fn get_bytes(v: &Value) -> Option<Vec<u8>> {
    if let Value::Bytes(b) = v { Some(b.to_vec()) } else { None }
}

fn put_todo(pool: &mut Pool, t: &Todo) -> PV {
    match t {
        Todo::Visit(v) => PV::List(vec![PV::Node(v.node), PV::int(v.what as u64), PV::int(v.from), PV::int(v.len), pool.bytes(&v.path)]),
        Todo::Found(t) => put_tensor(pool, t),
    }
}

fn put_tensor(pool: &mut Pool, t: &Tensor) -> PV {
    PV::List(vec![
    pool.bytes(&t.name),
    pool.bytes(&t.class),
    pool.bytes(&t.key),
    pool.bytes(&t.location),
    ints(&[t.numel, t.offset, t.quantized as i128, t.bad as i128]),
    ints(&t.size),
    t.stride.as_ref().map_or(PV::Null, |s| ints(s)),
    t.requires_grad.map_or(PV::Null, PV::Bool),
    t.dtype.as_ref().map_or(PV::Null, |d| pool.bytes(d)),
    ])
}

fn get_todo(v: &Value) -> Option<Todo> {
    let Value::List(l) = v else { return None };
    match l.as_slice() {
        [Value::NodeRef { id, generation }, Value::Int(what), Value::Int(from), Value::Int(len), Value::Bytes(path)] => Some(Todo::Visit(Visit {
            node: NodeRef { id: *id, generation: *generation },
            what: *[What::Dict, What::Seq, What::Parts, What::Call, What::Storage].get(*what as usize)?,
            from: *from as u64,
            len: *len as u64,
            path: path.to_vec(),
        })),
        [name, class, key, location, nums, size, stride, grad, dtype] => {
            let nums = get_ints(nums)?;
            let [numel, offset, quantized, bad] = nums.as_slice() else { return None };
            Some(Todo::Found(Tensor {
                name: get_bytes(name)?,
                class: get_bytes(class)?,
                key: get_bytes(key)?,
                location: get_bytes(location)?,
                numel: *numel,
                offset: *offset,
                size: get_ints(size)?,
                stride: get_ints(stride),
                requires_grad: if let Value::Bool(b) = grad { Some(*b) } else { None },
                dtype: get_bytes(dtype),
                quantized: *quantized != 0,
                bad: *bad != 0,
            }))
        }
        _ => None,
    }
}

/// Numbers and a name, one after the other in a byte string.
fn put_key(out: &mut Vec<u8>, nums: &[u64], name: &[u8]) {
    for n in [name.len() as u64].iter().chain(nums) {
        out.extend_from_slice(&n.to_le_bytes());
    }
    out.extend_from_slice(name);
}

fn get_key<const N: usize>(b: &mut &[u8]) -> Option<([u64; N], Vec<u8>)> {
    let at = |i: usize| Some(u64::from_le_bytes(b.get(i * 8..i * 8 + 8)?.try_into().ok()?));
    let len = usize::try_from(at(0)?).ok()?;
    let mut nums = [0; N];
    for (i, n) in nums.iter_mut().enumerate() {
        *n = at(i + 1)?;
    }
    let rest = &b[8 + 8 * N..];
    let name = rest.get(..len)?.to_vec();
    *b = &rest[len..];
    Some((nums, name))
}

impl State for St {
    fn encode(&self, pool: &mut Pool) -> PV {
        let mut entries = Vec::new();
        for (name, e) in &self.entries {
            put_key(&mut entries, &[e.index, e.offset, e.size, e.method], name);
        }
        let l = &self.legacy;
        let (mut sizes, mut keys) = (Vec::new(), Vec::new());
        for (key, (item, numel)) in &l.sizes {
            put_key(&mut sizes, &[*item, *numel], key);
        }
        l.keys.iter().for_each(|k| put_key(&mut keys, &[], k));
        PV::List(vec![
            PV::Str("t"),
            PV::int(self.phase as u64),
            PV::int(self.from),
            PV::int(self.page),
            PV::int(self.asked as u64),
            PV::int(self.count),
            PV::int(self.elided as u64),
            pool.bytes(&self.prefix),
            pool.chunks(&entries),
            // A reference the plugin was not given cannot be in a state.
            if self.zip == NO_NODE { PV::Null } else { PV::Node(self.zip) },
            PV::List(self.todo.iter().map(|t| put_todo(pool, t)).collect()),
            PV::int(self.cut as u64),
            PV::int(l.is as u64),
            PV::int(l.part),
            PV::int(l.pos),
            PV::int(l.at),
            l.list.map_or(PV::Null, PV::Node),
            pool.chunks(&sizes),
            pool.chunks(&keys),
            PV::List(l.tensors.iter().map(|t| put_tensor(pool, t)).collect()),
        ])
    }

    fn decode(v: &Value, _: Span) -> Option<St> {
        let mut st = St {
            phase: Phase::Head,
            zip: NO_NODE,
            from: 0,
            page: crate::ENTRY_PAGE,
            entries: BTreeMap::new(),
            prefix: Vec::new(),
            todo: Vec::new(),
            asked: 0,
            count: 0,
            elided: false,
            cut: false,
            legacy: Legacy::default(),
        };
        if *v == Value::Null {
            return Some(st);
        }
        let mut r = StateReader::new(v, "t")?;
        st.phase = *[Phase::Zip, Phase::Entries, Phase::Pickle, Phase::Walk, Phase::Head, Phase::Parts, Phase::Keys, Phase::Storages, Phase::Tensors, Phase::Nodes].get(r.u64()? as usize)?;
        st.from = r.u64()?;
        st.page = r.u64()?;
        st.asked = r.u64()? as usize;
        st.count = r.u64()?;
        st.elided = r.u64()? != 0;
        st.prefix = r.bytes()?.to_vec();
        let entries = r.chunks()?;
        let mut b = entries.as_slice();
        while !b.is_empty() {
            let ([index, offset, size, method], name) = get_key(&mut b)?;
            st.entries.insert(name, Entry { index, offset, size, method });
        }
        if let Value::NodeRef { id, generation } = r.list_value()? {
            st.zip = NodeRef { id: *id, generation: *generation };
        }
        st.todo = r.list()?.iter().map(get_todo).collect::<Option<_>>()?;
        st.cut = r.u64()? != 0;
        let l = &mut st.legacy;
        (l.is, l.part, l.pos, l.at) = (r.u64()? != 0, r.u64()?, r.u64()?, r.u64()?);
        if let Value::NodeRef { id, generation } = r.list_value()? {
            l.list = Some(NodeRef { id: *id, generation: *generation });
        }
        let (sizes, keys) = (r.chunks()?, r.chunks()?);
        let mut b = sizes.as_slice();
        while !b.is_empty() {
            let ([item, numel], key) = get_key(&mut b)?;
            l.sizes.insert(key, (item, numel));
        }
        let mut b = keys.as_slice();
        while !b.is_empty() {
            let ([], key) = get_key(&mut b)?;
            l.keys.push(key);
        }
        for t in r.list()? {
            let Some(Todo::Found(t)) = get_todo(t) else { return None };
            l.tensors.push(t);
        }
        Some(st)
    }
}
