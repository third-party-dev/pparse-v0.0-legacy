//! Derived sources with a mock codec (`xor`: every byte xor 0x55): lazy decoding, windows into the
//! derived data, resuming from a checkpoint behind the kept window, holes, and the unipath of the
//! derived source. params: `{"chunk": n, "cp": bool, "hole_at": n or null}`.

use pparse_cbor::{Limits, Value};
use pparse_core::{Config, Context, Driver, EndState as StoreEnd, Extent, Plugins, RunState, SourceKind, Sources, Store, Trap, Unlimited};
use pparse_msg as msg;
use pparse_msg::{ErrorCode, Op, Request, Status, StepError};

const KEY: u8 = 0x55;

struct Xor;

fn param(fixed: &msg::Fixed, name: &str) -> Option<u64> {
    let msg::Fixed::Full { value, .. } = fixed else { return None };
    let Value::Map(m) = value else { return None };
    m.iter().find_map(|(k, v)| match (k, v) {
        (Value::Text(k), Value::Int(i)) if *k == name => Some(*i as u64),
        _ => None,
    })
}

struct XorCtx {
    chunk: u64,
    cp: bool,
    hole_at: Option<u64>,
}

impl Context for XorCtx {
    fn step(&mut self, input: &[u8]) -> Result<Vec<u8>, Trap> {
        let i = msg::Input::decode(input, &Limits::DEFAULT).unwrap();
        // The state is the absolute input offset of the next chunk (null at the start of the span).
        let pos = match i.state {
            Value::Int(n) => n as u64,
            _ => i.span.offset,
        };
        let mut ops = vec![];
        let mut requests = vec![];
        let mut state = i.state.clone();
        let status;
        let data: Vec<u8>;
        match i.windows.first() {
            None => {
                requests.push(Request::Bytes { id: 1, ranges: vec![Extent { source: i.span.source, offset: pos, length: self.chunk }] }.into_owned());
                status = Status::Wait;
                data = vec![];
            }
            Some(w) if w.data.is_empty() => {
                status = Status::Done(pos - i.span.offset);
                data = vec![];
            }
            Some(w) => {
                let at = w.range.offset;
                if self.hole_at == Some(at / self.chunk) {
                    ops.push(Op::Hole { length: w.data.len() as u64, error: StepError { code: ErrorCode::Malformed, message: "bad chunk" } });
                    data = vec![];
                } else {
                    data = w.data.iter().map(|b| b ^ KEY).collect();
                }
                let n = pos + w.data.len() as u64;
                if self.cp && data.len() as u64 == self.chunk {
                    ops.push(Op::Emit { data: &data, checkpoint: Some((n, Value::Int(n as i128))) });
                } else if !data.is_empty() {
                    ops.push(Op::Emit { data: &data, checkpoint: None });
                }
                state = Value::Int(n as i128);
                status = Status::Again;
            }
        }
        let out = msg::Output { live: false, state, ops, requests, status };
        let mut b = Vec::new();
        out.encode(&mut b);
        Ok(b)
    }
}

trait Own {
    fn into_owned(self) -> Request<'static>;
}
impl Own for Request<'static> {
    fn into_owned(self) -> Request<'static> {
        self
    }
}

/// `probe` asks for one derive on its first step and records the answer; `xor` is the codec.
struct Plug {
    derive: Request<'static>,
    answer: std::rc::Rc<std::cell::RefCell<Option<u64>>>,
}

struct Probe {
    derive: Request<'static>,
    answer: std::rc::Rc<std::cell::RefCell<Option<u64>>>,
}

impl Context for Probe {
    fn step(&mut self, input: &[u8]) -> Result<Vec<u8>, Trap> {
        let i = msg::Input::decode(input, &Limits::DEFAULT).unwrap();
        let out = match i.replies.first() {
            None => msg::Output { live: false, state: Value::Null, ops: vec![], requests: vec![self.derive.clone()], status: Status::Wait },
            Some(r) => {
                if let msg::ReplyResult::Source(s) = r.result {
                    *self.answer.borrow_mut() = Some(s);
                }
                msg::Output { live: false, state: Value::Null, ops: vec![], requests: vec![], status: Status::Done(0) }
            }
        };
        let mut b = Vec::new();
        out.encode(&mut b);
        Ok(b)
    }
}

impl Plugins for Plug {
    fn version(&self, _: &str) -> Option<String> {
        Some("1".into())
    }
    fn context(&mut self, parser: &str) -> Option<Box<dyn Context>> {
        // The codec's fixed state arrives on its first input; read it lazily.
        match parser {
            "probe" => Some(Box::new(Probe { derive: self.derive.clone(), answer: self.answer.clone() })),
            _ => Some(Box::new(Lazy { inner: None })),
        }
    }
}

struct Lazy {
    inner: Option<XorCtx>,
}

impl Context for Lazy {
    fn step(&mut self, input: &[u8]) -> Result<Vec<u8>, Trap> {
        if self.inner.is_none() {
            let i = msg::Input::decode(input, &Limits::DEFAULT).unwrap();
            self.inner = Some(XorCtx { chunk: param(&i.fixed, "chunk").unwrap_or(4), cp: param(&i.fixed, "cp") == Some(1), hole_at: param(&i.fixed, "hole_at") });
        }
        self.inner.as_mut().unwrap().step(input)
    }
}

struct Doc(Vec<u8>);

impl Sources for Doc {
    fn read(&mut self, r: Extent) -> Option<Vec<u8>> {
        let (s, e) = (r.offset as usize, (r.offset + r.length) as usize);
        (e <= self.0.len()).then(|| self.0[s..e].to_vec())
    }
    fn read_up_to(&mut self, r: Extent) -> Vec<u8> {
        let s = (r.offset as usize).min(self.0.len());
        let e = ((r.offset + r.length) as usize).min(self.0.len());
        self.0[s..e].to_vec()
    }
}

fn input(n: usize) -> Vec<u8> {
    (0..n).map(|i| (i * 7 % 251) as u8).collect()
}

fn decoded(n: usize) -> Vec<u8> {
    input(n).iter().map(|b| b ^ KEY).collect()
}

struct Rig {
    d: Driver<Plug, Doc, Unlimited>,
    derived: u64,
}

fn rig(n: usize, params: Value<'static>, config: Config) -> Rig {
    let answer = std::rc::Rc::new(std::cell::RefCell::new(None));
    let derive = Request::Derive { id: 1, codec: "xor", params, inputs: vec![Extent { source: 1, offset: 0, length: n as u64 }] };
    let mut store = Store::new();
    store.source_add("file:///in.bin", SourceKind::File, StoreEnd::Final(n as u64));
    let mut d = Driver::new(store, Plug { derive, answer: answer.clone() }, Doc(input(n)), Unlimited, config);
    let root = d.add_root("probe", &Value::Null, &Value::Null, Extent { source: 1, offset: 0, length: 4 }).unwrap();
    assert_eq!(d.load(root).unwrap(), RunState::Done);
    let derived = answer.borrow().expect("a source");
    Rig { d, derived }
}

fn params(chunk: i128, cp: bool, hole_at: Option<i128>) -> Value<'static> {
    let mut m = vec![(Value::Text("chunk"), Value::Int(chunk)), (Value::Text("cp"), Value::Int(cp as i128))];
    if let Some(h) = hole_at {
        m.push((Value::Text("hole_at"), Value::Int(h)));
    }
    Value::Map(m)
}

fn ext(source: u64, offset: u64, length: u64) -> Extent {
    Extent { source, offset, length }
}

#[test]
fn derived_data_is_the_codec_output_and_the_end_becomes_final() {
    let mut r = rig(100, params(8, false, None), Config::default());
    assert_eq!(r.d.store.source(r.derived).unwrap().end, StoreEnd::Unknown);
    assert_eq!(r.d.read_range(ext(r.derived, 0, 100)), decoded(100));
    assert_eq!(r.d.read_range(ext(r.derived, 90, 50)), decoded(100)[90..].to_vec());
    let end = r.d.derived_finish(r.derived).unwrap();
    assert_eq!((end.length, end.consumed, end.error), (100, Some(100), None));
    assert_eq!(r.d.store.source(r.derived).unwrap().end, StoreEnd::Final(100));
}

#[test]
fn the_derived_source_is_named_after_its_input_and_codec() {
    let r = rig(100, params(8, false, None), Config::default());
    let s = r.d.store.source(r.derived).unwrap();
    assert_eq!(s.unipath, "file:///in.bin#dat+xor:/");
    assert_eq!(s.kind, SourceKind::Derived);
    assert_eq!(s.derivation.as_ref().unwrap().codec, "xor");
}

#[test]
fn decoding_is_lazy() {
    let mut r = rig(10_000, params(16, false, None), Config::default());
    assert_eq!(r.d.read_range(ext(r.derived, 0, 20)), decoded(10_000)[..20].to_vec());
    let st = r.d.derived_stats(r.derived).unwrap();
    assert!(st.decoded <= 48, "{st:?}");
    assert_eq!(r.d.store.source(r.derived).unwrap().end, StoreEnd::Unknown);
}

#[test]
fn a_read_behind_the_window_resumes_from_the_nearest_checkpoint() {
    let n = 4000;
    let cfg = Config { derived_keep: 64, ..Config::default() };
    let mut r = rig(n, params(16, true, None), cfg);
    // First pass to the end: only checkpoints and the last 64 bytes remain.
    assert_eq!(r.d.read_range(ext(r.derived, n as u64 - 32, 32)), decoded(n)[n - 32..].to_vec());
    let first = r.d.derived_stats(r.derived).unwrap();
    assert_eq!(first.decoded, n as u64);
    assert!(r.d.store.source(r.derived).unwrap().checkpoints.len() >= 200);
    // A window in the middle decodes from the checkpoint before it, not from the start.
    assert_eq!(r.d.read_range(ext(r.derived, 2000, 10)), decoded(n)[2000..2010].to_vec());
    let second = r.d.derived_stats(r.derived).unwrap();
    assert_eq!(second.resumes, 1);
    assert!(second.decoded - first.decoded <= 32, "decoded {} more bytes", second.decoded - first.decoded);
    // A window before any checkpoint (offset 0) restarts from the start.
    assert_eq!(r.d.read_range(ext(r.derived, 0, 10)), decoded(n)[..10].to_vec());
    assert_eq!(r.d.derived_stats(r.derived).unwrap().resumes, 2);
}

#[test]
fn without_checkpoints_a_read_behind_the_window_decodes_from_the_start() {
    let n = 1000;
    let cfg = Config { derived_keep: 32, ..Config::default() };
    let mut r = rig(n, params(16, false, None), cfg);
    r.d.read_range(ext(r.derived, 900, 100));
    let first = r.d.derived_stats(r.derived).unwrap();
    assert_eq!(r.d.read_range(ext(r.derived, 100, 10)), decoded(n)[100..110].to_vec());
    let second = r.d.derived_stats(r.derived).unwrap();
    assert_eq!(second.resumes, 1);
    assert!(second.decoded - first.decoded >= 100);
}

#[test]
fn a_hole_is_recorded_and_is_not_zero_bytes() {
    let mut r = rig(64, params(8, false, Some(2)), Config::default());
    assert_eq!(r.d.read_range(ext(r.derived, 0, 16)), decoded(64)[..16].to_vec());
    assert_eq!(r.d.read_range(ext(r.derived, 8, 16)), decoded(64)[8..16].to_vec(), "short at the hole");
    assert!(r.d.read_range(ext(r.derived, 16, 8)).is_empty(), "inside the hole");
    assert_eq!(r.d.read_range(ext(r.derived, 24, 8)), decoded(64)[24..32].to_vec(), "later output stays addressable");
    let holes = &r.d.store.source(r.derived).unwrap().holes;
    assert_eq!(holes.len(), 1);
    assert_eq!((holes[0].offset, holes[0].length, holes[0].error.code.as_str()), (16, 8, "malformed"));
}
