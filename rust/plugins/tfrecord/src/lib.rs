//! The parser for TFRecord, TensorFlow's file of records, and the event files of TensorBoard, which are such files.
//! Format notes: `packages/thirdparty_pparse/docs/formats/FORMAT-tfrecord.md`.
//!
//! The root's value is `{format: "records"}`, or `{format: "events", version}` if the first record says that TensorBoard reads the
//! file; a file without records has no value. Each `record` is a child whose span is its bytes, without the framing, and whose value is `{name, crc32c, checksum}`: the
//! name is its number, `crc32c` the checksum as it is stored (masked), and `checksum` what became of it: `verified`, `mismatch`
//! (an error too), or `unverified` after the first 16 MiB, so that a large file is not read whole.
//!
//! A record of an event file also has `{wall_time, step, what}`, and is opened as an event, with the profile `tf-event`. If it has a
//! graph (`what` is `graph_def` or `meta_graph_def`), a `graph` child of the root follows it, `{name: "1/graph_def"}`, opened as that.
//!
//! What the records of other files are is not written in them. Mostly it is `ns+tf-example`.
//! A length that is damaged ends the file: where the next record begins is not known then.
#![cfg_attr(target_arch = "wasm32", no_std)]
#![deny(unsafe_code)]

extern crate alloc;

use alloc::vec;
use alloc::vec::Vec;
use pparse_digest::crc32c;
use pparse_protodesc::wire::{Varint, varint};
use pparse_sdk::cbor::Value;
use pparse_sdk::live::{Cx, Flow, Live, State};
use pparse_sdk::msg::*;
use pparse_sdk::pool::*;
use pparse_sdk::reads::{Miss, Reads};
use pparse_sdk::{Plugin, Probe, export_plugin};

/// The length and its checksum, and the checksum of the record after it.
const HEADER: u64 = 12;
const TRAILER: u64 = 4;
const CHECKED: u64 = 16 << 20;
/// Longer records are not read here: the host makes their checksum.
const SMALL: u64 = 32 << 10;
/// The fields of an event that are looked at are in its first bytes.
const FRONT: u64 = 48;
const PROBED: u64 = 4096;
const WINDOW: u64 = 64 << 10;
/// What is kept of the file before it is read again.
const KEEP: u64 = 1 << 20;
const OPS: usize = 1024;
/// The fields of an event of which it has one.
const WHAT: [&str; 7] = ["file_version", "graph_def", "summary", "log_message", "session_log", "tagged_run_metadata", "meta_graph_def"];

const R_BYTES: u64 = 1;
const R_DIGEST: u64 = 2;

#[derive(Default)]
struct St {
    /// The next record, from the start of the file, and its number.
    at: u64,
    count: u64,
    /// How many bytes were checked.
    checked: u64,
    /// The version of an event file.
    events: Option<u64>,
    reads: Reads,
}

impl State for St {
    fn decode(v: &Value, _: Span) -> Option<St> {
        if *v == Value::Null {
            return Some(St::default());
        }
        let mut r = StateReader::new(v, "r")?;
        Some(St { at: r.u64()?, count: r.u64()?, checked: r.u64()?, events: r.u64()?.checked_sub(1), reads: Reads::read(&mut r)? })
    }

    fn encode(&self, pool: &mut Pool) -> PV {
        let [at, count, checked, events] = [self.at, self.count, self.checked, self.events.map_or(0, |v| v + 1)].map(PV::int);
        PV::List(vec![PV::Str("r"), at, count, checked, events, self.reads.encode(pool)])
    }
}

fn masked(crc: u32) -> u32 {
    crc.rotate_right(15).wrapping_add(0xa282_ead8)
}

/// The length in a header, if its checksum is right.
fn length(h: &[u8]) -> Option<u64> {
    let (n, rest) = h.split_first_chunk::<8>()?;
    (rest.get(..4)? == masked(crc32c(n)).to_le_bytes()).then(|| u64::from_le_bytes(*n))
}

/// What the first bytes of an event say.
#[derive(Default)]
struct Event {
    /// The bits of the time.
    time: Option<u64>,
    step: i64,
    /// Which of `WHAT`, where it is, and its length.
    what: Option<(usize, u64, u64)>,
}

fn event(b: &[u8]) -> Event {
    let (mut out, mut at) = (Event::default(), 0);
    let next = |at: usize| match varint(b.get(at..).unwrap_or(&[])) {
        Varint::Is(n, used) => Some((n, at + used)),
        _ => None,
    };
    while let Some((tag, after)) = next(at) {
        at = match tag {
            9 => {
                let Some(t) = b.get(after..).and_then(|b| b.first_chunk::<8>()) else { break };
                out.time = Some(u64::from_le_bytes(*t));
                after + 8
            }
            16 => {
                let Some((n, after)) = next(after) else { break };
                out.step = n as i64;
                after
            }
            _ => {
                if tag & 7 == 2
                    && (3..=9).contains(&(tag >> 3))
                    && let Some((n, after)) = next(after)
                {
                    out.what = Some(((tag >> 3) as usize - 3, after as u64, n));
                }
                break;
            }
        };
    }
    out
}

/// `brain.Event:2` in the first event of a file.
fn version(b: &[u8], e: &Event) -> Option<u64> {
    let (0, at, n) = e.what? else { return None };
    match b.get(at as usize..)?.get(..usize::try_from(n).ok()?)?.strip_prefix(b"brain.Event:")? {
        [c @ b'1'..=b'9'] => Some((c - b'0').into()),
        _ => None,
    }
}

impl St {
    /// One record. `false`: the file has no more.
    fn record(&mut self, cx: &mut Cx, input: &Input) -> Result<bool, Step> {
        let span = input.span;
        let left = span.length - self.at;
        if left == 0 {
            return Ok(false);
        }
        let start = span.offset + self.at;
        let head = self.reads.near(start, HEADER, WINDOW)?;
        let cut = Step::Fail(ErrorCode::Truncated, "the file ends inside a record");
        if (head.len() as u64) < HEADER {
            return Err(cut);
        }
        let Some(n) = length(head) else {
            return Err(if self.count == 0 {
                Step::Fail(ErrorCode::Unsupported, "not a TFRecord file: the length of the first record does not have the checksum after it")
            } else {
                Step::Fail(ErrorCode::Malformed, "the length of a record does not have the checksum after it")
            });
        };
        if n > left - HEADER || TRAILER > left - HEADER - n {
            return Err(cut);
        }
        let at = start + HEADER;
        let check = n <= CHECKED - self.checked;
        // All that is needed is asked for at once.
        let body = if check && n <= SMALL { Some(self.reads.near(at, n, WINDOW)) } else { None };
        let front = self.reads.near(at, n.min(FRONT), FRONT);
        let trailer = self.reads.near(at + n, TRAILER, TRAILER + HEADER);
        let (body, front, trailer) = (body.transpose()?, front?, trailer?);
        let Some(stored) = trailer.first_chunk::<4>().filter(|_| body.is_none_or(|b| b.len() as u64 == n)).map(|b| u32::from_le_bytes(*b)) else { return Err(cut) };
        let crc = match body {
            Some(b) => Some(crc32c(b)),
            None if check => {
                let Some(r) = input.replies.iter().find(|r| r.id == R_DIGEST) else {
                    return Err(Step::Ask(PReq::Digest { id: R_DIGEST, algorithm: Algorithm::Crc32c, range: Range { source: span.source, offset: at, length: n } }));
                };
                let ReplyResult::Digest(d) = &r.result else { return Err(cut) };
                Some(d.iter().fold(0u32, |n, c| n << 8 | u32::from(*c)))
            }
            None => None,
        };
        let checksum = crc.map_or("unverified", |c| if masked(c) == stored { "verified" } else { "mismatch" });

        let e = event(front);
        if self.count == 0 {
            self.events = version(front, &e).filter(|_| checksum == "verified");
            cx.ops.push(POp::Set { node: NodeTarget::SelfNode, path: Vec::new(), value: PV::map(self.about()) });
        }
        let local = cx.ops.len() as u64;
        let mut value = vec![("name", cx.pool.text(&digits(self.count))), ("crc32c", PV::int(stored.into())), ("checksum", PV::Str(checksum))];
        let events = self.events.is_some() && checksum != "mismatch";
        if events {
            value.push(("wall_time", PV::Float64(e.time.unwrap_or(0))));
            value.push(("step", PV::Int(e.step.into())));
            value.push(("what", e.what.map_or(PV::Null, |w| PV::Str(WHAT[w.0]))));
        }
        let place = Span { source: span.source, offset: at, length: n };
        cx.ops.push(POp::Add { local, parent: NodeTarget::SelfNode, kind: "record", span: Some(place), value: PV::map(value) });
        if checksum == "mismatch" {
            cx.ops.push(POp::Error { node: NodeTarget::Local(local), code: ErrorCode::Malformed, message: "the record does not have the checksum that is stored with it" });
        }
        if events && n > 0 {
            Self::open(cx, local, "tf-event", place);
            if let Some((what @ (1 | 6), from, size)) = e.what
                && from.checked_add(size).is_some_and(|end| end <= n)
            {
                let span = Span { offset: at + from, length: size, ..place };
                let name = cx.pool.text(&[&digits(self.count)[..], b"/", WHAT[what].as_bytes()].concat());
                let local = cx.ops.len() as u64;
                cx.ops.push(POp::Add { local, parent: NodeTarget::SelfNode, kind: "graph", span: Some(span), value: PV::map(vec![("name", name)]) });
                Self::open(cx, local, if what == 1 { "tf-graph" } else { "tf-meta-graph" }, span);
            }
        }
        if check {
            self.checked += n;
        }
        self.count += 1;
        self.at += HEADER + n + TRAILER;
        Ok(true)
    }

    /// The message under a node.
    fn open(cx: &mut Cx, node: u64, profile: &str, span: Span) {
        let (local, fixed) = (cx.ops.len() as u64, PFixed::Profile(cx.pool.add_slice(profile.as_bytes())));
        cx.ops.push(POp::Thunk { local, parent: NodeTarget::Local(node), parser: "protobuf".into(), fixed, init: PV::Null, span, required: false, kind: None });
    }

    fn about(&self) -> Vec<(&'static str, PV)> {
        match self.events {
            Some(v) => vec![("format", PV::Str("events")), ("version", PV::int(v))],
            None => vec![("format", PV::Str("records"))],
        }
    }
}

fn digits(mut n: u64) -> Vec<u8> {
    let mut out = Vec::new();
    loop {
        out.insert(0, b'0' + (n % 10) as u8);
        n /= 10;
        if n == 0 {
            return out;
        }
    }
}

/// Why a step stops.
enum Step {
    Miss(Miss),
    Ask(PReq),
    Fail(ErrorCode, &'static str),
}

impl From<Miss> for Step {
    fn from(m: Miss) -> Step {
        Step::Miss(m)
    }
}

#[derive(Default)]
pub struct TfRecord {
    live: Live<St>,
}

impl Plugin for TfRecord {
    fn manifest() -> Manifest<'static> {
        Manifest {
            id: "tfrecord",
            version: "0.1.0",
            kind: Kind::Native,
            abi_version: 1,
            architecture: None,
            roles: vec![Role::Parser],
            identification: Identification {
                extensions: vec![".tfrecord", ".tfrecords", ".tfrec", ".tfevents"],
                // The upper half of a length below 4 GiB. The names of event files do not end with an extension.
                magic: vec![(4, &[0; 4])],
                rank: Rank::Structure,
                supersedes: vec![],
                load_policy: LoadPolicy::Full,
                claims: vec![],
                container: Some(Container { enumerates: true, random_access: false }),
            },
            profiles: vec![],
            unipath_drivers: vec!["ns+tfrecord"],
            value_layout_cddl: None,
            runtime_requirements: vec![],
            inputs: 1,
            takes: vec![],
        }
    }

    fn new() -> Self {
        TfRecord::default()
    }

    /// The first length has its checksum, and so has the record if it is short.
    fn probe(&mut self, _name: &str, input: &Input) -> Probe {
        let span = input.span;
        // No record at all is a file too, of which only the name says something.
        if span.length == 0 {
            return Probe::Unknown;
        }
        let Some(w) = input.windows.first() else {
            return Probe::Read(vec![(R_BYTES, Range { source: span.source, offset: span.offset, length: PROBED.min(span.length) })]);
        };
        let Some(n) = length(w.data) else { return Probe::Is(false) };
        let rest = &w.data[HEADER as usize..];
        let whole = usize::try_from(n).ok().and_then(|n| rest.split_at_checked(n)).and_then(|(b, rest)| Some((b, rest.first_chunk::<4>()?)));
        Probe::Is(whole.is_none_or(|(b, stored)| *stored == masked(crc32c(b)).to_le_bytes()))
    }

    fn step<'a>(&'a mut self, input: &'a Input<'a>) -> Output<'a> {
        self.live.step(input, |cx, st| {
            let span = input.span;
            st.reads.take(input, R_BYTES, span.offset + span.length);
            loop {
                if cx.ops.len() >= OPS {
                    return Flow::Again;
                }
                match st.record(cx, input) {
                    // A digest that was asked for is of the record it was asked for.
                    Ok(true) if !input.replies.is_empty() => return Flow::Again,
                    Ok(true) => {}
                    Ok(false) => return Flow::Done(span.length),
                    Err(Step::Miss(Miss::Need)) => {
                        if st.reads.size() > KEEP {
                            st.reads.clear();
                            return Flow::Again;
                        }
                        return st.reads.ask(input, R_BYTES);
                    }
                    Err(Step::Miss(Miss::Cut)) => return Flow::Fail(ErrorCode::Truncated, "the file ends inside a record"),
                    Err(Step::Ask(r)) => return Flow::Wait(vec![r]),
                    Err(Step::Fail(code, message)) => return Flow::Fail(code, message),
                }
            }
        })
    }
}

export_plugin!(pparse_plugin_v1_tfrecord, TfRecord);
