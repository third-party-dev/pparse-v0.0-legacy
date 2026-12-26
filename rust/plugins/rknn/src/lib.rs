//! The parser for models for Rockchip's NPUs (`.rknn`). Format notes: `packages/thirdparty_pparse/docs/formats/FORMAT-rknn.md`.
//!
//! The root is `{version}`, with a child for each part: `payload` is what the compiler made, and is opened with the profile `rknn-model` if it is a flatbuffer (which also reads a file that is only that); `graph` is JSON, and so is `custom`, which comes with `library` and
//! the binaries that it names. In files for the RV1106 (versions 0x1003 and 0x1004) the payload has parts of its own: `metadata` (JSON in base64, or a flatbuffer for the profile `rknn-rv1106`), a `task` `{name, words}` for each step of the NPU, whose
//! span is its commands, and `weights`. In an encrypted file everything is `ciphertext`.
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

const JSON: u64 = 4 << 20;
const RV: [u64; 2] = [0x1003, 0x1004];
const TASKS: u64 = 50_000;

#[derive(Default)]
struct St {
    /// 0 at the start, 1 for the payload, 2 for its tasks, 3 for the graph, 4 for what a custom operator needs, 5 for the rest.
    stage: u64,
    version: u64,
    /// The payload.
    start: u64,
    end: u64,
    /// Where the next part is.
    at: u64,
    /// Where their table is, how many there are, and how many are done.
    tasks: u64,
    count: u64,
    index: u64,
    /// Of all tasks.
    commands: u64,
    stop: u64,
}

impl State for St {
    fn decode(v: &Value, _: Span) -> Option<St> {
        if *v == Value::Null {
            return Some(St::default());
        }
        let mut r = StateReader::new(v, "r")?;
        Some(St { stage: r.u64()?, version: r.u64()?, start: r.u64()?, end: r.u64()?, at: r.u64()?, tasks: r.u64()?, count: r.u64()?, index: r.u64()?, commands: r.u64()?, stop: r.u64()? })
    }
    fn encode(&self, _: &mut Pool) -> PV {
        PV::List(vec![PV::Str("r"), PV::int(self.stage), PV::int(self.version), PV::int(self.start), PV::int(self.end), PV::int(self.at), PV::int(self.tasks), PV::int(self.count), PV::int(self.index), PV::int(self.commands), PV::int(self.stop)])
    }
}

fn part(out: &mut Out, name: &'static str, at: u64, size: u64) -> NodeTarget {
    out.add(NodeTarget::SelfNode, name, Some((at, size)), PV::map(vec![("name", PV::Str(name))]))
}

/// Is it a flatbuffer of a version that the profile knows?
fn known(f: &File, at: u64, size: u64) -> Result<bool, Stop> {
    if size < 16 || f.around(at + 4, 4)? != b"RKNN" {
        return Ok(false);
    }
    let table = f.number(at, 4, false)?;
    if table + 4 > size {
        return Ok(false);
    }
    let Some(names) = (at + table).checked_add_signed(-i64::from(f.number(at + table, 4, false)? as u32 as i32)).filter(|n| *n > at && *n + 6 <= at + size) else { return Ok(false) };
    let field = if f.number(names, 2, false)? >= 6 { f.number(names + 4, 2, false)? } else { 0 };
    Ok(field > 0 && table + field + 4 <= size && matches!(f.number(at + table + field, 4, false)?, 1 | 6))
}

impl St {
    /// The parts of a payload for the RV1106, if it has them.
    fn camera(&mut self, f: &File, out: &mut Out) -> Result<bool, Stop> {
        let (h, end) = (self.start, self.end);
        if end - h < 64 {
            return Ok(false);
        }
        let n = |i: u64| f.number(h + 4 * i, 4, false);
        let (length, table, count, commands) = (n(0)?, n(1)?, n(2)?, n(3)?);
        let old = self.version == RV[0];
        if !(8..=end - h - 64).contains(&length) || !(1..=TASKS).contains(&count) || table != (40 * count).next_multiple_of(64) || commands == 0 || commands % 8 != 0 {
            return Ok(false);
        }
        let metadata = if old { h + 64 } else { end - length };
        let tasks = if old { h + (64 + length).next_multiple_of(64) } else { h + 64 };
        let first = tasks + table;
        let stop = first + commands;
        let last = if old { end } else { metadata };
        if stop > last || !old && f.around(metadata + 4, 4)? != b"RKNN" {
            return Ok(false);
        }
        let text = old && f.around(metadata, 4)?.iter().all(|c| c.is_ascii_alphanumeric() || matches!(c, b'+' | b'/' | b'='));
        if old && !text {
            return Ok(false);
        }
        let place = (metadata, length);
        let mut v = vec![("name", PV::Str("metadata"))];
        if old {
            v.push(("encoding", PV::Str("base64")));
        }
        let node = out.add(NodeTarget::SelfNode, "metadata", Some(place), PV::map(v));
        if !old {
            out.open(node, "flatbuffers", "rknn-rv1106", place);
        }
        if stop < last {
            part(out, "weights", stop, last - stop);
        }
        (self.stage, self.tasks, self.count, self.commands, self.stop) = (2, tasks, count, first, stop);
        Ok(true)
    }

    fn task(&mut self, f: &File, out: &mut Out) -> Result<(), Stop> {
        let row = self.tasks + 40 * self.index;
        let w = f.around(row, 40)?.chunks_exact(4).map(|b| u64::from(u32::from_le_bytes([b[0], b[1], b[2], b[3]]))).collect::<Vec<_>>();
        let i = if self.version == RV[0] { 0 } else { 6 };
        let (size, place) = (8 * w[i], w[i + 2] | w[i + 3] << 32);
        if place % 8 != 0 || place.checked_add(size).is_none_or(|e| e > self.stop - self.commands) {
            return bad("the commands of a task are not where the others are");
        }
        let v = vec![("name", out.text(&digits(self.index))), ("words", PV::List(w.iter().map(|n| PV::int(*n)).collect()))];
        out.add(NodeTarget::SelfNode, "task", Some((self.commands + place, size)), PV::map(v));
        self.index += 1;
        Ok(())
    }

    /// A length and a text as JSON; where it ends.
    fn json(&self, f: &File, out: &mut Out, name: &'static str) -> Result<u64, Stop> {
        let size = f.number(self.at, 8, false)?;
        if size == 0 || size > JSON {
            return bad("there is no JSON where it should be");
        }
        let place = (self.at + 8, size);
        f.has(place.0, size)?;
        let node = part(out, name, place.0, size);
        out.open(node, "json", "", place);
        Ok(place.0 + size)
    }
}

impl Walk for St {
    const CUT: &'static str = "the file ends before what its header says";

    fn next(&mut self, f: &File, out: &mut Out) -> Result<bool, Stop> {
        match self.stage {
            0 => {
                let magic = f.around(0, 8)?;
                if magic == b"CYPTRKNN" {
                    out.root(PV::map(vec![("version", PV::Null)]));
                    part(out, "ciphertext", 8, f.end() - 8);
                    return unsupported("the model is encrypted");
                }
                if !magic.starts_with(b"RKNN") {
                    return bad("it does not begin as a model for Rockchip");
                }
                let (version, size) = (f.number(8, 8, false)?, f.number(16, 8, false)?);
                out.root(PV::map(vec![("version", PV::int(version))]));
                if !matches!(version, 1 | 2 | 6 | 0x1003 | 0x1004) {
                    return unsupported("this version is not known");
                }
                // One toolkit wrote version 2 with the shorter header of version 1.
                let short = version == 1 || version == 2 && size == 0 && f.around(24, 9)?[8] == b'{' && (1..=JSON).contains(&f.number(24, 8, false)?);
                self.start = if short { 24 } else { 64 };
                self.end = self.start.checked_add(size).ok_or(Miss::Cut)?;
                (self.stage, self.version) = (1, version);
            }
            1 => {
                let (at, size) = (self.start, self.end - self.start);
                f.has(at, size)?;
                (self.stage, self.at) = (3, self.end);
                if RV.contains(&self.version) && self.camera(f, out)? {
                    return Ok(false);
                }
                if size > 0 {
                    let open = matches!(self.version, 2 | 6) && known(f, at, size)?;
                    let node = part(out, "payload", at, size);
                    if open {
                        out.open(node, "flatbuffers", "rknn-model", (at, size));
                    } else if self.version != 1 {
                        out.error(node, ErrorCode::Unsupported, "what the compiler made is not known");
                    }
                }
            }
            2 if self.index < self.count => self.task(f, out)?,
            2 => self.stage = 3,
            3 => {
                self.at = self.json(f, out, "graph")?;
                self.stage = if self.version == 2 && self.start == 24 { 4 } else { 5 };
            }
            4 => {
                let next = self.json(f, out, "custom")?;
                let size = f.number(next, 8, false)?;
                f.has(next + 8, size)?;
                part(out, "library", next + 8, size);
                (self.at, self.stage) = (next + 8 + size, 5);
            }
            _ => {
                if self.at < f.end() {
                    part(out, "rest", self.at, f.end() - self.at);
                }
                return Ok(true);
            }
        }
        Ok(false)
    }
}

fn look(b: &[u8], _: u64) -> bool {
    b.starts_with(b"CYPTRKNN") || b.len() >= 24 && b.starts_with(b"RKNN")
}

#[derive(Default)]
pub struct Rknn(Walker<St>);

impl Plugin for Rknn {
    fn manifest() -> Manifest<'static> {
        Manifest {
            id: "rknn",
            version: "0.1.0",
            kind: Kind::Native,
            abi_version: 1,
            architecture: None,
            roles: vec![Role::Parser],
            identification: Identification {
                extensions: vec![".rknn"],
                magic: vec![(0, b"RKNN"), (0, b"CYPTRKNN")],
                rank: Rank::Structure,
                supersedes: vec![],
                load_policy: LoadPolicy::Full,
                claims: vec![],
                container: Some(Container { enumerates: true, random_access: false }),
            },
            profiles: vec![],
            unipath_drivers: vec!["ns+rknn"],
            value_layout_cddl: None,
            runtime_requirements: vec![],
            inputs: 1,
            takes: vec![],
        }
    }

    fn new() -> Self {
        Rknn::default()
    }

    fn probe(&mut self, _name: &str, input: &Input) -> Probe {
        probe_head(input, 64, |b| Probe::Is(look(b, input.span.length)))
    }

    fn step<'a>(&'a mut self, input: &'a Input<'a>) -> Output<'a> {
        self.0.step(input)
    }
}

export_plugin!(pparse_plugin_v1_rknn, Rknn);
