//! The parser for the binary models of XGBoost before 3.1 (`Learner::LoadModel` of v2.0.3): an optional `binf`, the 136 bytes of
//! `LearnerModelParamLegacy`, the objective and the booster as texts with a u64 length, then the booster's own parameters and records, the
//! group of each tree, the weights of the trees of a dart booster and, if the parameters say so, a list of attributes. JSON and UBJSON models
//! are read by those parsers; a text dump is not a model. Format notes: `packages/thirdparty_pparse/docs/formats/FORMAT-xgboost.md`.
//!
//! The root is `{format: "binary", param: {base_score, num_feature, num_class, contain_extra_attrs, contain_eval_metrics, major_version,
//! minor_version, num_target, boost_from_average}, objective, booster}`. Its children, in the order of the file:
//! * `learner`: the bytes of the root's fields;
//! * gbtree and dart: `gbtree` `{num_trees, num_parallel_tree}`, then a `tree` `{index, num_nodes, num_deleted, num_feature,
//!   size_leaf_vector}` for each, with the children `param`, `nodes` and `statistics` `{count}` (20 and 16 bytes a node);
//! * gblinear: `gblinear` `{count}` and the `tensor` `{name: "weights", dtype: "F32", shape}`;
//! * `tree_info` `{groups}` (and `weight_drop` of a dart booster), but not of gblinear;
//! * `attributes` `{count}` and an `attribute` `{name, value}` for each.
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

const LEARNER: u64 = 136;
const GBTREE: u64 = 160;
const TREE: u64 = 148;
const NODE: u64 = 20;
const STAT: u64 = 16;
const GBLINEAR: u64 = 136;
const MAX_TEXT: u64 = 1 << 26;
const MAX_ATTRIBUTES: u64 = 1 << 20;
const NAMES: [&str; 9] = ["base_score", "num_feature", "num_class", "contain_extra_attrs", "contain_eval_metrics", "major_version", "minor_version", "num_target", "boost_from_average"];

const START: u64 = 0;
const TREES: u64 = 1;
const INFO: u64 = 2;
const ATTRIBUTES: u64 = 3;
const ATTRIBUTE: u64 = 4;
const DONE: u64 = 5;

fn le(b: &[u8]) -> u64 {
    b.iter().rev().fold(0, |n, c| n << 8 | u64::from(*c))
}

fn is_objective(b: &[u8]) -> bool {
    let mut colon = false;
    b.first().is_some_and(u8::is_ascii_lowercase)
        && b.iter().all(|c| {
            if *c == b':' && !colon {
                colon = true;
                return true;
            }
            c.is_ascii_lowercase() || c.is_ascii_digit() || *c == b'_'
        })
        && b.last() != Some(&b':')
}

/// The learner's parameters at the start of `b`, confirmed by the objective after them.
fn is_param_block(b: &[u8]) -> bool {
    let Some(head) = b.get(..LEARNER as usize + 8) else { return false };
    let w = |i: usize| le(&head[4 * i..4 * i + 4]);
    let length = le(&head[LEARNER as usize..]);
    let text = &b[LEARNER as usize + 8..][..(length.min(64) as usize).min(b.len() - LEARNER as usize - 8)];
    (1..1 << 31).contains(&w(1)) && w(2) < 1 << 24 && w(3) <= 1 && w(4) <= 1 && head[36..LEARNER as usize].iter().all(|c| *c == 0) && (1..=64).contains(&length) && text.len() as u64 == length && is_objective(text)
}

#[derive(Default, Clone)]
struct St {
    stage: u64,
    at: u64,
    /// 0 gbtree, 1 dart, 2 gblinear.
    booster: u64,
    extra: u64,
    trees: u64,
    tree: u64,
    left: u64,
}

impl State for St {
    fn decode(v: &Value, _: Span) -> Option<St> {
        if *v == Value::Null {
            return Some(St::default());
        }
        let mut r = StateReader::new(v, "v")?;
        let mut st = St::default();
        for f in [&mut st.stage, &mut st.at, &mut st.booster, &mut st.extra, &mut st.trees, &mut st.tree, &mut st.left] {
            *f = r.u64()?;
        }
        Some(st)
    }
    fn encode(&self, _: &mut Pool) -> PV {
        let mut v = vec![PV::Str("v")];
        v.extend([self.stage, self.at, self.booster, self.extra, self.trees, self.tree, self.left].map(PV::int));
        PV::List(v)
    }
}

fn i32v(n: u64) -> PV {
    PV::Int(i128::from(n as u32 as i32))
}

impl St {
    /// A text with a u64 length at `at`.
    fn text<'f>(f: &'f File, at: u64) -> Result<&'f [u8], Stop> {
        let length = f.u64(at)?;
        if length > MAX_TEXT {
            return bad("a text is longer than it can be");
        }
        Ok(f.get(at + 8, length)?)
    }

    fn start(&mut self, f: &File, out: &mut Out) -> Result<(), Stop> {
        let head = f.up_to(0, 4)?;
        if head == b"bs64" {
            out.root(PV::map(vec![("format", PV::Str("bs64"))]));
            return unsupported("the model is in base64, which XGBoost has not read since 1.0");
        }
        let magic = if head == b"binf" { 4 } else { 0 };
        let block = f.up_to(magic, LEARNER + 72)?;
        if !is_param_block(block) {
            return if (block.len() as u64) < LEARNER + 72 { Err(Stop::Miss(pparse_sdk::reads::Miss::Cut)) } else { bad("it does not begin as a binary XGBoost model") };
        }
        let b = f.get(magic, LEARNER)?;
        let w = |i: usize| le(&b[4 * i..4 * i + 4]);
        let objective = St::text(f, magic + LEARNER)?;
        let at = magic + LEARNER + 8 + objective.len() as u64;
        let booster = St::text(f, at)?;
        self.booster = match booster {
            b"gbtree" => 0,
            b"dart" => 1,
            b"gblinear" => 2,
            _ => return unsupported("the booster is of a kind that is not known"),
        };
        self.extra = w(3);
        self.at = at + 8 + booster.len() as u64;
        let mut param = vec![(NAMES[0], PV::Float32(w(0) as u32))];
        for (i, name) in NAMES.iter().enumerate().skip(1) {
            param.push((*name, if matches!(i, 1 | 5 | 6 | 7) { PV::int(w(i)) } else { i32v(w(i)) }));
        }
        let (objective, booster) = (out.text(objective), out.text(booster));
        out.root(PV::map(vec![("format", PV::Str("binary")), ("param", PV::map(param)), ("objective", objective), ("booster", booster)]));
        out.add(NodeTarget::SelfNode, "learner", Some((0, self.at)), PV::map(vec![]));
        if self.booster == 2 {
            let count = f.u64(self.at + GBLINEAR)?;
            let Some(size) = count.checked_mul(4).filter(|n| *n < 1 << 62) else { return bad("a list is longer than it can be") };
            f.has(self.at + GBLINEAR + 8, size)?;
            out.add(NodeTarget::SelfNode, "gblinear", Some((self.at, GBLINEAR + 8)), PV::map(vec![("count", PV::int(count))]));
            let shape = PV::List(vec![PV::int(count)]);
            out.add(NodeTarget::SelfNode, "tensor", Some((self.at + GBLINEAR + 8, size)), PV::map(vec![("name", PV::Str("weights")), ("dtype", PV::Str("F32")), ("shape", shape)]));
            self.at += GBLINEAR + 8 + size;
            self.stage = ATTRIBUTES;
            return Ok(());
        }
        let p = f.get(self.at, 8)?;
        let (trees, parallel) = (le(&p[..4]) as u32 as i32, le(&p[4..]) as u32 as i32);
        if trees < 0 {
            return bad("the number of trees is less than zero");
        }
        f.has(self.at, GBTREE)?;
        out.add(NodeTarget::SelfNode, "gbtree", Some((self.at, GBTREE)), PV::map(vec![("num_trees", PV::Int(trees.into())), ("num_parallel_tree", PV::Int(parallel.into()))]));
        self.trees = trees as u64;
        self.at += GBTREE;
        self.stage = TREES;
        Ok(())
    }

    fn tree(&mut self, f: &File, out: &mut Out) -> Result<(), Stop> {
        if self.tree == self.trees {
            self.stage = INFO;
            return Ok(());
        }
        let p = f.get(self.at, 24)?;
        let w = |i: usize| le(&p[4 * i..4 * i + 4]);
        let (count, deleted) = (w(1) as u32 as i32, w(2) as u32 as i32);
        if count <= 0 || !(0..count).contains(&deleted) {
            return bad("a tree has a number of nodes that it cannot have");
        }
        let count = count as u64;
        let size = TREE + count * (NODE + STAT);
        f.has(self.at, size)?;
        let v = vec![("index", PV::int(self.tree)), ("num_nodes", PV::int(count)), ("num_deleted", PV::int(deleted as u64)), ("num_feature", PV::int(w(4))), ("size_leaf_vector", PV::int(w(5)))];
        let tree = out.add(NodeTarget::SelfNode, "tree", Some((self.at, size)), PV::map(v));
        out.add(tree, "param", Some((self.at, TREE)), PV::map(vec![]));
        out.add(tree, "nodes", Some((self.at + TREE, count * NODE)), PV::map(vec![("count", PV::int(count))]));
        out.add(tree, "statistics", Some((self.at + TREE + count * NODE, count * STAT)), PV::map(vec![("count", PV::int(count))]));
        self.at += size;
        self.tree += 1;
        Ok(())
    }

    fn info(&mut self, f: &File, out: &mut Out) -> Result<(), Stop> {
        let n = self.trees;
        f.has(self.at, 4 * n)?;
        let groups = f.get(self.at, 4 * n)?.chunks_exact(4).map(|c| i32v(le(c))).collect();
        let mut v = vec![("groups", PV::List(groups))];
        let mut length = 4 * n;
        if self.booster == 1 && n > 0 {
            if f.u64(self.at + length)? != n {
                return bad("a dart booster does not have a weight for each tree");
            }
            f.has(self.at + length + 8, 4 * n)?;
            let drops: Vec<PV> = f.get(self.at + length + 8, 4 * n)?.chunks_exact(4).map(|c| PV::Float32(le(c) as u32)).collect();
            v.push(("weight_drop", PV::List(drops)));
            length += 8 + 4 * n;
        }
        out.add(NodeTarget::SelfNode, "tree_info", Some((self.at, length)), PV::map(v));
        self.at += length;
        self.stage = ATTRIBUTES;
        Ok(())
    }

    fn attributes(&mut self, f: &File, out: &mut Out) -> Result<(), Stop> {
        if self.extra == 0 {
            self.stage = DONE;
            return Ok(());
        }
        let count = f.u64(self.at)?;
        if count > MAX_ATTRIBUTES {
            return bad("a list is longer than it can be");
        }
        out.add(NodeTarget::SelfNode, "attributes", Some((self.at, 8)), PV::map(vec![("count", PV::int(count))]));
        self.at += 8;
        self.left = count;
        self.stage = ATTRIBUTE;
        Ok(())
    }

    fn attribute(&mut self, f: &File, out: &mut Out) -> Result<(), Stop> {
        if self.left == 0 {
            self.stage = DONE;
            return Ok(());
        }
        let name = St::text(f, self.at)?;
        let value = St::text(f, self.at + 8 + name.len() as u64)?;
        let size = 16 + (name.len() + value.len()) as u64;
        let v = vec![("name", out.text(name)), ("value", out.text(value))];
        out.add(NodeTarget::SelfNode, "attribute", Some((self.at, size)), PV::map(v));
        self.at += size;
        self.left -= 1;
        Ok(())
    }
}

impl Walk for St {
    const CUT: &'static str = "the file ends before what the model says";

    fn next(&mut self, f: &File, out: &mut Out) -> Result<bool, Stop> {
        let saved = self.clone();
        let done = match self.stage {
            START => self.start(f, out),
            TREES => self.tree(f, out),
            INFO => self.info(f, out),
            ATTRIBUTES => self.attributes(f, out),
            ATTRIBUTE => self.attribute(f, out),
            _ => Ok(()),
        };
        if let Err(Stop::Miss(m)) = done {
            *self = saved;
            return Err(Stop::Miss(m));
        }
        done.map(|_| self.stage == DONE)
    }

    fn length(&self, whole: u64) -> u64 {
        if self.stage == DONE { self.at.min(whole) } else { whole }
    }
}

#[derive(Default)]
pub struct Xgboost(Walker<St>);

impl Plugin for Xgboost {
    fn manifest() -> Manifest<'static> {
        Manifest {
            id: "xgboost",
            version: "0.1.0",
            kind: Kind::Native,
            abi_version: 1,
            architecture: None,
            roles: vec![Role::Parser],
            identification: Identification {
                // binf is optional, and older files are only `.model`: the probe looks for the learner's parameters and the objective after them.
                extensions: vec![".xgb", ".xgboost", ".model"],
                magic: vec![(0, b"binf"), (0, b"bs64")],
                rank: Rank::Structure,
                supersedes: vec![],
                load_policy: LoadPolicy::Full,
                claims: vec![],
                container: None,
            },
            profiles: vec![],
            unipath_drivers: vec!["ns+xgboost"],
            value_layout_cddl: None,
            runtime_requirements: vec![],
            inputs: 1,
            takes: vec![],
        }
    }

    fn new() -> Self {
        Xgboost::default()
    }

    fn probe(&mut self, _name: &str, input: &Input) -> Probe {
        probe_head(input, 4 + LEARNER + 72, |b| Probe::Is(b.starts_with(b"bs64") || is_param_block(b.strip_prefix(b"binf".as_slice()).unwrap_or(b))))
    }

    fn step<'a>(&'a mut self, input: &'a Input<'a>) -> Output<'a> {
        self.0.step(input)
    }
}

export_plugin!(pparse_plugin_v1_xgboost, Xgboost);
