//! The parser for the text models of LightGBM (`Booster.save_model`, `LightGBM_model.txt`): the line `tree`, a header of
//! `key=value` lines up to a blank line, the trees (as many and as long as `tree_sizes` says), `end of trees`, and the blocks
//! `feature_importances:`, `parameters:` ... `end of parameters`, `parser:` ... `end of parser` and the line `pandas_categorical:`.
//! Format notes: `packages/thirdparty_pparse/docs/formats/FORMAT-lightgbm.md`.
//!
//! The root is `{format: "lightgbm", version, header: {key: text, or true for a line without "="}, tree_sizes, trees_offset}`. A `tree` child
//! for each tree is `{index, KEY: VALUE}`: `num_leaves`, `num_cat` and `is_linear` integers, `shrinkage` a float, and other keys as texts in
//! `unknown`. Its one child is an `object` with a member for each array, whose leaf `list` has the integers or floats as its value and the words
//! as its span: so `ns+lightgbm:/3/threshold` is the thresholds of the fourth tree. After the trees come the children `feature_importances` `{name: count}`,
//! `parameters` `{name: text}`, `parser` `[line]` and `pandas_categorical` (its JSON as text), each when the file has it. The text has no mark
//! at its end: a model is whole once `end of parameters` has been read and every line has its end.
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

/// Of the header, and of what follows the trees.
const MAX_PART: u64 = 1 << 26;
const MAX_TREE: u64 = 1 << 26;
const MAX_TREES: usize = 1 << 20;
const INT_ARRAYS: [&[u8]; 10] = [b"split_feature", b"decision_type", b"left_child", b"right_child", b"leaf_count", b"internal_count", b"cat_boundaries", b"cat_threshold", b"num_features", b"leaf_features"];
const FLOAT_ARRAYS: [&[u8]; 8] = [b"split_gain", b"threshold", b"leaf_value", b"leaf_weight", b"internal_value", b"internal_weight", b"leaf_const", b"leaf_coeff"];
const INT_SCALARS: [&[u8]; 3] = [b"num_leaves", b"num_cat", b"is_linear"];
const KEYS: [&str; 22] = [
    "split_feature", "decision_type", "left_child", "right_child", "leaf_count", "internal_count", "cat_boundaries", "cat_threshold", "num_features", "leaf_features", "split_gain", "threshold",
    "leaf_value", "leaf_weight", "internal_value", "internal_weight", "leaf_const", "leaf_coeff", "num_leaves", "num_cat", "is_linear", "shrinkage",
];

const HEADER: u64 = 0;
const TREES: u64 = 1;
const TRAILER: u64 = 2;
const DONE: u64 = 3;
/// Of `flags`: `end of trees` has been read; the parameters have.
const TREES_END: u64 = 1;
const PARAMETERS: u64 = 2;

/// `sizes`: of the trees, from `tree_sizes`; `at`: where the next part is; `first`: where the trees begin.
#[derive(Default)]
struct St {
    stage: u64,
    at: u64,
    first: u64,
    index: u64,
    sizes: Vec<u64>,
    end: u64,
    flags: u64,
}

impl State for St {
    fn decode(v: &Value, _: Span) -> Option<St> {
        if *v == Value::Null {
            return Some(St::default());
        }
        let mut r = StateReader::new(v, "g")?;
        let (stage, at, first, index, end, flags) = (r.u64()?, r.u64()?, r.u64()?, r.u64()?, r.u64()?, r.u64()?);
        let Value::List(sizes) = r.list_value()? else { return None };
        let sizes = sizes.iter().map(|n| if let Value::Int(n) = n { u64::try_from(*n).ok() } else { None }).collect::<Option<_>>()?;
        Some(St { stage, at, first, index, sizes, end, flags })
    }
    fn encode(&self, _: &mut Pool) -> PV {
        let sizes = PV::List(self.sizes.iter().map(|n| PV::int(*n)).collect());
        PV::List(vec![PV::Str("g"), PV::int(self.stage), PV::int(self.at), PV::int(self.first), PV::int(self.index), PV::int(self.end), PV::int(self.flags), sizes])
    }
}

/// The lines of some text, without their ends.
fn lines(b: &[u8]) -> impl Iterator<Item = &[u8]> {
    let b = b.strip_suffix(b"\n").unwrap_or(b);
    b.split(|c| *c == b'\n').map(|l| l.strip_suffix(b"\r").unwrap_or(l))
}

fn split(line: &[u8], at: u8) -> (&[u8], Option<&[u8]>) {
    match line.iter().position(|c| *c == at) {
        Some(i) => (&line[..i], Some(&line[i + 1..])),
        None => (line, None),
    }
}

fn trim(b: &[u8]) -> &[u8] {
    let start = b.iter().position(|c| !c.is_ascii_whitespace()).unwrap_or(b.len());
    let end = b.iter().rposition(|c| !c.is_ascii_whitespace()).map_or(start, |i| i + 1);
    &b[start..end]
}

fn words(b: &[u8]) -> impl Iterator<Item = &[u8]> {
    b.split(|c| c.is_ascii_whitespace()).filter(|w| !w.is_empty())
}

fn int(w: &[u8]) -> Result<i64, Stop> {
    core::str::from_utf8(trim(w)).ok().and_then(|s| s.parse().ok()).map_or_else(|| bad("a number of the model is not one"), Ok)
}

fn float(w: &[u8]) -> Result<PV, Stop> {
    let n: Option<f64> = core::str::from_utf8(trim(w)).ok().and_then(|s| s.parse().ok());
    n.map_or_else(|| bad("a number of the model is not one"), |n| Ok(PV::Float64(n.to_bits())))
}

/// The bytes from `at` up to the first blank line, and where the line after it is.
fn up_to_blank<'f>(f: &'f File, at: u64) -> Result<(&'f [u8], u64), Stop> {
    let mut n = 4096;
    loop {
        let b = f.up_to(at, n)?;
        let mut from = 0;
        while let Some(i) = b[from..].iter().position(|c| *c == b'\n') {
            let end = from + i + 1;
            if trim(&b[from..end]).is_empty() {
                return Ok((&b[..from], at + end as u64));
            }
            from = end;
        }
        if (b.len() as u64) < n {
            return Err(Stop::Miss(Miss::Cut));
        }
        if n >= MAX_PART {
            return bad("the header of the model is too long");
        }
        n = (n * 4).min(MAX_PART);
    }
}

impl St {
    /// The root's value from the header.
    fn root(&self, f: &File, out: &mut Out) -> Result<(), Stop> {
        let b = f.get(0, self.first)?;
        let (mut header, mut version) = (Vec::new(), PV::Null);
        for line in lines(b).skip(1).filter(|l| !l.is_empty()) {
            let (key, value) = split(line, b'=');
            let value = value.map_or(PV::Bool(true), |v| out.text(v));
            if key == b"version" {
                version = value.clone();
            }
            header.push((out.text(key), value));
        }
        let sizes = PV::List(self.sizes.iter().map(|n| PV::int(*n)).collect());
        out.root(PV::map(vec![("format", PV::Str("lightgbm")), ("version", version), ("header", PV::Map(header)), ("tree_sizes", sizes), ("trees_offset", PV::int(self.first))]));
        Ok(())
    }

    fn header(&mut self, f: &File, out: &mut Out) -> Result<(), Stop> {
        let (b, first) = up_to_blank(f, 0)?;
        let mut it = lines(b);
        if it.next() != Some(&b"tree"[..]) {
            return bad("it is not a text model of LightGBM: the first line is not 'tree'");
        }
        let (mut sizes, mut has_max) = (None, false);
        for line in it {
            match split(line, b'=') {
                (b"tree_sizes", Some(v)) => sizes = Some(words(v).map(int).collect::<Result<Vec<_>, _>>()?),
                (b"max_feature_idx", Some(_)) => has_max = true,
                _ => {}
            }
        }
        let (Some(sizes), true) = (sizes, has_max) else { return bad("the header has no tree_sizes or no max_feature_idx") };
        if sizes.len() > MAX_TREES || sizes.iter().any(|n| !(1..=MAX_TREE as i64).contains(n)) {
            return bad("the size of a tree is not one that can be");
        }
        self.sizes = sizes.into_iter().map(|n| n as u64).collect();
        (self.first, self.at, self.stage) = (first, first, TREES);
        self.root(f, out)
    }

    fn tree(&mut self, f: &File, out: &mut Out) -> Result<(), Stop> {
        let Some(&size) = self.sizes.get(self.index as usize) else {
            self.stage = TRAILER;
            return Ok(());
        };
        let b = f.get(self.at, size)?;
        let mut it = lines(b);
        let Some(index) = it.next().and_then(|l| l.strip_prefix(b"Tree=")) else { return bad("a tree does not begin with 'Tree='") };
        let mut v = vec![("index", PV::Int(int(index)?.into()))];
        let (mut unknown, mut leaves, mut values) = (Vec::new(), false, false);
        // name, list and where its words are
        let mut arrays: Vec<(&'static str, PV, (u64, u64))> = Vec::new();
        for line in it {
            let (key, Some(value)) = split(line, b'=') else {
                if line.is_empty() {
                    continue;
                }
                return bad("a line of a tree has no '='");
            };
            let Some(name) = KEYS.iter().find(|k| k.as_bytes() == key) else {
                unknown.push((out.text(key), out.text(value)));
                continue;
            };
            let place = (self.at + (value.as_ptr() as usize - b.as_ptr() as usize) as u64, value.len() as u64);
            let list = if INT_ARRAYS.contains(&key) {
                Some(PV::List(words(value).map(|w| int(w).map(|n| PV::Int(n.into()))).collect::<Result<_, _>>()?))
            } else if FLOAT_ARRAYS.contains(&key) {
                Some(PV::List(words(value).map(float).collect::<Result<_, _>>()?))
            } else {
                None
            };
            values |= key == b"leaf_value";
            if let Some(list) = list {
                arrays.retain(|(k, _, _)| k != name);
                arrays.push((name, list, place));
                continue;
            }
            let value = if INT_SCALARS.contains(&key) {
                PV::Int(int(value)?.into())
            } else {
                float(value)?
            };
            leaves |= key == b"num_leaves";
            // A key that is there again counts as the last one, as in a map.
            v.retain(|(k, _)| k != name);
            v.push((name, value));
        }
        if !leaves || !values {
            return bad("a tree has no num_leaves or no leaf_value");
        }
        if !unknown.is_empty() {
            v.push(("unknown", PV::Map(unknown)));
        }
        let tree = out.add(NodeTarget::SelfNode, "tree", Some((self.at, size)), PV::map(v));
        let object = out.add(tree, "object", Some((self.at, size)), PV::Null);
        for (name, list, place) in arrays {
            let member = out.add(object, "member", None, PV::Str(name));
            out.add(member, "list", Some(place), list);
        }
        self.at += size;
        self.index += 1;
        Ok(())
    }

    /// The next part after the trees: `end of trees`, a block, or the line `pandas_categorical:`. Each is a record of its own, and is
    /// added only when its end is there, so that a cut file has the parts before the cut.
    fn trailer(&mut self, f: &File, out: &mut Out) -> Result<(), Stop> {
        let left = f.end().saturating_sub(self.at);
        if left > MAX_PART {
            return bad("what follows the trees is too long");
        }
        let b = f.get(self.at, left)?;
        let mut at = 0usize;
        // The whole lines, where they begin and end; a last line without its end is not one.
        let mut it = b.split_inclusive(|c| *c == b'\n').filter(|raw| raw.ends_with(b"\n")).map(|raw| {
            let start = at;
            at += raw.len();
            let line = &raw[..raw.len() - 1];
            (start, at, line.strip_suffix(b"\r").unwrap_or(line))
        });
        let mut it = it.by_ref().skip_while(|(_, _, l)| l.is_empty()).peekable();
        let Some((start, end, line)) = it.next() else {
            // Only blank lines, or none: the end, if the parameters have been.
            if self.flags & PARAMETERS == 0 || !b.iter().all(|c| matches!(c, b'\n' | b'\r')) {
                return Err(Stop::Miss(Miss::Cut));
            }
            self.end = f.end();
            self.stage = DONE;
            return Ok(());
        };
        if self.flags & TREES_END == 0 {
            if line != b"end of trees" {
                return bad("'end of trees' is not where tree_sizes says the trees end");
            }
            self.flags |= TREES_END;
            self.at += end as u64;
            return Ok(());
        }
        if let Some(text) = line.strip_prefix(b"pandas_categorical:") {
            let value = out.text(text);
            out.add(NodeTarget::SelfNode, "pandas_categorical", Some((self.at + start as u64, (end - start) as u64)), value);
            self.at += end as u64;
            return Ok(());
        }
        let name = match line {
            b"feature_importances:" => "feature_importances",
            b"parameters:" => "parameters",
            b"parser:" => "parser",
            _ => return bad("a line after the trees is not one that a model has"),
        };
        // `last`: where the block ends, once its end is there; `content`: where its last line that says something ends.
        let (mut pairs, mut list, mut last, mut content): (Vec<(&[u8], PV)>, Vec<PV>, Option<usize>, usize) = (Vec::new(), Vec::new(), None, end);
        while let Some(&(_, end, line)) = it.peek() {
            if name == "feature_importances" {
                // It ends at a blank line or at what comes after it.
                if line.is_empty() || line.ends_with(b":") || line.starts_with(b"end of ") || line.starts_with(b"pandas_categorical:") {
                    last = Some(content);
                    break;
                }
                let Some(i) = line.iter().rposition(|c| *c == b'=') else { return bad("an importance has no '='") };
                let (key, count) = (&line[..i], PV::Int(int(&line[i + 1..])?.into()));
                pairs.retain(|(k, _)| *k != key);
                pairs.push((key, count));
                content = end;
            } else if line == b"end of parameters" || line == b"end of parser" {
                last = Some(end);
                it.next();
                break;
            } else if name == "parser" {
                list.push(out.text(line));
            } else if !line.is_empty() {
                let inner = line.strip_prefix(b"[").unwrap_or(line);
                let inner = inner.strip_suffix(b"]").unwrap_or(inner);
                let (key, setting) = split(inner, b':');
                let setting = out.text(trim(setting.unwrap_or(b"")));
                pairs.retain(|(k, _)| *k != key);
                pairs.push((key, setting));
            }
            it.next();
        }
        // A block of importances ends with its last importance, before the line that ends it; the others with their end line.
        let Some(block_end) = last else { return Err(Stop::Miss(Miss::Cut)) };
        let value = if name == "parser" { PV::List(list) } else { PV::Map(pairs.into_iter().map(|(k, v)| (out.text(k), v)).collect()) };
        out.add(NodeTarget::SelfNode, name, Some((self.at + start as u64, (block_end - start) as u64)), value);
        if name == "parameters" {
            self.flags |= PARAMETERS;
        }
        self.at += block_end as u64;
        Ok(())
    }
}

impl Walk for St {
    const CUT: &'static str = "the file ends before the model does";

    fn next(&mut self, f: &File, out: &mut Out) -> Result<bool, Stop> {
        match self.stage {
            HEADER => self.header(f, out)?,
            TREES => self.tree(f, out)?,
            TRAILER => self.trailer(f, out)?,
            _ => {}
        }
        Ok(self.stage == DONE)
    }

    fn length(&self, whole: u64) -> u64 {
        if self.stage == DONE { self.end.min(whole) } else { whole }
    }
}

/// `tree`, then the line of the version.
fn model(b: &[u8]) -> bool {
    b.starts_with(b"tree\nversion=v") || b.starts_with(b"tree\r\nversion=v")
}

#[derive(Default)]
pub struct Lightgbm(Walker<St>);

impl Plugin for Lightgbm {
    fn manifest() -> Manifest<'static> {
        Manifest {
            id: "lightgbm",
            version: "0.1.0",
            kind: Kind::Native,
            abi_version: 1,
            architecture: None,
            roles: vec![Role::Parser],
            identification: Identification {
                extensions: vec![".txt", ".model"],
                magic: vec![(0, &b"tree\nversion=v"[..]), (0, &b"tree\r\nversion=v"[..])],
                rank: Rank::Structure,
                supersedes: vec![],
                load_policy: LoadPolicy::Full,
                claims: vec![],
                container: Some(Container { enumerates: true, random_access: false }),
            },
            profiles: vec![],
            unipath_drivers: vec!["ns+lightgbm"],
            value_layout_cddl: None,
            runtime_requirements: vec![],
            inputs: 1,
            takes: vec![],
        }
    }

    fn new() -> Self {
        Lightgbm::default()
    }

    fn probe(&mut self, _: &str, input: &Input) -> Probe {
        probe_head(input, 16, |b| Probe::Is(model(b)))
    }

    fn step<'a>(&'a mut self, input: &'a Input<'a>) -> Output<'a> {
        self.0.step(input)
    }
}

export_plugin!(pparse_plugin_v1_lightgbm, Lightgbm);
