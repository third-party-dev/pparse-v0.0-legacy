//! The bodies of the components whose layouts are known (`Microsoft.ML` e33e0ef), and the columns of a data view.

use alloc::vec;
use alloc::vec::Vec;

use pparse_sdk::msg::NodeTarget;
use pparse_sdk::pool::{PFixed, POp, PV};
use pparse_sdk::walk::*;

use crate::Header;

pub const MAX_RECORDS: u64 = 1_000_000;
pub const MAX_TEXT: u64 = 1 << 20;
const MAX_TERMS: u64 = 1 << 24;
const HEADER: u64 = 256;

/// A cursor over a part of the file that nothing may cross.
pub struct R<'f, 'r> {
    pub f: &'f File<'r>,
    pub at: u64,
    pub end: u64,
}

impl R<'_, '_> {
    fn left(&self) -> u64 {
        self.end - self.at
    }
    pub fn take(&mut self, n: u64) -> Result<&[u8], Stop> {
        if n > self.left() {
            return bad("a field crosses the end of its part");
        }
        let b = self.f.get(self.at, n)?;
        self.at += n;
        Ok(b)
    }
    fn uint(&mut self, n: u64) -> Result<u64, Stop> {
        Ok(self.take(n)?.iter().rev().fold(0, |v, c| v << 8 | u64::from(*c)))
    }
    fn u8(&mut self) -> Result<u64, Stop> {
        self.uint(1)
    }
    fn i32(&mut self) -> Result<i64, Stop> {
        Ok(i64::from(self.uint(4)? as u32 as i32))
    }
    fn i64(&mut self) -> Result<i64, Stop> {
        Ok(self.uint(8)? as i64)
    }
    fn f32(&mut self) -> Result<PV, Stop> {
        Ok(PV::Float32(self.uint(4)? as u32))
    }
    fn f64(&mut self) -> Result<PV, Stop> {
        Ok(PV::Float64(self.uint(8)?))
    }
    /// An i32 count of items of `width` bytes that fit, with `reserve` bytes after them.
    fn count(&mut self, width: u64, reserve: u64) -> Result<u64, Stop> {
        let n = self.i32()?;
        if n < 0 || n as u64 > MAX_RECORDS.min(self.left().saturating_sub(reserve) / width) {
            return bad("a list is longer than its part");
        }
        Ok(n as u64)
    }
    fn span(&mut self, n: u64) -> Result<(u64, u64), Stop> {
        if n > self.left() {
            return bad("a field crosses the end of its part");
        }
        let at = self.at;
        self.at += n;
        Ok((at, n))
    }
    fn leb(&mut self) -> Result<u64, Stop> {
        let mut v = 0u64;
        for shift in (0..35).step_by(7) {
            let b = self.u8()?;
            v |= (b & 127) << shift;
            if b < 128 {
                if v > 0x7fff_ffff {
                    break;
                }
                return Ok(v);
            }
        }
        bad("a number is longer than an i32")
    }
    fn text(&mut self) -> Result<Vec<u8>, Stop> {
        let n = self.leb()?;
        if n > MAX_TEXT {
            return bad("a text is longer than it can be");
        }
        Ok(self.take(n)?.to_vec())
    }
}

pub enum Body {
    Done(Vec<(&'static str, PV)>),
    Unknown,
    Trees { count: u64, categorical: bool, v: Vec<(&'static str, PV)> },
}

const PAIRS: [&[u8]; 3] = [b"CopyTransform", b"KeyToValueTransform", b"TermTransform"];
const LINEAR: [&[u8]; 3] = [b"LinearRegressionExec", b"Linear2CExec", b"PoissonRegressionExec"];
const MULTICLASS: [&[u8]; 2] = [b"MulticlassLinear", b"MultiClassLRExec"];
const PREDICTION: [&[u8]; 2] = [b"RegressionPredXfer", b"MulticlassPredXfer"];
/// Loader, the first readable version and the version that brought categorical splits.
const TREE_ENSEMBLES: [(&[u8], u64, u64); 6] = [
    (b"FastTreeRegressionExec", 0x10004, 0x10005),
    (b"FastTreeBinaryExec", 0x10004, 0x10005),
    (b"FastTreeRankerExec", 0x10004, 0x10005),
    (b"FastTreeTweedieExec", 0x10002, 0x10003),
    (b"FastForestBinaryExec", 0x10005, 0x10006),
    (b"FastForestRegressionExec", 0x10005, 0x10006),
];
const IMAGES: [(&[u8], u64, u64); 3] = [(b"ImageLoaderTransform", 0x10001, 0x10003), (b"ImageScalerTransform", 0x10003, 0x10003), (b"ImagePixelExtractor", 0x10002, 0x10003)];
const RESIZING: [&str; 3] = ["IsoPad", "IsoCrop", "Fill"];
const ANCHORS: [&str; 5] = ["Right", "Left", "Top", "Bottom", "Center"];
const ORDERS: [&str; 7] = ["", "ARGB", "ARBG", "ABRG", "ABGR", "AGRB", "AGBR"];

fn name(h: &Header, r: &R, out: &mut Out, i: i64, nullable: bool) -> Result<PV, Stop> {
    if nullable && i == -1 {
        return Ok(PV::Null);
    }
    if i < 0 {
        return bad("a name is not in the table of strings");
    }
    let t = h.string(r.f, i as u64)?;
    Ok(out.text(&t))
}

fn ints(v: &[i64]) -> PV {
    PV::List(v.iter().map(|n| PV::Int((*n).into())).collect())
}

fn tensor(out: &mut Out, parent: NodeTarget, name: &'static str, dtype: &'static str, shape: &[u64], at: (u64, u64), more: Vec<(&'static str, PV)>) {
    let mut v = vec![("name", PV::Str(name)), ("dtype", PV::Str(dtype)), ("shape", PV::List(shape.iter().map(|n| PV::int(*n)).collect()))];
    v.extend(more);
    out.add(parent, "tensor", Some(at), PV::map(v));
}

/// The body of the component that the header names, as far as its layout is known.
pub fn body(h: &Header, r: &mut R, out: &mut Out, node: NodeTarget) -> Result<Body, Stop> {
    let (loader, version) = (h.loader.as_slice(), h.model_written);
    let image = IMAGES.iter().find(|i| i.0 == loader && (i.1..=i.2).contains(&version));
    if loader == b"TransformerChain" && version == 0x10001 {
        let count = r.count(4, 0)?;
        let scopes: Vec<i64> = (0..count).map(|_| r.i32()).collect::<Result<_, _>>()?;
        return Ok(Body::Done(vec![("count", PV::int(count)), ("scopes", ints(&scopes))]));
    }
    if PAIRS.contains(&loader) && version == if loader == b"TermTransform" { 0x10003 } else { 0x10001 } || loader == b"ConcatTransform" && version == 0x10003 || loader == b"Normalizer" && matches!(version, 0x10001 | 0x10002) || image.is_some() {
        return columns(h, r, out, image.is_some());
    }
    if loader == b"OnnxTransform" && matches!(version, 0x10002 | 0x10003) {
        return onnx(h, r, out);
    }
    if loader == b"TermManager" && matches!(version, 0x10001 | 0x10002) {
        return terms(h, r, out, node);
    }
    if loader == b"AffineNormExec" && matches!(version, 0x10002 | 0x10003) {
        return affine(h, r, out, node);
    }
    if PREDICTION.contains(&loader) && matches!(version, 0x10001 | 0x10002) {
        return prediction(h, r, out);
    }
    if LINEAR.contains(&loader) && matches!(version, 0x10001 | 0x20001 | 0x20002) {
        return linear(r, out, node);
    }
    if MULTICLASS.contains(&loader) && matches!(version, 0x10001 | 0x10002) {
        return multiclass(r, out, node);
    }
    if let Some(t) = TREE_ENSEMBLES.iter().find(|t| t.0 == loader && (t.1..=t.2).contains(&version)) {
        if r.i32()? != 4 {
            return bad("the floats of a tree ensemble are not of 4 bytes");
        }
        let count = r.count(21, 20)?;
        let categorical = version >= t.2;
        let format = PV::map(vec![("categorical", PV::Bool(categorical)), ("default_values", PV::Bool(true))]);
        return Ok(Body::Trees { count, categorical, v: vec![("tree_count", PV::int(count)), ("tree_format", format)] });
    }
    // Few of the rest have a sample: what the sources say is only taken if it explains every byte.
    let start = r.at;
    match small(h, r, out) {
        Ok(Some((v, tensors))) if r.at == r.end => {
            for (name, dtype, shape, at, column) in tensors {
                let more = column.map(|c| ("column", PV::int(c))).into_iter().collect();
                tensor(out, node, name, dtype, &shape, at, more);
            }
            Ok(Body::Done(v))
        }
        Err(e @ Stop::Miss(_)) => Err(e),
        _ => {
            r.at = start;
            Ok(Body::Unknown)
        }
    }
}

/// Name, type, shape, place, and the column it belongs to where each column has its own.
type Tensors = Vec<(&'static str, &'static str, Vec<u64>, (u64, u64), Option<u64>)>;
type Small = Result<Option<(Vec<(&'static str, PV)>, Tensors)>, Stop>;

fn flag(r: &mut R) -> Result<PV, Stop> {
    match r.u8()? {
        v @ 0..=1 => Ok(PV::Bool(v == 1)),
        _ => bad("a flag is neither 0 nor 1"),
    }
}

fn floats(r: &mut R) -> Result<(), Stop> {
    if r.i32()? == 4 { Ok(()) } else { bad("the floats are not of 4 bytes") }
}

fn id(h: &Header, r: &mut R, out: &mut Out, nullable: bool) -> Result<PV, Stop> {
    let i = r.i32()?;
    name(h, r, out, i, nullable)
}

fn characters(r: &mut R, out: &mut Out) -> Result<PV, Stop> {
    let n = r.count(2, 0)?;
    let text = crate::utf16(r.take(2 * n)?);
    Ok(out.text(&text))
}

/// `InternalDataKind`.
fn data_kind(n: u64) -> Option<&'static str> {
    Some(match n {
        1 => "I8",
        2 => "U8",
        3 => "I16",
        4 => "U16",
        5 => "I32",
        6 => "U32",
        7 => "I64",
        8 => "U64",
        9 => "F32",
        10 => "F64",
        11 => "STRING",
        12 => "BOOL",
        _ => return None,
    })
}

/// Pairs of an output and an input, with what `each` reads for every pair after all of them.
fn pairs(h: &Header, r: &mut R, out: &mut Out, mut each: impl FnMut(&mut R, &mut Out) -> Result<Vec<(&'static str, PV)>, Stop>) -> Small {
    let count = r.count(8, 0)?;
    let mut names = Vec::new();
    for _ in 0..count {
        names.push((id(h, r, out, false)?, id(h, r, out, false)?));
    }
    let mut list = Vec::new();
    for (output, input) in &names {
        let mut v = vec![("output", output.clone()), ("inputs", PV::List(vec![input.clone()]))];
        v.extend(each(r, out)?);
        list.push(PV::map(v));
    }
    let (outputs, inputs) = names.into_iter().unzip();
    Ok(Some((vec![("count", PV::int(count)), ("columns", PV::List(list)), ("inputs", PV::List(inputs)), ("outputs", PV::List(outputs))], Vec::new())))
}

/// How the n-grams of a column are hashed.
fn hashed(r: &mut R, v: &mut Vec<(&'static str, PV)>) -> Result<(), Stop> {
    for key in ["ngram_length", "skip_length", "bits"] {
        v.push((key, PV::Int(r.i32()?.into())));
    }
    v.push(("seed", PV::int(r.uint(4)?)));
    for key in ["rehash_unigrams", "ordered", "all_lengths"] {
        v.push((key, flag(r)?));
    }
    Ok(())
}

fn small(h: &Header, r: &mut R, out: &mut Out) -> Small {
    let (loader, version) = (h.loader.as_slice(), h.model_written);
    let attributes = |v| Ok(Some((vec![("attributes", PV::map(v))], Vec::new())));
    match (loader, version) {
        (b"PlattCaliExec", 0x10001) => attributes(vec![("slope", r.f64()?), ("offset", r.f64()?)]),
        (b"NaiveCaliExec", 0x10001) => {
            floats(r)?;
            let v = vec![("bin_size", r.f32()?), ("minimum", r.f32()?)];
            let n = r.count(4, 0)?;
            Ok(Some((vec![("attributes", PV::map(v))], vec![("probabilities", "F32", vec![n], r.span(4 * n)?, None)])))
        }
        (b"KeyToVectorTransform", 0x10001 | 0x10002) => {
            if version == 0x10001 {
                floats(r)?;
            }
            pairs(h, r, out, |r, _| Ok(vec![("count_vector", flag(r)?)]))
        }
        (b"TokenizeTextTransform", 0x10001) => pairs(h, r, out, |r, out| Ok(vec![("separators", characters(r, out)?)])),
        (b"CharToken", 0x10001 | 0x10002) => {
            let Some((mut v, _)) = pairs(h, r, out, |_, _| Ok(Vec::new()))? else { return Ok(None) };
            let mut more = vec![("marker_characters", flag(r)?)];
            if version > 0x10001 {
                more.push(("separators_at_ends", flag(r)?));
            }
            v.push(("attributes", PV::map(more)));
            Ok(Some((v, Vec::new())))
        }
        (b"ConvertTransform" | b"ConvertFunction", 0x10002..=0x10004) => {
            if version < 0x10003 {
                floats(r)?;
            }
            pairs(h, r, out, |r, _| {
                let kind = r.u8()?;
                let Some(t) = data_kind(kind & 0x7f) else { return bad("a type is not known") };
                let mut v = vec![("type", PV::Str(t))];
                if kind & 0x80 != 0 {
                    // Before version 1.4 a key had a range, which is not read.
                    if version < 0x10004 {
                        return bad("a type is not known");
                    }
                    v.push(("key_count", PV::int(r.uint(8)?)));
                }
                Ok(v)
            })
        }
        (b"SelectColumnsTransform", 0x10001) | (b"DropColumnsTransform", 0x10002) => {
            let v = if loader[0] == b'S' {
                vec![("keep", flag(r)?), ("keep_hidden", flag(r)?), ("ignore_missing", flag(r)?)]
            } else {
                floats(r)?;
                vec![("keep", flag(r)?)]
            };
            let n = r.count(4, 0)?;
            let names = (0..n).map(|_| id(h, r, out, false)).collect::<Result<_, _>>()?;
            Ok(Some((vec![("count", PV::int(n)), ("inputs", PV::List(names)), ("attributes", PV::map(v))], Vec::new())))
        }
        (b"ConcatTransform" | b"ConcatFunction", 0x10001 | 0x10002) => {
            floats(r)?;
            let count = r.count(8, 0)?;
            let (mut inputs, mut outputs, mut list) = (Vec::new(), Vec::new(), Vec::new());
            for _ in 0..count {
                let output = id(h, r, out, false)?;
                let n = r.count(4, 0)?;
                let from: Vec<PV> = (0..n).map(|_| id(h, r, out, false)).collect::<Result<_, _>>()?;
                inputs.extend(from.iter().cloned());
                outputs.push(output.clone());
                list.push((output, from));
            }
            let mut columns = Vec::new();
            for (output, from) in list {
                let mut aliases = vec![PV::Null; from.len()];
                while version > 0x10001 {
                    let i = r.i32()?;
                    if i == -1 {
                        break;
                    }
                    let Some(slot) = usize::try_from(i).ok().and_then(|i| aliases.get_mut(i)) else { return bad("an alias is of no input") };
                    *slot = id(h, r, out, false)?;
                }
                columns.push(PV::map(vec![("output", output), ("inputs", PV::List(from)), ("aliases", PV::List(aliases))]));
            }
            Ok(Some((vec![("count", PV::int(count)), ("columns", PV::List(columns)), ("inputs", PV::List(inputs)), ("outputs", PV::List(outputs))], Vec::new())))
        }
        (b"NgramHashTransform", 0x10003) => {
            let count = r.count(31, 0)?;
            let (mut inputs, mut outputs, mut columns) = (Vec::new(), Vec::new(), Vec::new());
            for _ in 0..count {
                let n = r.count(4, 0)?;
                let from: Vec<PV> = (0..n).map(|_| id(h, r, out, false)).collect::<Result<_, _>>()?;
                let output = id(h, r, out, false)?;
                inputs.extend(from.iter().cloned());
                outputs.push(output.clone());
                let mut v = vec![("output", output), ("inputs", PV::List(from))];
                hashed(r, &mut v)?;
                columns.push(PV::map(v));
            }
            Ok(Some((vec![("count", PV::int(count)), ("columns", PV::List(columns)), ("inputs", PV::List(inputs)), ("outputs", PV::List(outputs))], Vec::new())))
        }
        (b"NgramHashTransform", 0x10002) => {
            // The names of all columns come first here, and the output before its inputs.
            floats(r)?;
            let count = r.count(31, 0)?;
            let (mut inputs, mut outputs, mut columns) = (Vec::new(), Vec::new(), Vec::new());
            for _ in 0..count {
                let output = id(h, r, out, false)?;
                let n = r.count(4, 0)?;
                let from: Vec<PV> = (0..n).map(|_| id(h, r, out, false)).collect::<Result<_, _>>()?;
                inputs.extend(from.iter().cloned());
                outputs.push(output.clone());
                columns.push(vec![("output", output), ("inputs", PV::List(from))]);
            }
            for v in &mut columns {
                hashed(r, v)?;
            }
            Ok(Some((vec![("count", PV::int(count)), ("columns", PV::List(columns.into_iter().map(PV::map).collect())), ("inputs", PV::List(inputs)), ("outputs", PV::List(outputs))], Vec::new())))
        }
        (b"NgramTransform", 0x10001..=0x10003) => {
            if version < 0x10003 {
                floats(r)?;
            }
            let mut tensors = Vec::new();
            let mut column = 0;
            let Some((v, _)) = pairs(h, r, out, |r, _| {
                let length = r.i32()?;
                if !(1..=10).contains(&length) {
                    return bad("an n-gram has from 1 to 10 terms");
                }
                let mut v = vec![("ngram_length", PV::Int(length.into())), ("skip_length", PV::Int(r.i32()?.into()))];
                if version > 0x10001 {
                    let w = r.i32()?;
                    let Some(w) = usize::try_from(w).ok().and_then(|w| ["TF", "IDF", "TF-IDF"].get(w)) else { return bad("a weighting is not known") };
                    v.push(("weighting", PV::Str(w)));
                }
                v.push(("lengths_with_terms", PV::List((0..length).map(|_| flag(r)).collect::<Result<_, _>>()?)));
                // The pool: where each n-gram starts (and the last ends), and the numbers of its terms in LEB128.
                let n = r.count(4, 4)?;
                let starts = r.span(4 * n)?;
                let bytes = r.i32()?;
                if bytes < 0 {
                    return bad("a list is longer than its part");
                }
                tensors.push(("ngram_starts", "I32", vec![n + 1], (starts.0, starts.1 + 4), Some(column)));
                tensors.push(("ngram_terms", "U8", vec![bytes as u64], r.span(bytes as u64)?, Some(column)));
                if version > 0x10001 {
                    let n = r.count(8, 0)?;
                    if n > 0 {
                        tensors.push(("inverse_document_frequencies", "F64", vec![n], r.span(8 * n)?, Some(column)));
                    }
                }
                column += 1;
                Ok(v)
            })?
            else {
                return Ok(None);
            };
            Ok(Some((v, tensors)))
        }
        (b"NormalizeTransform", 0x10003) => {
            // What each column does is a stream of its own beside this one: Normalizer_000/Model.key.
            floats(r)?;
            pairs(h, r, out, |_, _| Ok(Vec::new()))
        }
        (b"TermLookupTransform", 0x10002) | (b"ValueMappingTransformer", 0x10001) => pairs(h, r, out, |_, _| Ok(Vec::new())),
        (b"PipeDataLoader", 0x10001 | 0x10002) => {
            floats(r)?;
            let count = r.i32()?;
            if !(0..=MAX_RECORDS as i64).contains(&count) {
                return bad("a list is longer than its part");
            }
            let mut list = Vec::new();
            for _ in 0..if version > 0x10001 { count } else { 0 } {
                list.push(PV::map(vec![("tag", id(h, r, out, false)?), ("arguments", id(h, r, out, true)?)]));
            }
            attributes(vec![("transform_count", PV::Int(count.into())), ("transforms", PV::List(list))])
        }
        (b"TextLoader", 0x1000a..=0x1000e) => {
            floats(r)?;
            let mut v = vec![("maximum_rows", PV::Int(r.i64()?.into())), ("flags", PV::int(r.uint(4)?)), ("input_size", PV::Int(r.i32()?.into())), ("separators", characters(r, out)?)];
            if version >= 0x1000d {
                for key in ["escape", "decimal_marker"] {
                    let c = r.take(1)?.to_vec(); // UTF-8; none but ASCII is of one byte
                    if !c.is_ascii() {
                        return bad("a character is not of one byte");
                    }
                    v.push((key, out.text(&c)));
                }
            }
            let count = r.count(10, 0)?;
            let (mut columns, mut outputs) = (Vec::new(), Vec::new());
            for _ in 0..count {
                let output = id(h, r, out, false)?;
                let Some(t) = data_kind(r.u8()?) else { return bad("a type is not known") };
                outputs.push(output.clone());
                let mut c = vec![("output", output), ("type", PV::Str(t))];
                match r.u8()? {
                    0 => {}
                    1 if version >= 0x1000c => c.push(("key_count", PV::int(r.uint(8)?))),
                    1 => {
                        // Contiguous, and from 0: later versions know nothing else.
                        if r.u8()? != 1 || r.uint(8)? != 0 {
                            return bad("a key is of a kind that is not known");
                        }
                        c.push(("key_count", PV::Int(r.i32()?.into())));
                    }
                    _ => return bad("a flag is neither 0 nor 1"),
                }
                let mut segments = Vec::new();
                for _ in 0..r.count(9, 0)? {
                    segments.push(PV::map(vec![("from", PV::Int(r.i32()?.into())), ("to", PV::Int(r.i32()?.into())), ("vector", flag(r)?)]));
                }
                c.push(("segments", PV::List(segments)));
                columns.push(PV::map(c));
            }
            Ok(Some((vec![("count", PV::int(count)), ("columns", PV::List(columns)), ("outputs", PV::List(outputs)), ("attributes", PV::map(v))], Vec::new())))
        }
        (b"ModelStats", 0x10001) | (b"LinearModelStats", 0x10002) => {
            let parameters = r.i32()?;
            let v = vec![("parameter_count", PV::Int(parameters.into())), ("training_examples", PV::Int(r.i64()?.into())), ("deviance", r.f32()?), ("null_deviance", r.f32()?)];
            let mut tensors = Vec::new();
            if loader[0] == b'L' {
                let n = parameters as u64;
                if parameters < 0 || n > r.left() / 4 {
                    return bad("a list is longer than its part");
                }
                tensors.push(("standard_errors", "F32", vec![n], r.span(4 * n)?, None));
                // Sparse ones are written in a way that ML.NET itself does not read back.
                if r.i32()? != parameters {
                    return bad("the statistics are sparse");
                }
                tensors.push(("bias", "F32", Vec::new(), r.span(4)?, None));
                let (dense, n) = (r.u8()?, r.count(4, 0)?);
                if dense != 1 {
                    return bad("the statistics are sparse");
                }
                tensors.push(("weights", "F32", vec![n], r.span(4 * n)?, None));
            }
            Ok(Some((vec![("attributes", PV::map(v))], tensors)))
        }
        _ => Ok(None),
    }
}

fn columns(h: &Header, r: &mut R, out: &mut Out, image: bool) -> Result<Body, Stop> {
    let loader = h.loader.as_slice();
    let count = r.count(8, 0)?;
    let (mut list, mut inputs, mut outputs) = (Vec::new(), Vec::new(), Vec::new());
    for _ in 0..count {
        let i = r.i32()?;
        let output = name(h, r, out, i, false)?;
        let (mut ins, mut aliases) = (Vec::new(), Vec::new());
        if loader == b"ConcatTransform" {
            for _ in 0..r.count(8, 0)? {
                let i = r.i32()?;
                ins.push(name(h, r, out, i, false)?);
                let a = r.i32()?;
                aliases.push(name(h, r, out, a, true)?);
            }
        } else {
            let i = r.i32()?;
            ins.push(name(h, r, out, i, false)?);
        }
        inputs.extend(ins.iter().cloned());
        outputs.push(output.clone());
        list.push(PV::map(vec![("output", output), ("inputs", PV::List(ins)), ("aliases", PV::List(aliases))]));
    }
    let mut attributes = Vec::new();
    if loader == b"TermTransform" {
        let flags = r.take(count)?.to_vec();
        if flags.iter().any(|f| *f > 1) {
            return bad("a flag of a term transform is neither 0 nor 1");
        }
        attributes.push(("text_metadata", PV::List(flags.iter().map(|f| PV::Bool(*f == 1)).collect())));
    } else if image {
        attributes = images(h, r, out, count)?;
    } else if loader == b"Normalizer" {
        let types = (0..count).map(|_| normalizer_type(r, h.model_written)).collect::<Result<_, _>>()?;
        attributes.push(("input_types", PV::List(types)));
    }
    let mut v = vec![("count", PV::int(count)), ("columns", PV::List(list)), ("inputs", PV::List(inputs)), ("outputs", PV::List(outputs))];
    if !attributes.is_empty() {
        v.push(("attributes", PV::map(attributes)));
    }
    Ok(Body::Done(v))
}

fn images(h: &Header, r: &mut R, out: &mut Out, count: u64) -> Result<Vec<(&'static str, PV)>, Stop> {
    let (loader, version) = (h.loader.as_slice(), h.model_written);
    if loader == b"ImageLoaderTransform" {
        let i = r.i32()?;
        let mut v = vec![("image_folder", name(h, r, out, i, true)?)];
        if version >= 0x10003 {
            v.push(("image_type_output", PV::Bool(r.u8()? != 0)));
        }
        return Ok(v);
    }
    let mut columns = Vec::new();
    for _ in 0..count {
        if loader == b"ImageScalerTransform" {
            let (width, height, resizing, anchor) = (r.i32()?, r.i32()?, r.u8()? as usize, r.u8()? as usize);
            if width <= 0 || height <= 0 || resizing >= RESIZING.len() || anchor >= ANCHORS.len() {
                return bad("an image is resized in a way that is not known");
            }
            columns.push(PV::map(vec![("width", PV::Int(width.into())), ("height", PV::Int(height.into())), ("resizing", PV::Str(RESIZING[resizing])), ("anchor", PV::Str(ANCHORS[anchor]))]));
            continue;
        }
        let colors = r.u8()?;
        let order = if version > 0x10002 { r.u8()? as usize } else { 1 };
        let (as_float, offset, scale, interleave) = (r.u8()?, r.f32()?, r.f32()?, r.u8()?);
        if colors == 0 || colors & !0x0f != 0 || !(1..ORDERS.len()).contains(&order) || as_float > 1 || interleave > 1 {
            return bad("pixels are extracted in a way that is not known");
        }
        let names: Vec<PV> = [(1, "A"), (2, "R"), (4, "G"), (8, "B")].iter().filter(|(bit, _)| colors & bit != 0).map(|(_, n)| PV::Str(n)).collect();
        columns.push(PV::map(vec![("colors", PV::List(names)), ("order", PV::Str(ORDERS[order])), ("output_float", PV::Bool(as_float == 1)), ("offset", offset), ("scale", scale), ("interleave", PV::Bool(interleave == 1))]));
    }
    Ok(vec![("columns", PV::List(columns))])
}

fn normalizer_type(r: &mut R, version: u64) -> Result<PV, Stop> {
    let (vector, kind, dims) = if version < 0x10002 {
        let (vector, size, kind) = (r.u8()?, r.i32()?, r.u8()?);
        (vector, kind, if vector != 0 { vec![size] } else { Vec::new() })
    } else {
        let (vector, kind) = (r.u8()?, r.u8()?);
        let dims = if vector != 0 { (0..r.count(4, 0)?).map(|_| r.i32()).collect::<Result<_, _>>()? } else { Vec::new() };
        (vector, kind, dims)
    };
    let dtype = match kind {
        9 => "F32",
        10 => "F64",
        _ => return bad("the type of a normalizer's input is not known"),
    };
    if vector > 1 || dims.iter().any(|d| *d <= 0) {
        return bad("the type of a normalizer's input is not known");
    }
    Ok(PV::map(vec![("type", PV::Str(dtype)), ("shape", ints(&dims))]))
}

fn onnx(h: &Header, r: &mut R, out: &mut Out) -> Result<Body, Stop> {
    let names = |r: &mut R, out: &mut Out| -> Result<Vec<PV>, Stop> {
        let n = r.count(4, 0)?;
        (0..n).map(|_| { let i = r.i32()?; name(h, r, out, i, false) }).collect()
    };
    let inputs = names(r, out)?;
    let outputs = names(r, out)?;
    if inputs.is_empty() || outputs.is_empty() {
        return bad("an ONNX transform has no inputs or no outputs");
    }
    let mut attributes = Vec::new();
    if r.left() > 0 {
        let mut shapes = Vec::new();
        for _ in 0..r.count(8, 0)? {
            let i = r.i32()?;
            let key = name(h, r, out, i, false)?;
            let dims: Vec<i64> = (0..r.count(4, 0)?).map(|_| r.i32()).collect::<Result<_, _>>()?;
            shapes.push((key, ints(&dims)));
        }
        attributes.push(("custom_shapes", PV::Map(shapes)));
    } else {
        attributes.push(("custom_shapes_written", PV::Bool(false)));
    }
    if h.model_written >= 0x10003 {
        attributes.push(("recursion_limit", PV::Int(r.i32()?.into())));
    }
    Ok(Body::Done(vec![("inputs", PV::List(inputs)), ("outputs", PV::List(outputs)), ("attributes", PV::map(attributes))]))
}

/// The packed codecs of a data view: their width in bytes.
fn fixed(codec: &[u8]) -> Option<u64> {
    Some(match codec {
        b"SByte" | b"Byte" => 1,
        b"Int16" | b"UInt16" => 2,
        b"Int32" | b"UInt32" | b"Single" => 4,
        b"Int64" | b"UInt64" | b"Double" | b"TimeSpan" | b"DvTimeSpan" | b"DateTime" | b"DvDateTime" => 8,
        _ => return None,
    })
}

fn scalar(codec: &[u8]) -> Option<&'static str> {
    Some(match codec {
        b"Boolean" => "BOOL",
        b"Byte" => "U8",
        b"SByte" => "I8",
        b"Int16" => "I16",
        b"UInt16" => "U16",
        b"Int32" => "I32",
        b"UInt32" => "U32",
        b"Int64" => "I64",
        b"UInt64" => "U64",
        b"Single" => "F32",
        b"Double" => "F64",
        b"TextSpan" => "STRING",
        _ => return None,
    })
}

/// A codec of a data view: its name, type, shape, inner codec, cardinality, and whether parameters are left unread.
pub struct Codec {
    name: Vec<u8>,
    dtype: Option<&'static str>,
    shape: Vec<i64>,
    item: Option<alloc::boxed::Box<Codec>>,
    cardinality: Option<u64>,
    opaque: bool,
}

impl Codec {
    fn value(&self, out: &mut Out) -> Vec<(&'static str, PV)> {
        let mut v = vec![("codec", out.text(&self.name)), ("type", self.dtype.map_or(PV::Null, PV::Str)), ("shape", ints(&self.shape))];
        if let Some(item) = &self.item {
            let inner = item.value(out);
            v.push(("item", PV::map(inner)));
        }
        if let Some(n) = self.cardinality {
            v.push(("cardinality", PV::int(n)));
        }
        if self.opaque {
            v.push(("opaque_parameters", PV::Bool(true)));
        }
        v
    }
}

impl Codec {
    /// The values in the bytes `at`, as a child of `parent` that this plugin reads: `count` of them in a block, or the one of a
    /// metadata item. Nothing for a codec whose parameters are not all read.
    fn open(&self, out: &mut Out, parent: NodeTarget, count: u64, compression: u64, inflated: Option<u64>, one: bool, at: (u64, u64)) {
        let kind = if one { crate::values::Spec::kind(&self.name) } else { Some("array") };
        if self.opaque || kind.is_none() {
            return;
        }
        let (name, item) = (out.text(&self.name), self.item.as_ref().map_or(PV::Null, |i| out.text(&i.name)));
        let fixed = PFixed::Value(crate::values::Spec::fixed(name, item, count, compression, inflated, one));
        let local = out.cx.ops.len() as u64;
        let span = out.place(at.0, at.1);
        out.cx.ops.push(POp::Thunk { local, parent, parser: "mlnet".into(), fixed, init: PV::Null, span, required: false, kind });
    }
}

fn codec(r: &mut R, depth: u64) -> Result<Codec, Stop> {
    let name = r.text()?;
    let length = r.leb()?;
    if length > MAX_TEXT || depth >= 12 {
        return bad("a codec is nested too deep or is too long");
    }
    let mut c = Codec { dtype: scalar(&name), name, shape: Vec::new(), item: None, cardinality: None, opaque: false };
    if c.name == b"VBuffer" || c.name == b"Key2" {
        let (at, n) = r.span(length)?;
        let mut p = R { f: r.f, at, end: at + n };
        let item = codec(&mut p, depth + 1)?;
        c.dtype = item.dtype;
        if c.name == b"VBuffer" {
            let count = p.count(4, 0)?;
            c.shape = (0..count).map(|_| p.i32()).collect::<Result<_, _>>()?;
            if c.shape.iter().any(|d| *d < 0) {
                return bad("a vector has a dimension less than zero");
            }
        } else {
            c.cardinality = Some(p.uint(8)?);
        }
        c.opaque = p.left() > 0 || item.opaque;
        c.item = Some(alloc::boxed::Box::new(item));
    } else if length > 0 {
        r.span(length)?;
        c.opaque = true;
    }
    Ok(c)
}

fn terms(h: &Header, r: &mut R, out: &mut Out, node: NodeTarget) -> Result<Body, Stop> {
    const NAMES: [&str; 8] = ["terms_0", "terms_1", "terms_2", "terms_3", "terms_4", "terms_5", "terms_6", "terms_7"];
    let typed = h.model_written >= 0x10002;
    let mut maps = Vec::new();
    let count = r.count(1, 0)?;
    for index in 0..count {
        let kind = if typed { r.u8()? } else { 0 };
        if kind == 0 {
            let n = r.count(4, 0)?;
            if n > MAX_TERMS {
                return bad("a list is longer than its part");
            }
            let terms = (0..n).map(|_| { let i = r.i32()?; name(h, r, out, i, false) }).collect::<Result<_, _>>()?;
            maps.push(PV::map(vec![("type", PV::Str("STRING")), ("terms", PV::List(terms))]));
            continue;
        }
        if kind != 1 {
            return bad("a term map is of a type that is not known");
        }
        let c = codec(r, 0)?;
        let n = r.count(1, 0)?;
        let width = fixed(&c.name);
        let (Some(width), false, true) = (width, c.opaque, n <= MAX_TERMS) else {
            // The values of other codecs are not delimited by themselves: what follows stays bytes.
            return Ok(Body::Done(vec![("attributes", PV::map(vec![("term_maps", PV::List(maps))]))]));
        };
        let at = r.span(n * width)?;
        let dtype = c.dtype.unwrap_or("");
        let mut entry = vec![("type", c.dtype.map_or_else(|| out.text(&c.name), PV::Str)), ("count", PV::int(n))];
        if matches!(dtype, "F32" | "F64" | "I32" | "U32") && (index as usize) < NAMES.len() {
            tensor(out, node, NAMES[index as usize], dtype, &[n], at, Vec::new());
            entry.push(("tensor", PV::Str(NAMES[index as usize])));
        }
        maps.push(PV::map(entry));
    }
    Ok(Body::Done(vec![("attributes", PV::map(vec![("term_maps", PV::List(maps))]))]))
}

fn affine(h: &Header, r: &mut R, out: &mut Out, node: NodeTarget) -> Result<Body, Stop> {
    let (width, size, morph) = (r.i32()?, r.i32()?, r.i32()?);
    if !matches!(width, 4 | 8) || size <= 0 || !(-1..size).contains(&morph) {
        return bad("the header of an affine normalizer is wrong");
    }
    let (width, size) = (width as u64, size as u64);
    let dtype = if width == 4 { "F32" } else { "F64" };
    let indices = if morph > 0 { Some(r.span(4 * morph as u64)?) } else { None };
    let count = if morph == -1 { size } else { morph as u64 };
    if r.count(width, 0)? != count {
        return bad("an affine normalizer does not have a scale for each feature");
    }
    let scales = r.span(width * count)?;
    let offsets = r.count(width, 0)?;
    if offsets != 0 && offsets != count {
        return bad("an affine normalizer does not have an offset for each scale");
    }
    let offset_at = r.span(width * offsets)?;
    if let Some(at) = indices {
        tensor(out, node, "indices", "I32", &[morph as u64], at, Vec::new());
    }
    tensor(out, node, "scale", dtype, &[count], scales, Vec::new());
    if offsets > 0 {
        tensor(out, node, "offset", dtype, &[offsets], offset_at, Vec::new());
    }
    let attributes = vec![("feature_count", PV::int(size)), ("sparse", PV::Bool(indices.is_some())), ("scales_multiply", PV::Bool(h.model_written >= 0x10003)), ("offsets_zero", PV::Bool(offsets == 0))];
    Ok(Body::Done(vec![("attributes", PV::map(attributes))]))
}

fn prediction(h: &Header, r: &mut R, out: &mut Out) -> Result<Body, Stop> {
    let i = r.i32()?;
    let feature = name(h, r, out, i, true)?;
    let mut v = Vec::new();
    let mut attributes = Vec::new();
    if h.loader == b"MulticlassPredXfer" {
        let i = r.i32()?;
        let label = name(h, r, out, i, true)?;
        let (mut score, mut predicted) = (PV::Str("Score"), PV::Str("PredictedLabel"));
        if h.model_written >= 0x10002 {
            let i = r.i32()?;
            score = name(h, r, out, i, true)?;
            let i = r.i32()?;
            predicted = name(h, r, out, i, true)?;
        }
        v.push(("outputs", PV::List([score, predicted].into_iter().filter(|p| *p != PV::Null).collect())));
        attributes.push(("label_column", label));
    } else {
        v.push(("outputs", PV::List(vec![PV::Str("Score")])));
    }
    if feature != PV::Null {
        v.push(("inputs", PV::List(vec![feature])));
    }
    if !attributes.is_empty() {
        v.push(("attributes", PV::map(attributes)));
    }
    Ok(Body::Done(v))
}

fn linear(r: &mut R, out: &mut Out, node: NodeTarget) -> Result<Body, Stop> {
    if r.i32()? != 4 {
        return bad("the floats of a linear model are not of 4 bytes");
    }
    let bias = r.span(4)?;
    let features = r.i32()?;
    let indices = r.count(4, 4)?;
    let at = r.span(indices * 4)?;
    let count = r.count(4, 0)?;
    if features <= 0 || indices as i64 >= features || count != indices && !(indices == 0 && count as i64 == features) {
        return bad("the sizes of a linear model do not agree");
    }
    let weights = r.span(4 * count)?;
    let features = features as u64;
    tensor(out, node, "bias", "F32", &[], bias, Vec::new());
    if count == features {
        tensor(out, node, "weights", "F32", &[features], weights, vec![("layout", PV::Str("dense"))]);
    } else {
        tensor(out, node, "weights", "F32", &[features], weights, vec![("layout", PV::Str("sparse"))]);
        tensor(out, node, "indices", "I32", &[indices], at, Vec::new());
    }
    Ok(Body::Done(Vec::new()))
}

fn multiclass(r: &mut R, out: &mut Out, node: NodeTarget) -> Result<Body, Stop> {
    let (width, features, classes) = (r.i32()?, r.i32()?, r.i32()?);
    if width != 4 || features <= 0 || classes <= 0 {
        return bad("the sizes of a multiclass model do not agree");
    }
    let (features, classes) = (features as u64, classes as u64);
    let bias = r.span(4 * classes)?;
    let rows = r.count(4, 8)?;
    let starts = r.span(4 * rows)?;
    let columns = r.count(4, 4)?;
    let indices = r.span(4 * columns)?;
    let count = r.count(4, 0)?;
    if rows == 0 && (columns != 0 || count != features * classes) || rows != 0 && (rows != classes + 1 || count != columns || count > features * classes) {
        return bad("the sizes of a multiclass model do not agree");
    }
    let weights = r.span(count * 4)?;
    tensor(out, node, "bias", "F32", &[classes], bias, Vec::new());
    if rows == 0 {
        tensor(out, node, "weights", "F32", &[classes, features], weights, vec![("layout", PV::Str("dense"))]);
    } else {
        tensor(out, node, "weights", "F32", &[classes, features], weights, vec![("layout", PV::Str("csr"))]);
        tensor(out, node, "row_starts", "I32", &[rows], starts, Vec::new());
        tensor(out, node, "indices", "I32", &[columns], indices, Vec::new());
    }
    Ok(Body::Done(Vec::new()))
}

/// One tree of an ensemble; false if it is of a kind that is not known.
pub fn tree(r: &mut R, out: &mut Out, body: NodeTarget, index: u64, categorical: bool) -> Result<bool, Stop> {
    let start = r.at;
    let kind = match r.u8()? {
        0 => "regression",
        2 => "quantile",
        _ => {
            r.at = start;
            return Ok(false);
        }
    };
    let leaves = r.i32()?;
    let (maximum, weight) = (r.f64()?, r.f64()?);
    if leaves < 1 {
        return bad("a tree has no leaves");
    }
    let mut arrays: Vec<(&'static str, &'static str, u64, (u64, u64))> = Vec::new();
    for name in ["lte_child", "gt_child", "split_features"] {
        let n = r.count(4, 0)?;
        arrays.push((name, "I32", n, r.span(n * 4)?));
    }
    // The categories of each categorical node: as many arrays as nodes, which a static name cannot follow; they are counted, not named.
    let mut categories = Vec::new();
    if categorical {
        let n = r.count(4, 0)?;
        arrays.push(("categorical_nodes", "I32", n, r.span(n * 4)?));
        for _ in 0..n {
            let c = r.count(4, 8)?;
            categories.push((r.span(c * 4)?, c, r.span(8)?));
        }
    }
    let mut names: Vec<(&'static str, &'static str, u64)> = vec![("thresholds", "U32", 4), ("raw_thresholds", "F32", 4), ("default_values", "F32", 4), ("leaf_values", "F64", 8), ("split_gain", "F64", 8), ("gain_pvalue", "F64", 8), ("previous_leaf_value", "F64", 8)];
    if kind == "quantile" {
        names.extend([("label_distribution", "F64", 8), ("instance_weights", "F64", 8)]);
    }
    for (name, dtype, width) in names {
        let n = r.count(width, 0)?;
        if name == "leaf_values" && leaves as u64 > n {
            return bad("a tree has fewer leaf values than leaves");
        }
        arrays.push((name, dtype, n, r.span(n * width)?));
    }
    let v = vec![("index", PV::int(index)), ("kind", PV::Str(kind)), ("leaf_count", PV::Int(leaves.into())), ("max_output", maximum), ("weight", weight)];
    let node = out.add(body, "tree", Some((start, r.at - start)), PV::map(v));
    for (name, dtype, n, at) in arrays {
        if n > 0 {
            tensor(out, node, name, dtype, &[n], at, Vec::new());
        }
    }
    for (i, (at, n, range)) in categories.into_iter().enumerate() {
        if n > 0 {
            tensor(out, node, "category", "I32", &[n], at, vec![("node", PV::int(i as u64))]);
        }
        tensor(out, node, "category_range", "I32", &[2], range, vec![("node", PV::int(i as u64))]);
    }
    Ok(true)
}

/// What a tree ensemble writes after its trees.
pub fn ensemble(h: &Header, r: &mut R, out: &mut Out, body: NodeTarget) -> Result<(), Stop> {
    let start = r.at;
    let bias = r.f64()?;
    let (initialization, options, features) = (r.i32()?, r.i32()?, r.i32()?);
    let mut v = vec![("ensemble_bias", bias), ("feature_count", PV::Int(features.into()))];
    v.push(("initialization", name(h, r, out, initialization, true)?));
    v.push(("options", name(h, r, out, options, true)?));
    if h.loader == b"FastForestRegressionExec" {
        let (enabled, samples) = (r.u8()?, r.i32()?);
        if enabled != 1 || samples < 0 {
            return bad("the quantiles of a forest are set in a way that is not known");
        }
        v.push(("quantile_sample_count", PV::Int(samples.into())));
    }
    out.add(body, "ensemble", Some((start, r.at - start)), PV::map(v));
    Ok(())
}

/// A column of a data view: its entry in the table of contents, its blocks and its metadata.
pub fn column(r: &mut R, out: &mut Out, toc: u64, tail: u64, rows: u64) -> Result<(), Stop> {
    let start = r.at;
    let name = r.text()?;
    let c = codec(r, 0)?;
    let compression = r.u8()?;
    let per_block = r.leb()?;
    let (lookup, metadata) = (r.i64()?, r.i64()?);
    let inside = |p: i64| p == 0 || (HEADER as i64..=tail as i64).contains(&p);
    if per_block == 0 || !inside(lookup) || !inside(metadata) {
        return bad("a column's table of blocks or its metadata is not in the file");
    }
    let (lookup, metadata) = (lookup as u64, metadata as u64);
    let blocks = rows.div_ceil(per_block);
    if blocks > MAX_RECORDS || lookup + 16 * blocks > toc {
        return bad("the table of blocks is longer than the data");
    }
    let mut v = vec![("name", out.text(&name))];
    v.extend(c.value(out));
    v.extend([("compression", PV::int(compression)), ("rows_per_block", PV::int(per_block)), ("lookup_offset", PV::int(lookup)), ("metadata_offset", PV::int(metadata))]);
    let node = out.add(NodeTarget::SelfNode, "column", Some((start, r.at - start)), PV::map(v));
    let list = out.add(node, "lookup", Some((lookup, 16 * blocks)), PV::map(vec![("count", PV::int(blocks))]));
    let mut b = R { f: r.f, at: lookup, end: lookup + 16 * blocks };
    for i in 0..blocks {
        let (at, length, inflated) = (b.i64()?, b.i32()?, b.i32()?);
        if at < HEADER as i64 || length < 0 || inflated < 0 || at as u64 + length as u64 > toc {
            return bad("a block is not in the data");
        }
        let block = out.add(list, "block", Some((at as u64, length as u64)), PV::map(vec![("index", PV::int(i)), ("inflated", PV::Int(inflated.into()))]));
        let count = per_block.min(rows - i * per_block);
        c.open(out, block, count, compression, Some(inflated as u64), false, (at as u64, length as u64));
    }
    if metadata != 0 {
        let mut m = R { f: r.f, at: metadata, end: toc };
        let count = m.leb()?;
        if count == 0 || count > MAX_RECORDS {
            return bad("the metadata has no entries or too many");
        }
        let mut items = Vec::new();
        for _ in 0..count {
            let kind = m.text()?;
            let c = codec(&mut m, 0)?;
            let compression = m.u8()?;
            let at = m.i64()?;
            let length = m.leb()?;
            if at < HEADER as i64 || at as u64 + length > toc {
                return bad("a metadata block is not in the data");
            }
            let mut v = vec![("kind", out.text(&kind))];
            v.extend(c.value(out));
            v.push(("compression", PV::int(compression)));
            items.push((v, (at as u64, length), c, compression));
        }
        let node = out.add(node, "metadata", Some((metadata, m.at - metadata)), PV::map(vec![("count", PV::int(count))]));
        for (v, at, c, compression) in items {
            let item = out.add(node, "item", Some(at), PV::map(v));
            c.open(out, item, 1, compression, None, true, at);
        }
    }
    Ok(())
}
