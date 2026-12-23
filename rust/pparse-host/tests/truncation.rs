//! The truncation suite (plan section 12) on the Rust host: every parser runs on every prefix of every
//! fixture (a sample plus every structure boundary for big ones) and the results must be
//!
//! * free of panics and hangs (the run returns);
//! * prefix stable: each finished node of the tree of a prefix is in the tree of the whole file at the
//!   same place, with the same kind, span and value; nodes that were cut (failed, truncated, with an
//!   error) only need the same kind and a child list that is a prefix of the whole file's;
//! * positioned exactly: no span in the file's own source reaches past the prefix, a finished root
//!   uses no more bytes than it was given, and from the size the whole tree used on, the tree is
//!   the whole file's;
//! * monotone: a longer prefix never has less than a shorter one (the shorter tree is a prefix of the
//!   longer).
//!
//! `PPARSE_TRUNC_ONLY=tflite` runs only the cases whose parser or fixture contains the text.
//! Adding a fixture is one line in `CASES` (parser, fixture, every-prefix limit).

use pparse_cbor::Value;
use pparse_core::{Config, Driver, Extent, NodeRef, RunState, ScanPolicy, Store};
use pparse_platform::{Discovery, SourceSet};
use std::path::{Path, PathBuf};
use std::process::Command;
use std::sync::OnceLock;

/// (parser, fixture, up to this many bytes every prefix is run; bigger files get a sample and the
/// boundaries), plus the boundaries to try: multiples of this many bytes (0 = none) and a byte either side.
const CASES: &[(&str, &str, usize, usize)] = &[
    ("json", "mixed.json", 4096, 0),
    ("json", "duplicates.json", 4096, 0),
    ("json", "nested.json", 4096, 0),
    ("safetensors", "model.safetensors", 4096, 0),
    ("gzip", "single.gz", 4096, 0),
    ("gzip", "multi.gz", 4096, 0),
    ("gzip", "weights.tar.gz", 4096, 0),
    ("tar", "ustar.tar", 600, 512),
    ("tar", "gnu.tar", 600, 512),
    ("tar", "pax.tar", 600, 512),
    ("tar", "weights.tar", 600, 512),
    ("pickle", "sample-p0.pkl", 2000, 0),
    ("pickle", "sample-p2.pkl", 2000, 0),
    ("pickle", "sample-p4.pkl", 2000, 0),
    ("zip", "stored.zip", 4096, 0),
    ("zip", "deflated.zip", 4096, 0),
    ("zip", "descriptor.zip", 4096, 0),
    ("zip", "zip64.zip", 4096, 0),
    ("zip", "sample.npz", 4096, 0),
    ("pytorch", "torch.pt", 2000, 0),
    ("pytorch", "torch-sd.pt", 2000, 0),
    ("pytorch", "torch-legacy.pt", 2000, 0),
    ("tflite", "tiny.tflite", 2000, 0),
    ("tflite", "metadata.tflite", 2000, 0),
];

fn root() -> PathBuf {
    Path::new(env!("CARGO_MANIFEST_DIR")).join("../..")
}

/// A directory with every prototype plugin as a native library.
fn plugin_dir() -> &'static PathBuf {
    static CELL: OnceLock<PathBuf> = OnceLock::new();
    CELL.get_or_init(|| {
        let packages: Vec<&str> = vec!["json", "safetensors", "deflate", "gzip", "tar", "flatbuffers", "zip", "pickle", "pytorch"];
        let mut c = Command::new(env!("CARGO"));
        c.args(["build", "--offline"]).current_dir(root().join("rust"));
        for p in &packages {
            c.args(["-p", &format!("pparse-plugin-{p}")]);
        }
        assert!(c.status().unwrap().success());
        let d = PathBuf::from(env!("CARGO_TARGET_TMPDIR")).join("trunc-plugins");
        std::fs::create_dir_all(&d).unwrap();
        for p in &packages {
            std::fs::copy(root().join(format!("rust/target/debug/libpparse_plugin_{p}.so")), d.join(format!("{p}.so"))).unwrap();
        }
        // The schema bundles (the flatbuffers plugin's profiles).
        for e in std::fs::read_dir(root().join("bundles")).unwrap() {
            let e = e.unwrap();
            std::fs::copy(e.path(), d.join(e.file_name())).unwrap();
        }
        d
    })
}

/// One node of a tree, flattened for comparison.
#[derive(Debug, Clone)]
struct N {
    kind: String,
    span: Option<Extent>,
    value: Vec<u8>,
    /// Failed, truncated or with an error: the node was cut.
    cut: bool,
    loaded: bool,
    children: Vec<N>,
}

fn tree(store: &Store, n: NodeRef) -> N {
    let v = store.node(n).unwrap();
    let mut value = Vec::new();
    pparse_cbor::encode_value(&mut value, &v.value);
    let errors = store.errors(n).map(|e| e.len()).unwrap_or(0);
    N {
        kind: v.kind.to_string(),
        span: v.span,
        value,
        cut: v.failed || v.truncated || errors > 0,
        loaded: v.loaded,
        children: store.children(n).unwrap().map(|c| tree(store, c)).collect(),
    }
}

struct Parsed {
    root: N,
    state: RunState,
    /// Length of the final end of each source.
    sources: Vec<(u64, u64)>,
}

/// The plugin directory is scanned once per test thread: a scan hashes and probes every plugin
/// (about 1.5 s), which is not work to repeat for every cut of every fixture.
fn registry() -> &'static pparse_platform::Registry {
    thread_local! {
        static REG: &'static pparse_platform::Registry = {
            let mut disc = Discovery::new();
            disc.add_directory(plugin_dir());
            Box::leak(Box::new(disc.scan()))
        };
    }
    REG.with(|r| *r)
}

fn parse(parser: &str, data: &[u8]) -> Parsed {
    let reg = registry();
    let scanner = reg.scanner();
    let chosen = scanner.match_for(parser).unwrap_or_else(|| panic!("no parser {parser}"));
    let (set, failed) = reg.plugin_set();
    assert!(failed.is_empty(), "{failed:?}");
    let mut store = Store::new();
    let mut sources = SourceSet::new();
    let src = sources.add_bytes(&mut store, "file:///truncation", data.to_vec()).unwrap();
    let mut driver = Driver::new(store, set, sources, ScanPolicy::default(), Config::default());
    let span = Extent { source: src, offset: 0, length: data.len() as u64 };
    let data = reg.profile(&chosen.name).and_then(|p| p.data_file.clone());
    let mut bundle_file = |_: &str| data.as_ref().and_then(|p| std::fs::read(p).ok());
    let (root, state) = scanner.open(&mut driver, &chosen, span, &mut bundle_file).expect("open");
    let state = if state == RunState::Idle { driver.load_all(root).expect("load") } else { state };
    let store = driver.store;
    let ends = store
        .sources()
        .map(|s| (s.id, match s.end {
            pparse_core::EndState::Final(n) | pparse_core::EndState::Pending(n) => n,
            pparse_core::EndState::Unknown => 0,
        }))
        .collect();
    Parsed { root: tree(&store, root), state, sources: ends }
}

/// Is `p` (a tree of a prefix) a prefix of `f` (the whole file's)? `Err` says where not.
fn is_prefix(p: &N, f: &N, path: &str) -> Result<(), String> {
    if p.loaded && f.loaded && p.kind != f.kind {
        return Err(format!("{path}: kind {} vs {}", p.kind, f.kind));
    }
    if !p.loaded && f.loaded {
        // A thunk that has not loaded yet: only the span has to agree.
        if p.span != f.span && !p.cut {
            return Err(format!("{path}: unloaded node span {:?} vs {:?}", p.span, f.span));
        }
        return Ok(());
    }
    if !p.cut {
        // The root of a document owns the trailing whitespace after its value, which a prefix cut
        // before it cannot have seen: the span may only grow, at the same offset.
        let grows = path == "root" && matches!((p.span, f.span), (Some(a), Some(b)) if a.offset == b.offset && a.length <= b.length);
        if p.span != f.span && !grows {
            return Err(format!("{path}: span {:?} vs {:?}", p.span, f.span));
        }
        // A root that ends cleanly between two children holds aggregates (a member count) that the
        // whole file has more of.
        let aggregate = path == "root" && p.children.len() < f.children.len();
        if p.value != f.value && !aggregate {
            return Err(format!("{path}: value differs"));
        }
    }
    if p.children.len() > f.children.len() {
        return Err(format!("{path}: {} children vs {}", p.children.len(), f.children.len()));
    }
    for (i, (a, b)) in p.children.iter().zip(&f.children).enumerate() {
        is_prefix(a, b, &format!("{path}/{i}"))?;
    }
    Ok(())
}

fn max_end(n: &N, source: u64) -> u64 {
    let own = n.span.filter(|s| s.source == source).map(|s| s.offset + s.length).unwrap_or(0);
    n.children.iter().map(|c| max_end(c, source)).fold(own, u64::max)
}

/// A random access format cannot know it is whole from its root: it is whole when no node is cut.
fn any_cut(n: &N) -> bool {
    n.cut || n.children.iter().any(any_cut)
}

fn spans_inside(n: &N, source: u64, limit: u64, path: &str) -> Result<(), String> {
    // A tensor's span is its declared extent in the data region, which a cut file may not hold yet
    // (the root carries the truncation error); the parse never reads it.
    if let Some(s) = n.span.filter(|_| n.kind != "tensor") {
        if s.source == source && s.offset + s.length > limit {
            return Err(format!("{path}: span {}+{} reaches past {limit}", s.offset, s.length));
        }
    }
    for (i, c) in n.children.iter().enumerate() {
        spans_inside(c, source, limit, &format!("{path}/{i}"))?;
    }
    Ok(())
}

fn cuts(len: usize, every: usize, step: usize) -> Vec<usize> {
    let mut v: Vec<usize> = if len <= every { (0..=len).collect() } else { (0..=len).step_by((len / 400).max(4096)).collect() };
    if step > 0 {
        let mut k = 0;
        while k <= len {
            v.extend([k.saturating_sub(1), k, (k + 1).min(len)]);
            k += step;
        }
    }
    v.push(len);
    v.sort();
    v.dedup();
    v
}

#[test]
fn every_prefix_of_every_fixture() {
    let only = std::env::var("PPARSE_TRUNC_ONLY").ok();
    for (parser, fixture, every, step) in CASES {
        if only.as_ref().is_some_and(|f| !parser.contains(f.as_str()) && !fixture.contains(f.as_str())) {
            continue;
        }
        let data = std::fs::read(root().join("fixtures").join(fixture)).unwrap();
        let whole = parse(parser, &data);
        let mut used = whole.root.span.map(|s| s.length as usize).unwrap_or(data.len());
        if *parser == "tar" {
            // The end-of-archive blocks are optional: the archive is whole after its last entry's padding.
            used = whole.root.children.last().and_then(|c| c.span).map(|s| (s.offset + s.length).div_ceil(512) as usize * 512).unwrap_or(used);
        }
        if *parser == "tflite" {
            // Alignment padding may follow the last thing the tree names.
            used = max_end(&whole.root, 1) as usize;
        }
        if *parser == "json" {
            // Trailing whitespace belongs to the root's span but is not part of the value.
            while used > 0 && data[used - 1].is_ascii_whitespace() {
                used -= 1;
            }
        }
        let mut last: Option<(usize, N)> = None;
        for cut in cuts(data.len(), *every, *step) {
            let p = parse(parser, &data[..cut]);
            let ctx = format!("{parser} {fixture} prefix {cut}/{}", data.len());
            is_prefix(&p.root, &whole.root, "root").unwrap_or_else(|e| panic!("{ctx}: not a prefix of the whole tree: {e}"));
            spans_inside(&p.root, 1, cut as u64, "root").unwrap_or_else(|e| panic!("{ctx}: {e}"));
            // A source of the chain is never longer than the whole file's version of it.
            for (id, len) in &p.sources {
                if let Some((_, whole_len)) = whole.sources.iter().find(|(i, _)| i == id) {
                    assert!(len <= whole_len, "{ctx}: source {id} is longer than in the whole parse");
                }
            }
            if cut < used {
                let cut_root = p.root.cut || p.state != RunState::Done || (*parser == "tflite" && any_cut(&p.root));
                let clean_boundary = !p.root.cut && p.root.span.is_some_and(|s| s.length as usize <= cut) && p.root.children.len() < whole.root.children.len();
                assert!(cut_root || clean_boundary, "{ctx}: the root looks complete: state {:?}", p.state);
            } else {
                assert_eq!(p.root.value, whole.root.value, "{ctx}: from {used} bytes on the tree is the whole file's");
                assert_eq!(p.root.children.len(), whole.root.children.len(), "{ctx}");
            }
            if let Some((c0, prev)) = &last {
                is_prefix(prev, &p.root, "root").unwrap_or_else(|e| panic!("{ctx}: the tree of prefix {c0} is not a prefix of this one: {e}"));
            }
            last = Some((cut, p.root));
        }
    }
}

#[test]
fn a_value_type_check() {
    // The harness' own sanity: the empty prefix parses to something, never a panic.
    let _ = Value::Null;
    for (parser, fixture, _, _) in CASES {
        let data = std::fs::read(root().join("fixtures").join(fixture)).unwrap();
        let p = parse(parser, &data[..0]);
        assert!(p.root.cut || p.state != RunState::Done, "{parser}: an empty file cannot be a complete {fixture}");
    }
}
