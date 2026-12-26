//! The safetensors plugin end to end through the `pparse` binary, with the json plugin beside it (the
//! header is a json child read with deref): native and WASM builds, every load option, validation,
//! truncation, and a sparse 200 GB file read lazily.

use std::path::{Path, PathBuf};
use std::process::{Command, Output};
use std::sync::OnceLock;

fn root() -> PathBuf {
    Path::new(env!("CARGO_MANIFEST_DIR")).join("../..")
}

fn scratch(name: &str) -> PathBuf {
    let d = PathBuf::from(env!("CARGO_TARGET_TMPDIR")).join(format!("st-{name}"));
    let _ = std::fs::remove_dir_all(&d);
    std::fs::create_dir_all(&d).unwrap();
    d
}

fn build(args: &[&str], rustflags: Option<&str>, target_dir: Option<&Path>) {
    let mut c = Command::new(env!("CARGO"));
    c.args(["build", "--offline"]).args(args).current_dir(root().join("rust"));
    if let Some(f) = rustflags {
        c.env("RUSTFLAGS", f);
    }
    if let Some(t) = target_dir {
        c.env("CARGO_TARGET_DIR", t);
    }
    assert!(c.status().unwrap().success(), "build {args:?}");
}

/// (native dir, wasm dir): both hold json and safetensors.
fn dirs() -> &'static (PathBuf, PathBuf) {
    static CELL: OnceLock<(PathBuf, PathBuf)> = OnceLock::new();
    CELL.get_or_init(|| {
        build(&["-p", "pparse-plugin-json", "-p", "pparse-plugin-safetensors"], None, None);
        let wasm_target = PathBuf::from(env!("CARGO_TARGET_TMPDIR")).join("st-wasm-target");
        build(
            &["--release", "--target", "wasm32v1-none", "-p", "pparse-plugin-json", "-p", "pparse-plugin-safetensors"],
            Some("-C target-feature=+sign-ext,+nontrapping-fptoint,+bulk-memory,+multivalue"),
            Some(&wasm_target),
        );
        let native = scratch("native");
        let wasm = scratch("wasm");
        for n in ["json", "safetensors"] {
            std::fs::copy(root().join(format!("rust/target/debug/libpparse_plugin_{n}.so")), native.join(format!("{n}.so"))).unwrap();
            std::fs::copy(wasm_target.join(format!("wasm32v1-none/release/pparse_plugin_{n}.wasm")), wasm.join(format!("{n}.wasm"))).unwrap();
        }
        (native, wasm)
    })
}

fn run(dir: &Path, file: &Path, extra: &[&str]) -> Output {
    Command::new(env!("CARGO_BIN_EXE_pparse"))
        .args(["parse", file.to_str().unwrap(), "--plugins", dir.to_str().unwrap()])
        .args(extra)
        .output()
        .unwrap()
}

fn tree(dir: &Path, file: &Path, extra: &[&str]) -> String {
    let o = run(dir, file, extra);
    assert_eq!(o.status.code(), Some(0), "{extra:?}: {}{}", String::from_utf8_lossy(&o.stdout), String::from_utf8_lossy(&o.stderr));
    String::from_utf8_lossy(&o.stdout).into_owned()
}

/// A safetensors file: `header` (padded with spaces to 8 bytes) then `data` zero bytes.
fn st(name: &str, header: &str, data: usize) -> PathBuf {
    let mut h = header.as_bytes().to_vec();
    while h.len() % 8 != 0 {
        h.push(b' ');
    }
    let mut out = (h.len() as u64).to_le_bytes().to_vec();
    out.extend_from_slice(&h);
    out.resize(out.len() + data, 0);
    let p = PathBuf::from(env!("CARGO_TARGET_TMPDIR")).join(format!("st-in-{name}.safetensors"));
    std::fs::write(&p, out).unwrap();
    p
}

const GOOD: &str = r#"{"__metadata__":{"format":"pt","note":"café"},"a":{"dtype":"F32","shape":[2,3],"data_offsets":[0,24]},"b":{"dtype":"I8","shape":[4],"data_offsets":[24,28]},"c":{"dtype":"BF16","shape":[],"data_offsets":[28,30]}}"#;

#[test]
fn tensors_metadata_and_spans() {
    let (native, _) = dirs();
    let f = st("good", GOOD, 30);
    let out = tree(native, &f, &[]);
    for want in [
        "\"header_length\"",
        "[\"tensor_count\", 3]",
        "[\"name\", \"a\"], [\"dtype\", \"F32\"], [\"shape\", [2, 3]], [\"data_offsets\", [0, 24]], [\"nbytes\", 24]",
        "[\"name\", \"c\"], [\"dtype\", \"BF16\"], [\"shape\", []], [\"data_offsets\", [28, 30]], [\"nbytes\", 2]",
        "metadata",
        "\"note\", \"café\"",
    ] {
        assert!(out.contains(want), "missing {want}:\n{out}");
    }
    // The tensor nodes' spans are the data bytes: the header is 8 + len, the first tensor starts there.
    let hl = std::fs::read(&f).unwrap()[..8].to_vec();
    let hl = u64::from_le_bytes(hl.try_into().unwrap());
    assert!(out.contains(&format!("tensor @1:{}+24", 8 + hl)), "{out}");
    assert!(!out.contains("error"), "{out}");
}

#[test]
fn native_wasm_and_every_option_give_one_tree() {
    let (native, wasm) = dirs();
    let f = st("opts", GOOD, 30);
    let base = tree(native, &f, &[]);
    for (d, extra) in [
        (wasm, vec![]),
        (native, vec!["--budget", "1"]),
        (native, vec!["--fresh-contexts"]),
        (native, vec!["--budget", "2", "--fresh-contexts"]),
        (native, vec!["--order", "depth"]),
        (wasm, vec!["--budget", "1", "--fresh-contexts", "--order", "depth"]),
    ] {
        assert_eq!(tree(d, &f, &extra), base, "{extra:?}");
    }
}

#[test]
fn many_tensors_cross_the_pages() {
    let (native, wasm) = dirs();
    // 300 tensors: several key pages and several field batches, one of them sharing the page with
    // __metadata__ in the middle.
    let mut h = String::from("{");
    for i in 0..300 {
        if i == 150 {
            h.push_str("\"__metadata__\":{\"k\":\"v\"},");
        }
        h.push_str(&format!("\"t{i:03}\":{{\"dtype\":\"U8\",\"shape\":[{}],\"data_offsets\":[{},{}]}},", 4, i * 4, i * 4 + 4));
    }
    h.pop();
    h.push('}');
    let f = st("many", &h, 1200);
    let base = tree(native, &f, &[]);
    assert!(base.contains("[\"tensor_count\", 300]") && !base.contains("error"), "{}", &base[..300]);
    let names: Vec<&str> = base.lines().filter(|l| l.contains(" tensor @")).collect();
    assert_eq!(names.len(), 300);
    // Tensors come out in header order, with metadata where it stood.
    assert!(names[0].contains("\"t000\"") && names[299].contains("\"t299\""));
    assert_eq!(tree(wasm, &f, &["--budget", "1"]), base);
}

#[test]
fn invalid_files_are_reported_and_keep_what_they_can() {
    let (native, _) = dirs();
    let t = |a: u64, b: u64, shape: &str| format!(r#"{{"dtype":"U8","shape":[{shape}],"data_offsets":[{a},{b}]}}"#);
    let cases: Vec<(String, usize, &str)> = vec![
        (format!(r#"{{"a":{},"b":{}}}"#, t(0, 4, "4"), t(2, 6, "4")), 6, "tensor data offsets overlap"),
        (format!(r#"{{"a":{},"b":{}}}"#, t(0, 4, "4"), t(8, 12, "4")), 12, "tensor data offsets leave a gap"),
        (format!(r#"{{"a":{}}}"#, t(0, 4, "4")), 2, "tensor data extends past the end of the file"),
        (format!(r#"{{"a":{}}}"#, t(0, 4, "4")), 9, "bytes after the last tensor"),
        (format!(r#"{{"a":{}}}"#, t(4, 0, "4")), 4, "data_offsets are reversed"),
        (format!(r#"{{"a":{}}}"#, t(0, 4, "5")), 4, "shape and dtype imply a different length"),
        (r#"{"a":{"dtype":"F32","shape":[1],"data_offsets":[0,4]},"b":{"dtype":"NOPE","shape":[1],"data_offsets":[4,5]}}"#.into(), 5, "tensor"),
        (r#"{"a":{"shape":[1],"data_offsets":[0,1]}}"#.into(), 1, "dtype is missing or not a string"),
        (r#"{"a":{"dtype":"U8","data_offsets":[0,1]}}"#.into(), 1, "shape must be an array of non-negative integers"),
        (r#"{"a":{"dtype":"U8","shape":[-1],"data_offsets":[0,1]}}"#.into(), 1, "shape must be an array of non-negative integers"),
        (r#"{"a":{"dtype":"U8","shape":[1],"data_offsets":[0]}}"#.into(), 1, "data_offsets must be two non-negative integers"),
        (r#"{"a":{"dtype":"U8","shape":[1],"data_offsets":"x"}}"#.into(), 1, "data_offsets must be two non-negative integers"),
        (r#"{"a":5}"#.into(), 0, "dtype is missing or not a string"),
        (r#"{"__metadata__":{"x":1}}"#.into(), 0, "__metadata__ entries must be strings"),
        (r#"{"__metadata__":[1]}"#.into(), 0, "__metadata__ must be an object of strings"),
        (r#"{"a":{"dtype":"F4","shape":[3],"data_offsets":[0,2]}}"#.into(), 2, "whole number of bytes"),
        (format!("{{\"a\":{}}}\0", t(0, 4, "4")), 4, "bytes that are not spaces follow the JSON object"),
        (format!("{{\"a\":{}}}{}x", t(0, 4, "4"), " ".repeat(70000)), 4, "bytes that are not spaces follow the JSON object"),
    ];
    for (header, data, want) in cases {
        let f = st("bad", &header, data);
        let o = run(native, &f, &[]);
        let out = String::from_utf8_lossy(&o.stdout).into_owned();
        assert!(out.contains(want), "{header}: wanted {want:?}\n{out}\n{}", String::from_utf8_lossy(&o.stderr));
    }
}

#[test]
fn a_bad_header_fails_the_node() {
    let (native, _) = dirs();
    for (bytes, want) in [
        (b"[1, 2]  ".to_vec(), "not a valid JSON object"),
        (b"{\"a\": ".to_vec(), "not a valid JSON object"),
        (b"not json".to_vec(), "not a valid JSON object"),
    ] {
        let mut data = (bytes.len() as u64).to_le_bytes().to_vec();
        data.extend_from_slice(&bytes);
        let p = PathBuf::from(env!("CARGO_TARGET_TMPDIR")).join("st-in-badheader.safetensors");
        std::fs::write(&p, data).unwrap();
        let out = String::from_utf8_lossy(&run(native, &p, &[]).stdout).into_owned();
        assert!(out.contains("[failed]") && out.contains(want), "{out}");
    }
    // A header length that is not plausible, and one past the end of the file.
    for len in [0u64, 1, 200_000_000, 1 << 40] {
        let mut data = len.to_le_bytes().to_vec();
        data.extend_from_slice(b"{}      ");
        let p = PathBuf::from(env!("CARGO_TARGET_TMPDIR")).join("st-in-badlen.safetensors");
        std::fs::write(&p, data).unwrap();
        let out = String::from_utf8_lossy(&run(native, &p, &[]).stdout).into_owned();
        assert!(out.contains("[failed]"), "length {len}: {out}");
    }
}

#[test]
fn every_prefix_ends_cleanly() {
    let (native, _) = dirs();
    let full = std::fs::read(st("prefix-src", GOOD, 30)).unwrap();
    let p = PathBuf::from(env!("CARGO_TARGET_TMPDIR")).join("st-in-prefix.safetensors");
    // Every cut of the header and a few of the data, with the node's span cut as the file is.
    for n in (0..full.len()).filter(|n| n % 5 == 0 || *n < 12 || *n + 3 > full.len()) {
        std::fs::write(&p, &full[..n]).unwrap();
        let o = run(native, &p, &["--budget", "4"]);
        let out = String::from_utf8_lossy(&o.stdout);
        assert!(o.status.code().is_some_and(|c| c <= 3), "prefix {n}: {out}{}", String::from_utf8_lossy(&o.stderr));
        if n >= 8 && n < full.len() {
            // Anything cut short is reported, never silently accepted.
            assert!(out.contains("[failed]") || out.contains("error") || out.contains("truncated") || !o.status.success(), "prefix {n}: {out}");
        }
    }
}

#[test]
fn the_fixtures_parse() {
    let (native, _) = dirs();
    for name in ["model.safetensors", "model-00001-of-00002.safetensors", "model-00002-of-00002.safetensors"] {
        let out = tree(native, &root().join("fixtures").join(name), &[]);
        assert!(out.contains("tensor @") && !out.contains("[failed]"), "{name}: {out}");
    }
}

/// A 200 GB sparse file: a real header and holes. Parsing and listing the tensors reads about the
/// header and nothing of the data, and memory stays small.
#[test]
fn a_200_gb_sparse_file_is_read_lazily() {
    let (native, _) = dirs();
    let n: u64 = 1000;
    let per: u64 = 200_000_000;
    let mut h = String::from("{\"__metadata__\":{\"format\":\"pt\"}");
    for i in 0..n {
        h.push_str(&format!(",\"layer.{i}.weight\":{{\"dtype\":\"U8\",\"shape\":[{per}],\"data_offsets\":[{},{}]}}", i * per, (i + 1) * per));
    }
    h.push('}');
    let mut hb = h.into_bytes();
    while hb.len() % 8 != 0 {
        hb.push(b' ');
    }
    let p = PathBuf::from(env!("CARGO_TARGET_TMPDIR")).join("st-in-sparse.safetensors");
    {
        use std::io::Write;
        let mut f = std::fs::File::create(&p).unwrap();
        f.write_all(&(hb.len() as u64).to_le_bytes()).unwrap();
        f.write_all(&hb).unwrap();
        f.set_len(8 + hb.len() as u64 + n * per).unwrap();
    }
    let size = std::fs::metadata(&p).unwrap().len();
    assert!(size > 200_000_000_000);
    let o = run(native, &p, &["--stats"]);
    let _ = std::fs::remove_file(&p);
    assert_eq!(o.status.code(), Some(0), "{}", String::from_utf8_lossy(&o.stderr));
    let out = String::from_utf8_lossy(&o.stdout);
    assert_eq!(out.lines().filter(|l| l.contains(" tensor @")).count(), n as usize);
    assert!(out.contains("[\"tensor_count\", 1000]") && !out.contains("[failed]"));
    let err = String::from_utf8_lossy(&o.stderr);
    let get = |k: &str| -> u64 { err.split_whitespace().find_map(|w| w.strip_prefix(k)).and_then(|v| v.parse().ok()).unwrap_or(u64::MAX) };
    let (read, rss) = (get("bytes_read="), get("peak_rss_kib="));
    eprintln!("200 GB file: header {} bytes, bytes read {read}, peak RSS {rss} KiB", hb.len());
    // About the header: the 8-byte length, the header, in 64 KiB blocks. Never the data.
    assert!(read >= hb.len() as u64 && read <= 3 * hb.len() as u64 + (1 << 17), "read {read} for a header of {}", hb.len());
    assert!(rss < 100 * 1024, "peak RSS {rss} KiB");
}

/// Tensor data never appears in a step message: with 8 MiB of tensor data, every recorded step of both
/// plugins is small, and the recordings together are far smaller than the data.
#[test]
fn tensor_data_is_not_in_any_step_message() {
    let (native, _) = dirs();
    let h = r#"{"a":{"dtype":"U8","shape":[4194304],"data_offsets":[0,4194304]},"b":{"dtype":"U8","shape":[4194304],"data_offsets":[4194304,8388608]}}"#;
    let f = st("messages", h, 8 << 20);
    let rec = scratch("record");
    let o = run(native, &f, &["--record", rec.to_str().unwrap()]);
    assert_eq!(o.status.code(), Some(0));
    let mut total = 0;
    for name in ["safetensors.steps", "json.steps"] {
        let n = std::fs::metadata(rec.join(name)).unwrap_or_else(|e| panic!("{name}: {e}")).len();
        eprintln!("{name}: {n} bytes recorded for 8 MiB of tensor data");
        total += n;
    }
    assert!(total < 256 * 1024, "recorded {total} bytes");
}
