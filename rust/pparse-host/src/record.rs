//! Recording and replaying plugin steps.
//!
//! A recording is a file of frames (four-byte length, then CBOR) in the format the Python SDK's
//! `serve(record=...)` writes: `["fixed", digest, value]` before the first step that uses a fixed
//! state, and `["step", input, output]` with both messages as byte strings, the input naming its
//! fixed state by digest. The host also writes `["context"]` where a new plugin context starts, so
//! a replay can start fresh contexts at the same places. Replay feeds the recorded inputs to a
//! plugin and compares every output byte for byte.

use pparse_cbor::{Decoder, Limits, encode_value, write_bytes, write_head, write_text};
use pparse_core::{Context, Plugins, Scanner, Trap};
use pparse_msg::{Fixed, Input};
use pparse_platform::{read_frame, write_frame};
use std::cell::RefCell;
use std::collections::BTreeMap;
use std::fs::File;
use std::io::BufWriter;
use std::path::{Path, PathBuf};
use std::rc::Rc;

/// One recording file: the fixed states it already holds.
struct Recording {
    out: BufWriter<File>,
    fixed: Vec<Vec<u8>>,
}

impl Recording {
    fn frame(&mut self, body: &[u8]) {
        // A recording that cannot be written is a lost debugging aid, not a reason to stop the parse.
        let _ = write_frame(&mut self.out, body);
        let _ = std::io::Write::flush(&mut self.out);
    }
}

type Shared = Rc<RefCell<Recording>>;

/// Wraps `Plugins` so every context step is recorded in `dir/<plugin>.steps`.
pub struct RecordingPlugins<P: Plugins> {
    inner: P,
    dir: PathBuf,
    files: BTreeMap<String, Shared>,
}

impl<P: Plugins> RecordingPlugins<P> {
    pub fn new(inner: P, dir: &Path) -> std::io::Result<Self> {
        std::fs::create_dir_all(dir)?;
        Ok(RecordingPlugins { inner, dir: dir.to_path_buf(), files: BTreeMap::new() })
    }
}

impl<P: Plugins> Plugins for RecordingPlugins<P> {
    fn version(&self, parser: &str) -> Option<String> {
        self.inner.version(parser)
    }

    fn probe_context(&mut self, parser: &str) -> Option<Box<dyn Context>> {
        self.inner.probe_context(parser)
    }

    fn scanner(&self) -> Option<Rc<Scanner>> {
        self.inner.scanner()
    }

    fn bundle_file(&self, profile: &str) -> Option<Vec<u8>> {
        self.inner.bundle_file(profile)
    }

    fn context(&mut self, parser: &str) -> Option<Box<dyn Context>> {
        let ctx = self.inner.context(parser)?;
        let file = match self.files.get(parser) {
            Some(f) => f.clone(),
            None => {
                let out = BufWriter::new(File::create(self.dir.join(format!("{parser}.steps"))).ok()?);
                let f = Rc::new(RefCell::new(Recording { out, fixed: Vec::new() }));
                self.files.insert(parser.to_string(), f.clone());
                f
            }
        };
        let mut marker = Vec::new();
        write_head(&mut marker, 4, 1);
        write_text(&mut marker, "context");
        file.borrow_mut().frame(&marker);
        Some(Box::new(Recorder { ctx, file }))
    }
}

struct Recorder {
    ctx: Box<dyn Context>,
    file: Shared,
}

impl Context for Recorder {
    fn step(&mut self, input: &[u8]) -> Result<Vec<u8>, Trap> {
        let output = self.ctx.step(input)?;
        // Only committed work is recorded: a trap leaves nothing behind.
        let Ok(parsed) = Input::decode(input, &Limits::DEFAULT) else { return Ok(output) };
        let mut file = self.file.borrow_mut();
        let digest = match &parsed.fixed {
            Fixed::Full { digest, value } => {
                if !file.fixed.iter().any(|d| d == digest) {
                    let mut f = Vec::new();
                    write_head(&mut f, 4, 3);
                    write_text(&mut f, "fixed");
                    write_bytes(&mut f, digest);
                    encode_value(&mut f, value);
                    file.frame(&f);
                    file.fixed.push(digest.to_vec());
                }
                digest.to_vec()
            }
            Fixed::Digest(d) => d.to_vec(),
        };
        let mut by_digest = Vec::new();
        Input { fixed: Fixed::Digest(&digest), ..parsed }.encode(&mut by_digest);
        let mut f = Vec::new();
        write_head(&mut f, 4, 3);
        write_text(&mut f, "step");
        write_bytes(&mut f, &by_digest);
        write_bytes(&mut f, &output);
        file.frame(&f);
        Ok(output)
    }
}

/// What a replay found.
#[derive(Debug, Default, PartialEq, Eq)]
pub struct ReplayReport {
    pub steps: usize,
    pub contexts: usize,
    /// One line per problem.
    pub problems: Vec<String>,
}

/// Replay a recording against `plugin`'s contexts.
pub fn replay(file: &Path, plugin: &str, plugins: &mut dyn Plugins) -> Result<ReplayReport, String> {
    let mut r = std::io::BufReader::new(File::open(file).map_err(|e| format!("{}: {e}", file.display()))?);
    let mut report = ReplayReport::default();
    let mut fixed: BTreeMap<Vec<u8>, Vec<u8>> = BTreeMap::new();
    let mut ctx: Option<Box<dyn Context>> = None;
    let mut fresh = true;
    let mut frame_no = 0usize;
    while let Some(frame) = read_frame(&mut r) {
        frame_no += 1;
        let mut d = Decoder::new(&frame, Limits::DEFAULT).map_err(|_| format!("frame {frame_no}: not CBOR"))?;
        let n = d.array_len().map_err(|_| format!("frame {frame_no}: not an array"))?;
        let name = d.text().map_err(|_| format!("frame {frame_no}: no name"))?;
        match (name, n) {
            ("context", 1) => {
                ctx = None;
                fresh = true;
            }
            ("fixed", 3) => {
                let digest = d.bytes().map_err(|_| format!("frame {frame_no}: bad digest"))?.to_vec();
                fixed.insert(digest, frame[d.position()..].to_vec());
            }
            ("step", 3) => {
                let input = d.bytes().map_err(|_| format!("frame {frame_no}: bad input"))?;
                let want = d.bytes().map_err(|_| format!("frame {frame_no}: bad output"))?;
                if ctx.is_none() {
                    ctx = Some(plugins.context(plugin).ok_or_else(|| format!("no context for plugin {plugin}"))?);
                    report.contexts += 1;
                    fresh = true;
                }
                let mut sent = input.to_vec();
                if fresh {
                    // A fresh context is given the fixed state in full.
                    let parsed = Input::decode(input, &Limits::DEFAULT).map_err(|_| format!("frame {frame_no}: input does not decode"))?;
                    let Fixed::Digest(digest) = &parsed.fixed else { return Err(format!("frame {frame_no}: recorded input is not by digest")) };
                    let enc = fixed.get(*digest).ok_or_else(|| format!("frame {frame_no}: fixed state was never recorded"))?;
                    let value = pparse_cbor::decode_value(enc, &Limits::DEFAULT).map_err(|_| format!("frame {frame_no}: fixed state does not decode"))?;
                    sent.clear();
                    Input { fixed: Fixed::Full { digest, value }, ..parsed }.encode(&mut sent);
                    fresh = false;
                }
                report.steps += 1;
                match ctx.as_mut().expect("context").step(&sent) {
                    Ok(got) if got == want => {}
                    Ok(_) => report.problems.push(format!("step {}: the output differs from the recording", report.steps)),
                    Err(Trap) => report.problems.push(format!("step {}: the plugin trapped", report.steps)),
                }
            }
            _ => return Err(format!("frame {frame_no}: unknown frame {name:?}")),
        }
    }
    Ok(report)
}
