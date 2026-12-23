//! Platform integration for pparse: byte sources for the host core.
//!
//! The core is `no_std`; everything that touches the operating system lives here. Sources are
//! reads at an offset: in-memory bytes, a file read with `pread`, and a read-only memory
//! mapping. A growing file reports a pending end until it is sealed. Ranges the core is about
//! to read can be prefetched in coalesced batches.
//!
//! This crate holds the only `unsafe` code of the host: the `mmap` call and the slice over it
//! (module `mmap`), and loading native plugins (module `native`).
#![deny(unsafe_code)]

#[cfg(all(unix, target_pointer_width = "64"))]
#[allow(unsafe_code)]
mod mmap;

#[cfg(all(unix, target_pointer_width = "64"))]
pub use mmap::Mmap;

#[cfg(feature = "wasm-wasmi")]
mod wasm;
#[cfg(feature = "wasm-wasmi")]
pub use wasm::{MAX_MEMORY, STEP_FUEL, WasmContext, WasmError, WasmModule, WasmPlugins};

mod discovery;
mod elf;
mod rpc;
pub use discovery::{BundleInfo, Discovery, DiscoveryStats, PluginInfo, PluginSet, PluginSource, ProfileInfo, ProfileSource, Registry, Skipped};
pub use rpc::{FRAME_CAP, read_frame, write_frame, RpcCommand, RpcContext, RpcError, RpcPlugins};

#[cfg(all(target_os = "linux", target_pointer_width = "64"))]
#[allow(unsafe_code)]
mod native;

#[cfg(all(target_os = "linux", target_pointer_width = "64"))]
pub use native::{LoadError, NativeLibrary, NativePlugins};

use pparse_core::{EndState, Extent, SourceKind, Sources, Store};
use std::collections::BTreeMap;
use std::fs::File;
use std::io;
use std::path::Path;

/// Positional reads from something with a length.
pub trait ReadAt {
    /// The current length in bytes.
    fn len(&self) -> io::Result<u64>;
    /// Read into `buf` at `offset`; returns how many bytes were read (0 at or past the end).
    fn read_at(&self, offset: u64, buf: &mut [u8]) -> io::Result<usize>;
}

impl ReadAt for Vec<u8> {
    fn len(&self) -> io::Result<u64> {
        Ok(<[u8]>::len(self) as u64)
    }
    fn read_at(&self, offset: u64, buf: &mut [u8]) -> io::Result<usize> {
        let start = (offset as usize).min(<[u8]>::len(self));
        let n = buf.len().min(<[u8]>::len(self) - start);
        buf[..n].copy_from_slice(&self[start..start + n]);
        Ok(n)
    }
}

#[cfg(unix)]
impl ReadAt for File {
    fn len(&self) -> io::Result<u64> {
        Ok(self.metadata()?.len())
    }
    fn read_at(&self, offset: u64, buf: &mut [u8]) -> io::Result<usize> {
        std::os::unix::fs::FileExt::read_at(self, buf, offset)
    }
}

#[cfg(all(unix, target_pointer_width = "64"))]
impl ReadAt for Mmap {
    fn len(&self) -> io::Result<u64> {
        Ok(self.as_slice().len() as u64)
    }
    fn read_at(&self, offset: u64, buf: &mut [u8]) -> io::Result<usize> {
        let s = self.as_slice();
        let start = (offset as usize).min(s.len());
        let n = buf.len().min(s.len() - start);
        buf[..n].copy_from_slice(&s[start..start + n]);
        Ok(n)
    }
}

/// Bytes read from sources by this process (every read of a reader, including prefetch).
static BYTES_READ: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);

/// How many bytes sources have been read for so far (for `pparse --stats` and the lazy-parse tests).
pub fn bytes_read() -> u64 {
    BYTES_READ.load(std::sync::atomic::Ordering::Relaxed)
}

/// Count bytes the host reads itself (identification).
pub fn count_read(n: u64) {
    BYTES_READ.fetch_add(n, std::sync::atomic::Ordering::Relaxed);
}

/// Block size of the small-read cache.
const BLOCK: u64 = 64 << 10;

/// Neighbouring prefetch ranges closer than this are read as one.
const MERGE_GAP: u64 = 4096;
/// The largest single prefetched read, and the most prefetched bytes kept per source.
const PREFETCH_READ_MAX: u64 = 1 << 20;
const PREFETCH_KEEP_MAX: u64 = 16 << 20;

/// One source: a reader, whether its end can still move, and prefetched data.
pub struct Source {
    reader: Box<dyn ReadAt>,
    growing: bool,
    sealed: bool,
    prefetched: Vec<(u64, Vec<u8>)>,
    /// The last block read for a small request, so a run of small neighbouring reads (a parser
    /// stepping through a header) touches the file once per block.
    block: std::sync::Mutex<Option<(u64, Vec<u8>)>>,
}

impl Source {
    fn new(reader: Box<dyn ReadAt>, growing: bool) -> Self {
        Source { reader, growing, sealed: false, prefetched: Vec::new(), block: std::sync::Mutex::new(None) }
    }

    fn end(&self) -> io::Result<EndState> {
        let n = self.reader.len()?;
        Ok(if self.growing && !self.sealed { EndState::Pending(n) } else { EndState::Final(n) })
    }

    /// Up to `length` bytes at `offset`, fewer at the end of the source.
    fn read_up_to(&self, offset: u64, length: u64) -> Vec<u8> {
        for (at, data) in &self.prefetched {
            if offset >= *at && offset + length <= at + data.len() as u64 {
                let s = (offset - at) as usize;
                return data[s..s + length as usize].to_vec();
            }
        }
        self.read_up_to_direct(offset, length)
    }

    /// Read `ranges` ahead, coalescing near neighbours into single reads.
    fn prefetch(&mut self, ranges: &[(u64, u64)]) {
        let mut sorted: Vec<(u64, u64)> = ranges.iter().copied().filter(|r| r.1 > 0).collect();
        sorted.sort_unstable();
        let mut merged: Vec<(u64, u64)> = Vec::new();
        for (off, len) in sorted {
            match merged.last_mut() {
                Some(last) if off <= last.0 + last.1 + MERGE_GAP && (off + len).max(last.0 + last.1) - last.0 <= PREFETCH_READ_MAX => {
                    last.1 = (off + len).max(last.0 + last.1) - last.0;
                }
                _ => merged.push((off, len)),
            }
        }
        self.prefetched.clear();
        let mut kept = 0;
        for (off, len) in merged {
            if len > PREFETCH_READ_MAX || kept + len > PREFETCH_KEEP_MAX {
                continue;
            }
            let data = self.read_up_to_direct(off, len);
            kept += data.len() as u64;
            self.prefetched.push((off, data));
        }
    }

    /// Read from the reader itself, ignoring prefetched data.
    fn read_up_to_direct(&self, offset: u64, length: u64) -> Vec<u8> {
        if length <= BLOCK / 2 && !self.growing {
            // A small read goes through a one-block cache. A growing source is not cached: its end
            // moves, and a short block would stay short.
            let mut cache = self.block.lock().unwrap_or_else(|e| e.into_inner());
            let hit = |c: &Option<(u64, Vec<u8>)>| {
                c.as_ref().and_then(|(at, d)| {
                    let (s, e) = (offset.checked_sub(*at)? as usize, (offset - at + length) as usize);
                    (e <= d.len()).then(|| d[s..e].to_vec())
                })
            };
            if let Some(d) = hit(&cache) {
                return d;
            }
            let start = offset / 4096 * 4096;
            let block = self.read_raw(start, BLOCK);
            *cache = Some((start, block));
            return match hit(&cache) {
                Some(d) => d,
                // The request runs past the end of the source (or the block): read it as it is.
                None => {
                    drop(cache);
                    self.read_raw(offset, length)
                }
            };
        }
        self.read_raw(offset, length)
    }

    fn read_raw(&self, offset: u64, length: u64) -> Vec<u8> {
        let mut out = vec![0u8; length as usize];
        let mut got = 0;
        while got < out.len() {
            match self.reader.read_at(offset + got as u64, &mut out[got..]) {
                Ok(0) | Err(_) => break,
                Ok(n) => got += n,
            }
        }
        out.truncate(got);
        count_read(got as u64);
        out
    }
}

/// The sources of a host, by store source id. Implements the core's `Sources`.
#[derive(Default)]
pub struct SourceSet {
    sources: BTreeMap<u64, Source>,
}

fn unipath_of(path: &Path) -> String {
    let abs = std::fs::canonicalize(path).unwrap_or_else(|_| path.to_path_buf());
    format!("file://{}", abs.display())
}

impl SourceSet {
    pub fn new() -> Self {
        Self::default()
    }

    fn register(&mut self, store: &mut Store, unipath: &str, kind: SourceKind, source: Source) -> io::Result<u64> {
        let end = source.end()?;
        let id = store.source_add(unipath, kind, end);
        self.sources.insert(id, source);
        Ok(id)
    }

    /// An in-memory source; its end is final.
    pub fn add_bytes(&mut self, store: &mut Store, unipath: &str, data: Vec<u8>) -> io::Result<u64> {
        self.register(store, unipath, SourceKind::File, Source::new(Box::new(data), false))
    }

    /// Any reader, for tests and for sources the host builds itself.
    pub fn add_reader(&mut self, store: &mut Store, unipath: &str, reader: Box<dyn ReadAt>, growing: bool) -> io::Result<u64> {
        self.register(store, unipath, SourceKind::File, Source::new(reader, growing))
    }

    /// A file read with `pread`; its end is final.
    #[cfg(unix)]
    pub fn add_file(&mut self, store: &mut Store, path: &Path) -> io::Result<u64> {
        let file = File::open(path)?;
        self.register(store, &unipath_of(path), SourceKind::File, Source::new(Box::new(file), false))
    }

    /// A file mapped read-only. The file must not be truncated while it is mapped.
    #[cfg(all(unix, target_pointer_width = "64"))]
    pub fn add_mmap(&mut self, store: &mut Store, path: &Path) -> io::Result<u64> {
        let map = Mmap::map(&File::open(path)?)?;
        self.register(store, &unipath_of(path), SourceKind::File, Source::new(Box::new(map), false))
    }

    /// A file that may still grow (test mode): its end is pending at the current length until
    /// [`SourceSet::seal`].
    #[cfg(unix)]
    pub fn add_growing_file(&mut self, store: &mut Store, path: &Path) -> io::Result<u64> {
        let file = File::open(path)?;
        self.register(store, &unipath_of(path), SourceKind::File, Source::new(Box::new(file), true))
    }

    /// Re-read the length of a source and record its end state in the store. Returns the new
    /// state; call `Driver::source_changed` when it moved.
    pub fn refresh(&mut self, store: &mut Store, id: u64) -> io::Result<EndState> {
        let end = self.sources.get(&id).ok_or_else(|| io::Error::new(io::ErrorKind::NotFound, "no such source"))?.end()?;
        store.source_set_end(id, end).map_err(|_| io::Error::new(io::ErrorKind::NotFound, "no such source"))?;
        Ok(end)
    }

    /// The source will not grow any more: its end becomes final at its current length.
    pub fn seal(&mut self, store: &mut Store, id: u64) -> io::Result<EndState> {
        self.sources.get_mut(&id).ok_or_else(|| io::Error::new(io::ErrorKind::NotFound, "no such source"))?.sealed = true;
        self.refresh(store, id)
    }
}

impl Sources for SourceSet {
    fn read(&mut self, range: Extent) -> Option<Vec<u8>> {
        let data = self.read_up_to(range);
        (data.len() as u64 == range.length).then_some(data)
    }

    fn read_up_to(&mut self, range: Extent) -> Vec<u8> {
        match self.sources.get(&range.source) {
            Some(s) => s.read_up_to(range.offset, range.length),
            None => Vec::new(),
        }
    }

    fn prefetch(&mut self, ranges: &[Extent]) {
        let mut by_source: BTreeMap<u64, Vec<(u64, u64)>> = BTreeMap::new();
        for r in ranges {
            by_source.entry(r.source).or_default().push((r.offset, r.length));
        }
        for (id, rs) in by_source {
            if let Some(s) = self.sources.get_mut(&id) {
                s.prefetch(&rs);
            }
        }
    }
}
