//! Native plugins: shared libraries that export `pparse_plugin_v1_<id>` (spec/abi-v1.md).
//!
//! Loading is: check the file is an ELF shared object for this CPU, `dlopen` it, resolve the one
//! entry symbol, call it, check the table's `abi_version`, then ask a fresh context for the
//! manifest and check its id. A library stays loaded for the life of the process: unloading a
//! Rust or C++ plugin can run destructors and thread-local cleanup that no longer exist, so the
//! host never calls `dlclose`. That is what lets the function table be `&'static`.
//!
//! Native plugins run in the host's process without a sandbox; a crash ends the host. Untrusted
//! plugins run as WASM or RPC.

use pparse_cbor::Limits;
use pparse_core::{Context, Plugins, Trap};
use pparse_msg::Manifest;
use std::collections::BTreeMap;
use std::ffi::{CStr, CString, c_char, c_int, c_void};
use std::fmt;
use std::io::Read;
use std::os::unix::fs::MetadataExt;
use std::path::{Path, PathBuf};
use std::sync::Mutex;

/// Files loaded so far, by path, as (device, inode). glibc answers a second `dlopen` of the same
/// path with the library it already has, so a replaced file would silently run the old code.
static LOADED: Mutex<BTreeMap<PathBuf, (u64, u64)>> = Mutex::new(BTreeMap::new());

#[link(name = "dl")]
unsafe extern "C" {
    fn dlopen(filename: *const c_char, flag: c_int) -> *mut c_void;
    fn dlsym(handle: *mut c_void, symbol: *const c_char) -> *mut c_void;
    fn dlerror() -> *mut c_char;
}

const RTLD_NOW: c_int = 2;
const RTLD_LOCAL: c_int = 0;

/// `struct pparse_plugin_v1` of `pparse_plugin_v1.h`.
#[repr(C)]
struct Table {
    abi_version: u32,
    new_context: extern "C" fn() -> u32,
    free_context: extern "C" fn(u32),
    alloc: extern "C" fn(u32, u32) -> u32,
    step: extern "C" fn(u32, u32, u32) -> u64,
    manifest: extern "C" fn(u32) -> u64,
    arena_base: extern "C" fn(u32) -> *mut u8,
}

/// Why a library was refused. `Display` gives the message for a user.
#[derive(Debug)]
pub enum LoadError {
    /// The file could not be read.
    Io(std::io::Error),
    /// The id is not `[a-z][a-z0-9_]{0,62}`.
    BadId,
    /// The file does not start with an ELF header of a shared object.
    NotSharedObject,
    /// The file is for another word size or byte order.
    WrongClass,
    /// The file was built for another CPU (ELF `e_machine` values).
    WrongArchitecture { file: u16, host: u16 },
    /// `dlopen` refused it; the loader's message.
    Dlopen(String),
    /// The library has no `pparse_plugin_v1_<id>` symbol.
    NoSymbol(String),
    /// The entry returned no table.
    NoTable,
    /// The table's `abi_version` is not 1.
    AbiVersion(u32),
    /// A table function is missing or the manifest could not be read from a fresh context.
    BadManifest,
    /// The manifest names another plugin or ABI version.
    ManifestMismatch,
    /// A different file was already loaded from this path in this process. A loaded library is
    /// never unloaded and the system loader would hand back the old one; restart to use the new file.
    Replaced,
}

impl fmt::Display for LoadError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            LoadError::Io(e) => write!(f, "cannot read the plugin file: {e}"),
            LoadError::BadId => write!(f, "plugin ids are lowercase letters, digits and underscores, starting with a letter, at most 63 characters"),
            LoadError::NotSharedObject => write!(f, "not an ELF shared object"),
            LoadError::WrongClass => write!(f, "the plugin is not a 64-bit little-endian binary like this host"),
            LoadError::WrongArchitecture { file, host } => {
                write!(f, "the plugin was built for another CPU (ELF machine {file}, this host is {host})")
            }
            LoadError::Dlopen(m) => write!(f, "the system loader refused the plugin: {m}"),
            LoadError::NoSymbol(s) => write!(f, "the library does not export {s}"),
            LoadError::NoTable => write!(f, "the plugin entry returned no function table"),
            LoadError::AbiVersion(v) => write!(f, "unsupported plugin ABI version {v} (this host speaks 1)"),
            LoadError::BadManifest => write!(f, "the plugin's manifest could not be read"),
            LoadError::ManifestMismatch => write!(f, "the manifest does not match the plugin id or ABI version"),
            LoadError::Replaced => write!(f, "a different file was already loaded from this path in this process (libraries are never unloaded); restart to use the new file"),
        }
    }
}

impl std::error::Error for LoadError {}

impl From<std::io::Error> for LoadError {
    fn from(e: std::io::Error) -> Self {
        LoadError::Io(e)
    }
}

#[cfg(target_arch = "x86_64")]
const HOST_MACHINE: u16 = 62;
#[cfg(target_arch = "aarch64")]
const HOST_MACHINE: u16 = 183;
#[cfg(target_arch = "riscv64")]
const HOST_MACHINE: u16 = 243;
#[cfg(not(any(target_arch = "x86_64", target_arch = "aarch64", target_arch = "riscv64")))]
const HOST_MACHINE: u16 = 0;

/// Check the ELF header: a 64-bit little-endian shared object for this CPU. Done before
/// `dlopen` so a wrong file gets a clear error instead of a loader message.
fn check_elf(header: &[u8]) -> Result<(), LoadError> {
    if header.len() < 20 || header[..4] != *b"\x7fELF" {
        return Err(LoadError::NotSharedObject);
    }
    if header[4] != 2 || header[5] != 1 {
        return Err(LoadError::WrongClass);
    }
    let kind = u16::from_le_bytes([header[16], header[17]]);
    if kind != 3 {
        return Err(LoadError::NotSharedObject);
    }
    let machine = u16::from_le_bytes([header[18], header[19]]);
    if machine != HOST_MACHINE {
        return Err(LoadError::WrongArchitecture { file: machine, host: HOST_MACHINE });
    }
    Ok(())
}

fn valid_id(id: &str) -> bool {
    let b = id.as_bytes();
    !b.is_empty() && b.len() <= 63 && b[0].is_ascii_lowercase() && b.iter().all(|c| c.is_ascii_lowercase() || c.is_ascii_digit() || *c == b'_')
}

/// A loaded plugin library: its function table, id and version. Cheap to copy; the library is
/// never unloaded.
#[derive(Clone, Copy)]
pub struct NativeLibrary {
    table: &'static Table,
    id: &'static str,
    version: &'static str,
    manifest: &'static [u8],
}

impl NativeLibrary {
    /// Load `path`, expecting the plugin `id`.
    pub fn open(path: &Path, id: &str) -> Result<NativeLibrary, LoadError> {
        if !valid_id(id) {
            return Err(LoadError::BadId);
        }
        let mut header = [0u8; 20];
        let n = std::fs::File::open(path)?.read(&mut header)?;
        check_elf(&header[..n])?;

        let meta = std::fs::metadata(path)?;
        let identity = (meta.dev(), meta.ino());
        {
            let mut loaded = LOADED.lock().unwrap_or_else(|e| e.into_inner());
            match loaded.get(path) {
                Some(prev) if *prev != identity => return Err(LoadError::Replaced),
                _ => {
                    loaded.insert(path.to_path_buf(), identity);
                }
            }
        }
        let c_path = CString::new(path.as_os_str().as_encoded_bytes()).map_err(|_| LoadError::NotSharedObject)?;
        // SAFETY: `c_path` is a valid NUL-terminated string. dlopen has no other preconditions;
        // a library's initializers run here, which is the trust the host places in a native plugin.
        let handle = unsafe { dlopen(c_path.as_ptr(), RTLD_NOW | RTLD_LOCAL) };
        if handle.is_null() {
            return Err(LoadError::Dlopen(last_dl_error()));
        }
        let symbol = format!("pparse_plugin_v1_{id}");
        let c_symbol = CString::new(symbol.clone()).map_err(|_| LoadError::BadId)?;
        // SAFETY: `handle` came from dlopen and is never closed; the symbol name is NUL-terminated.
        let entry = unsafe { dlsym(handle, c_symbol.as_ptr()) };
        if entry.is_null() {
            return Err(LoadError::NoSymbol(symbol));
        }
        // SAFETY: by the ABI the symbol is `const struct pparse_plugin_v1 *(*)(void)`.
        let entry: extern "C" fn() -> *const Table = unsafe { std::mem::transmute::<*mut c_void, extern "C" fn() -> *const Table>(entry) };
        let table = entry();
        if table.is_null() {
            return Err(LoadError::NoTable);
        }
        // SAFETY: the ABI says the entry returns a pointer to an immutable table with static
        // storage duration; the library stays loaded for the life of the process, so the
        // reference is valid for 'static. `abi_version` is read first so an unknown layout is
        // refused before any function pointer is used.
        let table: &'static Table = unsafe { &*table };
        if table.abi_version != 1 {
            return Err(LoadError::AbiVersion(table.abi_version));
        }
        let lib = NativeLibrary { table, id: Box::leak(id.into()), version: "", manifest: &[] };
        let (manifest, manifest_id, version, abi) = lib.read_manifest()?;
        if manifest_id != id || abi != 1 {
            return Err(LoadError::ManifestMismatch);
        }
        Ok(NativeLibrary { version: Box::leak(version.into_boxed_str()), manifest: Box::leak(manifest.into_boxed_slice()), ..lib })
    }

    /// The plugin id.
    pub fn id(&self) -> &str {
        self.id
    }

    /// The plugin version from its manifest.
    pub fn version(&self) -> &str {
        self.version
    }

    /// A fresh context, or `None` if the plugin could not make one.
    pub fn new_context(&self) -> Option<NativeContext> {
        let handle = (self.table.new_context)();
        (handle != 0).then_some(NativeContext { table: self.table, handle })
    }

    /// The manifest message the plugin reported, as bytes.
    pub fn manifest_bytes(&self) -> &[u8] {
        self.manifest
    }

    fn read_manifest(&self) -> Result<(Vec<u8>, String, String, u32), LoadError> {
        let ctx = self.new_context().ok_or(LoadError::BadManifest)?;
        let packed = (self.table.manifest)(ctx.handle);
        let bytes = ctx.read_packed(packed).ok_or(LoadError::BadManifest)?;
        let m = Manifest::decode(&bytes, &Limits::DEFAULT).map_err(|_| LoadError::BadManifest)?;
        let (id, version, abi) = (m.id.to_string(), m.version.to_string(), m.abi_version as u32);
        Ok((bytes, id, version, abi))
    }
}

fn last_dl_error() -> String {
    // SAFETY: dlerror returns null or a NUL-terminated string valid until the next dl* call.
    let p = unsafe { dlerror() };
    if p.is_null() {
        return String::from("unknown error");
    }
    // SAFETY: as above; copied out immediately.
    unsafe { CStr::from_ptr(p) }.to_string_lossy().into_owned()
}

/// One context of a native plugin: an arena the plugin owns. Freed on drop.
pub struct NativeContext {
    table: &'static Table,
    handle: u32,
}

impl NativeContext {
    /// Copy a packed `(offset << 32 | length)` result out of the arena.
    fn read_packed(&self, packed: u64) -> Option<Vec<u8>> {
        if packed == 0 {
            return None;
        }
        let (off, len) = ((packed >> 32) as usize, (packed & 0xffff_ffff) as usize);
        if off == 0 || len > (1 << 30) {
            return None;
        }
        // The arena may have moved during the call: read its base again.
        let base = (self.table.arena_base)(self.handle);
        if base.is_null() {
            return None;
        }
        // SAFETY: the ABI says the result lies inside the context's arena, which starts at `base`
        // and stays valid until the next alloc or free_context; we copy before either.
        Some(unsafe { std::slice::from_raw_parts(base.add(off), len) }.to_vec())
    }
}

impl Context for NativeContext {
    fn step(&mut self, input: &[u8]) -> Result<Vec<u8>, Trap> {
        let len = u32::try_from(input.len()).map_err(|_| Trap)?;
        let off = (self.table.alloc)(self.handle, len);
        if off == 0 {
            return Err(Trap);
        }
        // The arena may have moved during alloc: read its base after it.
        let base = (self.table.arena_base)(self.handle);
        if base.is_null() {
            return Err(Trap);
        }
        // SAFETY: `alloc` reserved `len` bytes at `off` in the arena that starts at `base`.
        unsafe { std::ptr::copy_nonoverlapping(input.as_ptr(), base.add(off as usize), input.len()) };
        let packed = (self.table.step)(self.handle, off, len);
        self.read_packed(packed).ok_or(Trap)
    }
}

impl Drop for NativeContext {
    fn drop(&mut self) {
        (self.table.free_context)(self.handle);
    }
}

/// The native plugins of a host, by plugin id. Parsers are named by plugin id.
#[derive(Default)]
pub struct NativePlugins {
    libs: BTreeMap<String, NativeLibrary>,
}

impl NativePlugins {
    pub fn new() -> Self {
        Self::default()
    }

    /// Load a library and register it under `id`.
    pub fn add(&mut self, path: &Path, id: &str) -> Result<&NativeLibrary, LoadError> {
        let lib = NativeLibrary::open(path, id)?;
        Ok(self.libs.entry(id.to_string()).insert_entry(lib).into_mut())
    }
}

impl Plugins for NativePlugins {
    fn version(&self, parser: &str) -> Option<String> {
        self.libs.get(parser).map(|l| l.version().to_string())
    }

    fn context(&mut self, parser: &str) -> Option<Box<dyn Context>> {
        Some(Box::new(self.libs.get(parser)?.new_context()?))
    }
}
