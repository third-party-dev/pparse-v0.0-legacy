//! Plugin discovery from directories (plan 8.6).
//!
//! A directory is scanned for four kinds of file:
//!
//! | file | what it is |
//! |---|---|
//! | `*.so` | a native plugin; its id is read from the `pparse_plugin_v1_<id>` symbol |
//! | `*.wasm` | a WASM plugin (needs the `wasm-wasmi` feature) |
//! | `*.pparse-rpc` | an RPC plugin descriptor: `exec <program>`, `arg <text>` lines, `env KEY=VALUE` lines, `#` comments; a relative program containing `/` is relative to the descriptor |
//! | `*.pparse-bundle` | a schema bundle: a CBOR `schema-bundle` whose files sit next to it |
//!
//! The manifest comes from the plugin itself, and is cached by the SHA-256 of the file (for an
//! RPC descriptor: of the descriptor plus the program file, when the program is a file), so a
//! rescan loads only files that are new or changed. The cache can also live in a directory,
//! shared between runs. Bundles are verified on every scan: their data files must be re-hashed to
//! notice a change. Files that cannot be used are reported with a reason, never silently dropped.

use crate::RpcCommand;
#[cfg(all(target_os = "linux", target_pointer_width = "64"))]
use crate::{NativeLibrary, NativePlugins};
use crate::{RpcPlugins, elf};
use pparse_cbor::{Limits, Value, encode_value};
use pparse_core::{Context, Plugins, Scanner};
use pparse_digest::sha256;
use pparse_msg::{Kind, Manifest, SchemaBundle};
use std::collections::BTreeMap;
use std::path::{Component, Path, PathBuf};
use std::rc::Rc;
use std::time::Duration;

/// How deep directories are searched.
const MAX_DEPTH: usize = 8;

/// Where a discovered plugin runs from.
#[derive(Clone, Debug)]
pub enum PluginSource {
    Native { path: PathBuf },
    Wasm { path: PathBuf },
    Rpc { descriptor: PathBuf, command: RpcCommand },
}

/// A discovered plugin: its manifest (as the plugin reported it) and where it came from.
#[derive(Clone, Debug)]
pub struct PluginInfo {
    pub id: String,
    pub version: String,
    pub kind: Kind,
    /// SHA-256 of the file the manifest is cached under.
    pub hash: [u8; 32],
    pub source: PluginSource,
    manifest: Vec<u8>,
}

impl PluginInfo {
    /// The manifest message bytes.
    pub fn manifest_bytes(&self) -> &[u8] {
        &self.manifest
    }

    pub fn manifest(&self) -> Manifest<'_> {
        Manifest::decode(&self.manifest, &Limits::DEFAULT).expect("validated at discovery")
    }
}

/// Where a profile was declared.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum ProfileSource {
    /// In the plugin's own manifest.
    Manifest,
    /// In the schema bundle with this id.
    Bundle(String),
}

/// A named fixed state of a plugin, usable as a `child` parser.
#[derive(Clone, Debug)]
pub struct ProfileInfo {
    pub name: String,
    pub plugin: String,
    pub source: ProfileSource,
    /// The fixed state as canonical CBOR, when a manifest profile carries it inline.
    pub fixed: Option<Vec<u8>>,
    /// A manifest profile's named bundle file, unresolved.
    pub bundle_file: Option<String>,
    /// A bundle profile's data file: verified against the bundle's digest.
    pub data_file: Option<PathBuf>,
}

/// A schema bundle that was found and verified.
#[derive(Clone, Debug)]
pub struct BundleInfo {
    pub id: String,
    pub plugin: String,
    pub path: PathBuf,
    bytes: Vec<u8>,
}

impl BundleInfo {
    pub fn bundle(&self) -> SchemaBundle<'_> {
        SchemaBundle::decode(&self.bytes, &Limits::DEFAULT).expect("validated at discovery")
    }
}

/// A file discovery could not use, and why.
#[derive(Clone, Debug)]
pub struct Skipped {
    pub path: PathBuf,
    pub reason: String,
}

/// What a scan loaded and what the cache answered.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct DiscoveryStats {
    /// Plugins that were started or loaded to ask for their manifest.
    pub loads: usize,
    /// Manifests answered from the cache by file hash.
    pub cache_hits: usize,
}

/// Everything one scan found.
#[derive(Clone, Debug, Default)]
pub struct Registry {
    plugins: BTreeMap<String, PluginInfo>,
    profiles: BTreeMap<String, ProfileInfo>,
    bundles: Vec<BundleInfo>,
    skipped: Vec<Skipped>,
}

impl Registry {
    pub fn plugin(&self, id: &str) -> Option<&PluginInfo> {
        self.plugins.get(id)
    }

    pub fn plugins(&self) -> impl Iterator<Item = &PluginInfo> {
        self.plugins.values()
    }

    pub fn profile(&self, name: &str) -> Option<&ProfileInfo> {
        self.profiles.get(name)
    }

    pub fn profiles(&self) -> impl Iterator<Item = &ProfileInfo> {
        self.profiles.values()
    }

    pub fn bundles(&self) -> &[BundleInfo] {
        &self.bundles
    }

    pub fn skipped(&self) -> &[Skipped] {
        &self.skipped
    }

    /// The identification table for everything found: each plugin and its manifest profiles, and the
    /// profiles of verified bundles (opened with the bundle file's name as `BundleFile`).
    pub fn scanner(&self) -> Scanner {
        let mut scanner = Scanner::new();
        for p in self.plugins.values() {
            scanner.add_manifest(&p.manifest());
        }
        for b in &self.bundles {
            let bundle = b.bundle();
            for p in &bundle.profiles {
                scanner.add_bundle_profile(bundle.plugin, p.name, p.file, &p.identification);
            }
        }
        scanner
    }

    /// The loaders for everything found, as one `Plugins` for the driver. Plugins that now fail
    /// to load (the file changed since the scan, say) are listed with the reason and left out.
    pub fn plugin_set(&self) -> (PluginSet, Vec<(String, String)>) {
        let mut set = PluginSet::default();
        let mut failed = Vec::new();
        for p in self.plugins.values() {
            match &p.source {
                #[cfg(all(target_os = "linux", target_pointer_width = "64"))]
                PluginSource::Native { path } => {
                    if let Err(e) = set.native.add(path, &p.id) {
                        failed.push((p.id.clone(), e.to_string()));
                    }
                }
                #[cfg(not(all(target_os = "linux", target_pointer_width = "64")))]
                PluginSource::Native { .. } => failed.push((p.id.clone(), "native plugins need 64-bit Linux".to_string())),
                #[cfg(feature = "wasm-wasmi")]
                PluginSource::Wasm { path } => match crate::WasmModule::from_file(path, &p.id) {
                    Ok(m) => set.wasm.add(m),
                    Err(e) => failed.push((p.id.clone(), e.to_string())),
                },
                #[cfg(not(feature = "wasm-wasmi"))]
                PluginSource::Wasm { .. } => failed.push((p.id.clone(), "built without the wasm-wasmi feature".to_string())),
                PluginSource::Rpc { command, .. } => set.rpc.register(&p.id, &p.version, command.clone()),
            }
            set.ids.insert(p.id.clone(), p.source.kind());
        }
        let mut scanner = self.scanner();
        scanner.retain_plugins(|id| !failed.iter().any(|(f, _)| f == id));
        set.scanner = Some(Rc::new(scanner));
        set.files = self.profiles.values().filter_map(|p| Some((p.name.clone(), p.data_file.clone()?))).collect();
        (set, failed)
    }
}

impl PluginSource {
    fn kind(&self) -> Kind {
        match self {
            PluginSource::Native { .. } => Kind::Native,
            PluginSource::Wasm { .. } => Kind::Wasm,
            PluginSource::Rpc { .. } => Kind::Rpc,
        }
    }
}

/// Native, WASM and RPC plugins behind one `Plugins`, by plugin id.
#[derive(Default)]
pub struct PluginSet {
    ids: BTreeMap<String, Kind>,
    #[cfg(all(target_os = "linux", target_pointer_width = "64"))]
    native: NativePlugins,
    #[cfg(feature = "wasm-wasmi")]
    wasm: crate::WasmPlugins,
    rpc: RpcPlugins,
    scanner: Option<Rc<Scanner>>,
    /// The bundle file of each profile that has one.
    files: BTreeMap<String, PathBuf>,
}

impl Plugins for PluginSet {
    fn version(&self, parser: &str) -> Option<String> {
        match self.ids.get(parser)? {
            #[cfg(all(target_os = "linux", target_pointer_width = "64"))]
            Kind::Native => self.native.version(parser),
            #[cfg(feature = "wasm-wasmi")]
            Kind::Wasm => self.wasm.version(parser),
            Kind::Rpc => self.rpc.version(parser),
            _ => None,
        }
    }

    fn context(&mut self, parser: &str) -> Option<Box<dyn Context>> {
        match self.ids.get(parser)? {
            #[cfg(all(target_os = "linux", target_pointer_width = "64"))]
            Kind::Native => self.native.context(parser),
            #[cfg(feature = "wasm-wasmi")]
            Kind::Wasm => self.wasm.context(parser),
            Kind::Rpc => self.rpc.context(parser),
            _ => None,
        }
    }

    fn scanner(&self) -> Option<Rc<Scanner>> {
        self.scanner.clone()
    }

    fn bundle_file(&self, profile: &str) -> Option<Vec<u8>> {
        std::fs::read(self.files.get(profile)?).ok()
    }
}

/// Scans directories for plugins and keeps the manifest cache between scans.
pub struct Discovery {
    roots: Vec<PathBuf>,
    cache_dir: Option<PathBuf>,
    rpc_timeout: Duration,
    cache: BTreeMap<String, Vec<u8>>,
    stats: DiscoveryStats,
}

impl Default for Discovery {
    fn default() -> Self {
        Discovery { roots: Vec::new(), cache_dir: None, rpc_timeout: Duration::from_secs(60), cache: BTreeMap::new(), stats: DiscoveryStats::default() }
    }
}

fn hex(b: &[u8]) -> String {
    b.iter().map(|c| format!("{c:02x}")).collect()
}

impl Discovery {
    pub fn new() -> Self {
        Self::default()
    }

    /// Search this directory (recursively) on every scan.
    pub fn add_directory(&mut self, dir: impl Into<PathBuf>) -> &mut Self {
        self.roots.push(dir.into());
        self
    }

    /// Also keep the manifest cache as files in `dir`, so it survives the process.
    pub fn with_cache_dir(mut self, dir: impl Into<PathBuf>) -> Self {
        self.cache_dir = Some(dir.into());
        self
    }

    /// How long an RPC plugin may take to send its manifest.
    pub fn with_rpc_timeout(mut self, t: Duration) -> Self {
        self.rpc_timeout = t;
        self
    }

    /// What the last scan loaded and what the cache answered.
    pub fn stats(&self) -> DiscoveryStats {
        self.stats
    }

    /// Scan all directories now. Files added since the last scan are found; a file whose bytes
    /// changed has a new hash, so its cache entry is not used.
    pub fn scan(&mut self) -> Registry {
        self.stats = DiscoveryStats::default();
        let mut reg = Registry::default();
        let mut files = Vec::new();
        for root in &self.roots.clone() {
            walk(root, 0, &mut files, &mut reg.skipped);
        }
        files.sort();
        files.dedup();

        let mut bundles = Vec::new();
        for path in files {
            let name = path.file_name().and_then(|n| n.to_str()).unwrap_or("");
            let found = if name.ends_with(".so") {
                self.native(&path)
            } else if name.ends_with(".wasm") {
                self.wasm(&path)
            } else if name.ends_with(".pparse-rpc") {
                self.rpc(&path)
            } else if name.ends_with(".pparse-bundle") {
                bundles.push(path);
                continue;
            } else {
                continue;
            };
            match found {
                Ok(list) => {
                    for info in list {
                        add_plugin(&mut reg, &path, info);
                    }
                }
                Err(reason) => reg.skipped.push(Skipped { path, reason }),
            }
        }
        for path in bundles {
            if let Err(reason) = add_bundle(&mut reg, &path) {
                reg.skipped.push(Skipped { path, reason });
            }
        }
        reg
    }

    /// A manifest from the memory cache, the cache directory, or `load`.
    fn manifest(&mut self, key: &str, id: Option<&str>, load: impl FnOnce() -> Result<Vec<u8>, String>) -> Result<Vec<u8>, String> {
        let acceptable = |bytes: &[u8]| match Manifest::decode(bytes, &Limits::DEFAULT) {
            Ok(m) => id.is_none_or(|i| m.id == i),
            Err(_) => false,
        };
        if let Some(b) = self.cache.get(key) {
            if acceptable(b) {
                self.stats.cache_hits += 1;
                return Ok(b.clone());
            }
        }
        if let Some(dir) = &self.cache_dir {
            if let Ok(b) = std::fs::read(dir.join(format!("{key}.manifest"))) {
                if acceptable(&b) {
                    self.stats.cache_hits += 1;
                    self.cache.insert(key.to_string(), b.clone());
                    return Ok(b);
                }
            }
        }
        self.stats.loads += 1;
        let bytes = load()?;
        if !acceptable(&bytes) {
            return Err("the plugin sent a manifest that does not decode".to_string());
        }
        if let Some(dir) = &self.cache_dir {
            let tmp = dir.join(format!("{key}.tmp{}", std::process::id()));
            if std::fs::create_dir_all(dir).is_ok() && std::fs::write(&tmp, &bytes).is_ok() {
                let _ = std::fs::rename(&tmp, dir.join(format!("{key}.manifest")));
            }
        }
        self.cache.insert(key.to_string(), bytes.clone());
        Ok(bytes)
    }

    #[cfg(all(target_os = "linux", target_pointer_width = "64"))]
    fn native(&mut self, path: &Path) -> Result<Vec<Found>, String> {
        let bytes = std::fs::read(path).map_err(|e| format!("cannot read: {e}"))?;
        let hash = sha256(&bytes);
        let ids = elf::plugin_ids(&bytes).ok_or("not an ELF64 shared object with a dynamic symbol table")?;
        if ids.is_empty() {
            return Err("exports no pparse_plugin_v1_<id> symbol".to_string());
        }
        let mut out = Vec::new();
        for id in ids {
            let key = format!("{}-{id}", hex(&hash));
            let manifest = self.manifest(&key, Some(&id), || {
                let lib = NativeLibrary::open(path, &id).map_err(|e| e.to_string())?;
                Ok(lib.manifest_bytes().to_vec())
            })?;
            out.push(Found { hash, manifest, source: PluginSource::Native { path: path.to_path_buf() } });
        }
        Ok(out)
    }

    #[cfg(not(all(target_os = "linux", target_pointer_width = "64")))]
    fn native(&mut self, _path: &Path) -> Result<Vec<Found>, String> {
        let _ = elf::plugin_ids;
        Err("native plugins need 64-bit Linux".to_string())
    }

    #[cfg(feature = "wasm-wasmi")]
    fn wasm(&mut self, path: &Path) -> Result<Vec<Found>, String> {
        let bytes = std::fs::read(path).map_err(|e| format!("cannot read: {e}"))?;
        let hash = sha256(&bytes);
        let manifest = self.manifest(&hex(&hash), None, || {
            let m = crate::WasmModule::open(&bytes).map_err(|e| e.to_string())?;
            Ok(m.manifest_bytes().to_vec())
        })?;
        Ok(vec![Found { hash, manifest, source: PluginSource::Wasm { path: path.to_path_buf() } }])
    }

    #[cfg(not(feature = "wasm-wasmi"))]
    fn wasm(&mut self, _path: &Path) -> Result<Vec<Found>, String> {
        Err("built without the wasm-wasmi feature".to_string())
    }

    fn rpc(&mut self, path: &Path) -> Result<Vec<Found>, String> {
        let text = std::fs::read(path).map_err(|e| format!("cannot read: {e}"))?;
        let dir = path.parent().unwrap_or(Path::new("."));
        let command = parse_descriptor(std::str::from_utf8(&text).map_err(|_| "descriptor is not UTF-8")?, dir)?;
        // The program's bytes count when it is a file: a new build of the plugin is a new entry.
        let mut keyed = text.clone();
        if let Ok(program) = std::fs::read(&command.program) {
            keyed.extend_from_slice(&program);
        }
        let hash = sha256(&keyed);
        let timeout = self.rpc_timeout;
        let manifest = self.manifest(&hex(&hash), None, || {
            RpcPlugins::new().with_timeout(timeout).read_manifest(&command).map_err(|e| e.to_string())
        })?;
        Ok(vec![Found { hash, manifest, source: PluginSource::Rpc { descriptor: path.to_path_buf(), command } }])
    }
}

struct Found {
    hash: [u8; 32],
    manifest: Vec<u8>,
    source: PluginSource,
}

/// Lines: `exec <program>`, `arg <text>`, `env KEY=VALUE`; `#` starts a comment line.
fn parse_descriptor(text: &str, dir: &Path) -> Result<RpcCommand, String> {
    let mut program: Option<String> = None;
    let (mut args, mut env) = (Vec::new(), Vec::new());
    for (n, line) in text.lines().enumerate() {
        let line = line.trim_end_matches('\r');
        if line.trim().is_empty() || line.trim_start().starts_with('#') {
            continue;
        }
        let (word, rest) = line.split_once(' ').unwrap_or((line, ""));
        match word {
            "exec" if program.is_none() && !rest.is_empty() => {
                // A relative path with a slash is the descriptor's neighbour; a bare name is looked up on PATH.
                let p = if rest.contains('/') && Path::new(rest).is_relative() { dir.join(rest).to_string_lossy().into_owned() } else { rest.to_string() };
                program = Some(p);
            }
            "arg" => args.push(rest.to_string()),
            "env" => {
                let (k, v) = rest.split_once('=').ok_or_else(|| format!("line {}: env needs KEY=VALUE", n + 1))?;
                env.push((k.to_string(), v.to_string()));
            }
            _ => return Err(format!("line {}: expected `exec <program>` (once), `arg <text>` or `env KEY=VALUE`", n + 1)),
        }
    }
    let program = program.ok_or("no `exec` line")?;
    Ok(RpcCommand { program, args, env })
}

fn walk(dir: &Path, depth: usize, out: &mut Vec<PathBuf>, skipped: &mut Vec<Skipped>) {
    let entries = match std::fs::read_dir(dir) {
        Ok(e) => e,
        Err(e) => {
            skipped.push(Skipped { path: dir.to_path_buf(), reason: format!("cannot read directory: {e}") });
            return;
        }
    };
    for entry in entries.flatten() {
        let path = entry.path();
        // Symlinked directories are not followed (no loops); symlinked files are fine.
        match entry.file_type() {
            Ok(t) if t.is_dir() => {
                if depth < MAX_DEPTH {
                    walk(&path, depth + 1, out, skipped);
                }
            }
            Ok(_) => out.push(path),
            Err(_) => {}
        }
    }
}

fn add_plugin(reg: &mut Registry, path: &Path, f: Found) {
    let m = match Manifest::decode(&f.manifest, &Limits::DEFAULT) {
        Ok(m) => m,
        Err(_) => {
            reg.skipped.push(Skipped { path: path.to_path_buf(), reason: "manifest does not decode".to_string() });
            return;
        }
    };
    if let Some(prev) = reg.plugins.get(m.id) {
        let reason = format!("duplicate plugin id {} (already provided by {})", m.id, source_path(&prev.source).display());
        reg.skipped.push(Skipped { path: path.to_path_buf(), reason });
        return;
    }
    let id = m.id.to_string();
    for p in &m.profiles {
        if reg.profiles.contains_key(p.name) {
            let reason = format!("profile {} of plugin {id} is already defined", p.name);
            reg.skipped.push(Skipped { path: path.to_path_buf(), reason });
            continue;
        }
        let fixed = match &p.fixed {
            Value::Null => None,
            v => {
                let mut b = Vec::new();
                encode_value(&mut b, v);
                Some(b)
            }
        };
        reg.profiles.insert(
            p.name.to_string(),
            ProfileInfo {
                name: p.name.to_string(),
                plugin: id.clone(),
                source: ProfileSource::Manifest,
                fixed,
                bundle_file: p.bundle_file.map(str::to_string),
                data_file: None,
            },
        );
    }
    let kind = f.source.kind();
    let info = PluginInfo { id: id.clone(), version: m.version.to_string(), kind, hash: f.hash, source: f.source, manifest: f.manifest.clone() };
    // `kind` is how the file is loaded. A manifest's own `kind` is what the plugin was built as; one
    // crate built both ways reports one value, so the file decides.
    reg.plugins.insert(id, info);
}

fn source_path(s: &PluginSource) -> &Path {
    match s {
        PluginSource::Native { path } | PluginSource::Wasm { path } => path,
        PluginSource::Rpc { descriptor, .. } => descriptor,
    }
}

fn add_bundle(reg: &mut Registry, path: &Path) -> Result<(), String> {
    let bytes = std::fs::read(path).map_err(|e| format!("cannot read: {e}"))?;
    let b = SchemaBundle::decode(&bytes, &Limits::DEFAULT).map_err(|_| "not a valid schema bundle".to_string())?;
    let plugin = reg.plugins.get(b.plugin).ok_or_else(|| format!("bundle for unknown plugin {}", b.plugin))?;
    if plugin.version != b.plugin_version {
        return Err(format!("bundle is for {} version {}, found {}", b.plugin, b.plugin_version, plugin.version));
    }
    let dir = path.parent().unwrap_or(Path::new("."));
    let mut resolved = BTreeMap::new();
    for f in &b.files {
        let rel = Path::new(f.path);
        if rel.is_absolute() || rel.components().any(|c| matches!(c, Component::ParentDir | Component::Prefix(_))) {
            return Err(format!("file path {} leaves the bundle directory", f.path));
        }
        let full = dir.join(rel);
        let data = std::fs::read(&full).map_err(|e| format!("cannot read bundle file {}: {e}", f.path))?;
        if sha256(&data)[..] != *f.digest {
            return Err(format!("bundle file {} does not match its digest", f.path));
        }
        resolved.insert(f.path, full);
    }
    for p in &b.profiles {
        if !resolved.contains_key(p.file) {
            return Err(format!("profile {} names {}, which the bundle does not list", p.name, p.file));
        }
        if reg.profiles.contains_key(p.name) {
            return Err(format!("profile {} is already defined", p.name));
        }
    }
    for p in &b.profiles {
        reg.profiles.insert(
            p.name.to_string(),
            ProfileInfo {
                name: p.name.to_string(),
                plugin: b.plugin.to_string(),
                source: ProfileSource::Bundle(b.id.to_string()),
                fixed: None,
                bundle_file: None,
                data_file: resolved.get(p.file).cloned(),
            },
        );
    }
    reg.bundles.push(BundleInfo { id: b.id.to_string(), plugin: b.plugin.to_string(), path: path.to_path_buf(), bytes: bytes.clone() });
    Ok(())
}
