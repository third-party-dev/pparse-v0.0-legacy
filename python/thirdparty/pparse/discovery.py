"""Plugin discovery from directories (spec/abi-v1.md, "Discovery files"); the Python twin of
``pparse-platform``'s discovery.

A directory is scanned for four kinds of file: ``*.so`` (native; the id is the suffix of its
``pparse_plugin_v1_<id>`` symbol), ``*.wasm``, ``*.pparse-rpc`` (a descriptor: ``exec``, ``arg``, ``env``
lines) and ``*.pparse-bundle`` (a CBOR schema bundle whose data files sit next to it). The manifest comes
from the plugin itself and is cached by the SHA-256 of the file (for an RPC descriptor: of the descriptor
plus the program file), in memory and optionally in a cache directory. Bundles are verified on every
scan. Files that cannot be used are reported with a reason, never silently dropped.
"""

from __future__ import annotations

import hashlib
import os
from dataclasses import dataclass, field
from typing import Callable, Dict, List, Optional, Tuple

from . import cbor, msg
from .driver import Trap
from .loaders import (
    LoadError, NativeLibrary, PluginSet, RpcCommand, RpcContext, WasmModule, elf_symbols,
)
from .scanner import Scanner

MAX_DEPTH = 8


@dataclass
class PluginInfo:
    id: str
    version: str
    kind: str  # how the file is loaded: native, wasm or rpc (the file decides, not the manifest)
    hash: bytes
    path: str  # the library, module or descriptor
    command: Optional[RpcCommand]
    manifest_bytes: bytes

    def manifest(self) -> msg.Manifest:
        return msg.decode_manifest(self.manifest_bytes)


@dataclass
class ProfileInfo:
    name: str
    plugin: str
    source: Tuple[str, Optional[str]]  # ("manifest", None) or ("bundle", bundle id)
    fixed: Optional[bytes] = None  # canonical CBOR of an inline manifest fixed state
    bundle_file: Optional[str] = None  # a manifest profile's named bundle file, unresolved
    data_file: Optional[str] = None  # a bundle profile's verified data file


@dataclass
class BundleInfo:
    id: str
    plugin: str
    path: str
    bytes: bytes

    def bundle(self) -> msg.SchemaBundle:
        return msg.decode_bundle(self.bytes)


@dataclass
class Skipped:
    path: str
    reason: str


@dataclass
class DiscoveryStats:
    loads: int = 0  # plugins started or loaded to ask for their manifest
    cache_hits: int = 0  # manifests answered from the cache by file hash


class Registry:
    """Everything one scan found."""

    def __init__(self):
        self._plugins: Dict[str, PluginInfo] = {}
        self._profiles: Dict[str, ProfileInfo] = {}
        self.bundles: List[BundleInfo] = []
        self.skipped: List[Skipped] = []

    def plugin(self, id: str) -> Optional[PluginInfo]:
        return self._plugins.get(id)

    def plugins(self) -> List[PluginInfo]:
        return [self._plugins[k] for k in sorted(self._plugins)]

    def profile(self, name: str) -> Optional[ProfileInfo]:
        return self._profiles.get(name)

    def profiles(self) -> List[ProfileInfo]:
        return [self._profiles[k] for k in sorted(self._profiles)]

    def scanner(self) -> Scanner:
        """The identification table for everything found: each plugin and its manifest profiles, and the
        profiles of verified bundles (opened with the bundle file's name as a bundle file)."""
        s = Scanner()
        for p in self.plugins():
            s.add_manifest(p.manifest())
        for b in self.bundles:
            bundle = b.bundle()
            for p in bundle.profiles:
                s.add_bundle_profile(bundle.plugin, p.name, p.file, p.identification)
        return s

    def plugin_set(self, rpc_timeout: float = 60.0) -> Tuple[PluginSet, List[Tuple[str, str]]]:
        """The loaders for everything found, as one ``Plugins`` for the driver. Plugins that now fail to
        load (the file changed since the scan, say) are listed with the reason and left out."""
        ps, failed = PluginSet(), []
        for p in self.plugins():
            try:
                if p.kind == "native":
                    ps.add_native(p.path, p.id)
                elif p.kind == "wasm":
                    ps.add_wasm(p.path)
                else:
                    command = p.command
                    ps.register(p.id, p.version, lambda c=command: RpcContext(c, rpc_timeout))
            except LoadError as e:
                failed.append((p.id, str(e)))
        ps.use_scanner(self.scanner())
        ps.files = {p.name: p.data_file for p in self.profiles() if p.data_file}
        return ps, failed


class Discovery:
    """Scans directories for plugins and keeps the manifest cache between scans."""

    def __init__(self, cache_dir: Optional[str] = None, rpc_timeout: float = 60.0):
        self.roots: List[str] = []
        self.cache_dir = cache_dir
        self.rpc_timeout = rpc_timeout
        self._cache: Dict[str, bytes] = {}
        self.stats = DiscoveryStats()

    def add_directory(self, path: str) -> "Discovery":
        """Search this directory (recursively) on every scan."""
        self.roots.append(path)
        return self

    def scan(self) -> Registry:
        """Scan all directories now. Files added since the last scan are found; a file whose bytes changed
        has a new hash, so its cache entry is not used."""
        self.stats = DiscoveryStats()
        reg = Registry()
        files: List[str] = []
        for root in self.roots:
            _walk(root, 0, files, reg.skipped)
        bundles = []
        for path in sorted(set(files)):
            name = os.path.basename(path)
            if name.endswith(".so"):
                finder = self._native
            elif name.endswith(".wasm"):
                finder = self._wasm
            elif name.endswith(".pparse-rpc"):
                finder = self._rpc
            elif name.endswith(".pparse-bundle"):
                bundles.append(path)
                continue
            else:
                continue
            try:
                found = finder(path)
            except _Unusable as e:
                reg.skipped.append(Skipped(path, str(e)))
                continue
            for f in found:
                _add_plugin(reg, path, f)
        for path in bundles:
            try:
                _add_bundle(reg, path)
            except _Unusable as e:
                reg.skipped.append(Skipped(path, str(e)))
        return reg

    # ---------- manifests ----------

    def _manifest(self, key: str, plugin_id: Optional[str], load: Callable[[], bytes]) -> bytes:
        def acceptable(b: bytes) -> bool:
            try:
                m = msg.decode_manifest(b)
            except cbor.CborError:
                return False
            return plugin_id is None or m.id == plugin_id

        b = self._cache.get(key)
        if b is not None and acceptable(b):
            self.stats.cache_hits += 1
            return b
        if self.cache_dir:
            try:
                with open(os.path.join(self.cache_dir, key + ".manifest"), "rb") as f:
                    b = f.read()
            except OSError:
                b = None
            if b is not None and acceptable(b):
                self.stats.cache_hits += 1
                self._cache[key] = b
                return b
        self.stats.loads += 1
        try:
            b = load()
        except (LoadError, Trap) as e:
            raise _Unusable(str(e) or "the plugin could not be loaded") from None
        if not acceptable(b):
            raise _Unusable("the plugin sent a manifest that does not decode")
        if self.cache_dir:
            try:
                os.makedirs(self.cache_dir, exist_ok=True)
                tmp = os.path.join(self.cache_dir, "%s.tmp%d" % (key, os.getpid()))
                with open(tmp, "wb") as f:
                    f.write(b)
                os.replace(tmp, os.path.join(self.cache_dir, key + ".manifest"))
            except OSError:
                pass
        self._cache[key] = b
        return b

    def _native(self, path: str) -> list:
        data = _read(path)
        h = hashlib.sha256(data).digest()
        try:
            ids = [s[len("pparse_plugin_v1_"):] for s in elf_symbols(path)]
        except LoadError as e:
            msg_ = str(e)
            raise _Unusable("not an ELF64 shared object with a dynamic symbol table" if msg_.startswith("not a") else msg_) from None
        if not ids:
            raise _Unusable("exports no pparse_plugin_v1_<id> symbol")
        out = []
        for pid in ids:
            manifest = self._manifest("%s-%s" % (h.hex(), pid), pid, lambda pid=pid: NativeLibrary(path, pid).manifest_bytes)
            out.append(_Found(h, manifest, "native", path, None))
        return out

    def _wasm(self, path: str) -> list:
        data = _read(path)
        h = hashlib.sha256(data).digest()
        manifest = self._manifest(h.hex(), None, lambda: WasmModule(data=data).manifest_bytes)
        return [_Found(h, manifest, "wasm", path, None)]

    def _rpc(self, path: str) -> list:
        text = _read(path)
        command = _parse_descriptor(text, os.path.dirname(path) or ".")
        # The program's bytes count when it is a file: a new build of the plugin is a new entry.
        keyed = text
        try:
            with open(command.program, "rb") as f:
                keyed += f.read()
        except OSError:
            pass
        h = hashlib.sha256(keyed).digest()

        def load():
            ctx = RpcContext(command, self.rpc_timeout)
            try:
                return ctx.manifest()
            finally:
                ctx.close()

        manifest = self._manifest(h.hex(), None, load)
        return [_Found(h, manifest, "rpc", path, command)]


class _Unusable(Exception):
    pass


@dataclass
class _Found:
    hash: bytes
    manifest: bytes
    kind: str
    path: str
    command: Optional[RpcCommand]


def _read(path: str) -> bytes:
    try:
        with open(path, "rb") as f:
            return f.read()
    except OSError as e:
        raise _Unusable("cannot read: %s" % e.strerror) from None


def _parse_descriptor(raw: bytes, directory: str) -> RpcCommand:
    """Lines: ``exec <program>`` (once), ``arg <text>``, ``env KEY=VALUE``; ``#`` starts a comment line."""
    try:
        text = raw.decode("utf-8")
    except UnicodeDecodeError:
        raise _Unusable("descriptor is not UTF-8") from None
    program, args, env = None, [], {}
    for n, line in enumerate(text.split("\n"), 1):
        line = line.rstrip("\r")
        if line.strip() == "" or line.lstrip().startswith("#"):
            continue
        word, _, rest = line.partition(" ")
        if word == "exec" and program is None and rest:
            # A relative path with a slash is the descriptor's neighbour; a bare name is looked up on PATH.
            program = os.path.join(directory, rest) if "/" in rest and not os.path.isabs(rest) else rest
        elif word == "arg":
            args.append(rest)
        elif word == "env":
            k, eq, v = rest.partition("=")
            if not eq:
                raise _Unusable("line %d: env needs KEY=VALUE" % n)
            env[k] = v
        else:
            raise _Unusable("line %d: expected `exec <program>` (once), `arg <text>` or `env KEY=VALUE`" % n)
    if program is None:
        raise _Unusable("no `exec` line")
    return RpcCommand(program, args, env)


def _walk(directory: str, depth: int, out: List[str], skipped: List[Skipped]) -> None:
    try:
        entries = list(os.scandir(directory))
    except OSError as e:
        skipped.append(Skipped(directory, "cannot read directory: %s" % e.strerror))
        return
    for e in entries:
        # Symlinked directories are not followed (no loops); symlinked files are fine.
        if e.is_dir(follow_symlinks=False):
            if depth < MAX_DEPTH:
                _walk(e.path, depth + 1, out, skipped)
        elif e.is_file() or e.is_symlink():
            out.append(e.path)


def _add_plugin(reg: Registry, path: str, f: _Found) -> None:
    try:
        m = msg.decode_manifest(f.manifest)
    except cbor.CborError:
        reg.skipped.append(Skipped(path, "manifest does not decode"))
        return
    prev = reg._plugins.get(m.id)
    if prev is not None:
        reg.skipped.append(Skipped(path, "duplicate plugin id %s (already provided by %s)" % (m.id, prev.path)))
        return
    for p in m.profiles:
        if p.name in reg._profiles:
            reg.skipped.append(Skipped(path, "profile %s of plugin %s is already defined" % (p.name, m.id)))
            continue
        fixed = None if p.fixed is None else cbor.encode(p.fixed)
        reg._profiles[p.name] = ProfileInfo(p.name, m.id, ("manifest", None), fixed, p.bundle_file, None)
    # `kind` is how the file is loaded: one crate built both ways reports one manifest kind.
    reg._plugins[m.id] = PluginInfo(m.id, m.version, f.kind, f.hash, f.path, f.command, f.manifest)


def _add_bundle(reg: Registry, path: str) -> None:
    data = _read(path)
    try:
        b = msg.decode_bundle(data)
    except cbor.CborError:
        raise _Unusable("not a valid schema bundle") from None
    plugin = reg._plugins.get(b.plugin)
    if plugin is None:
        raise _Unusable("bundle for unknown plugin %s" % b.plugin)
    if plugin.version != b.plugin_version:
        raise _Unusable("bundle is for %s version %s, found %s" % (b.plugin, b.plugin_version, plugin.version))
    directory = os.path.dirname(path) or "."
    resolved: Dict[str, str] = {}
    for f in b.files:
        parts = f.path.replace("\\", "/").split("/")
        if os.path.isabs(f.path) or ".." in parts or f.path.startswith("/"):
            raise _Unusable("file path %s leaves the bundle directory" % f.path)
        full = os.path.join(directory, f.path)
        try:
            with open(full, "rb") as fh:
                content = fh.read()
        except OSError as e:
            raise _Unusable("cannot read bundle file %s: %s" % (f.path, e.strerror)) from None
        if hashlib.sha256(content).digest() != f.digest:
            raise _Unusable("bundle file %s does not match its digest" % f.path)
        resolved[f.path] = full
    for p in b.profiles:
        if p.file not in resolved:
            raise _Unusable("profile %s names %s, which the bundle does not list" % (p.name, p.file))
        if p.name in reg._profiles:
            raise _Unusable("profile %s is already defined" % p.name)
    for p in b.profiles:
        reg._profiles[p.name] = ProfileInfo(p.name, b.plugin, ("bundle", b.id), None, None, resolved[p.file])
    reg.bundles.append(BundleInfo(b.id, b.plugin, path, data))
