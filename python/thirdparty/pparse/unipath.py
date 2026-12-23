"""Unipaths: the paths a user writes to say which object they mean (spec/unipath.md), the twin of
``pparse-core``'s ``unipath.rs`` and ``driver/resolve.rs``.

A unipath is a chain of URLs, each one a dereference of what the one before it gave::

    file:///data/weights.tar.gz#dat+gzip:/#ns+tar:/model.safetensors#ns+safetensors:/layer1.weight

``Resolver`` follows it over a driver and loads only what the chain goes through. Nodes do not know their
unipaths: nothing here is kept in the store.
"""

from __future__ import annotations

import hashlib
import zlib
from dataclasses import dataclass, replace
from typing import Callable, Dict, List, Optional, Tuple, Union

from . import cbor
from .cbor import NodeRef, Span
from .driver import DriverError
from .store import fixed_digest

#: How many references to other files one path may go through.
MAX_REFS = 8
#: How much is read at a time to check or copy an object's bytes.
CHUNK = 1 << 20
_U64 = (1 << 64) - 1


class UnipathError(Exception):
    """The path is not well formed, or does not lead to anything. ``part`` is the URL it failed at."""

    def __init__(self, part: str, message: str):
        super().__init__("%s: %s" % (part, message) if part else message)
        self.part, self.message = part, message


@dataclass(frozen=True)
class Part:
    """One URL of a chain. ``type`` is "file", "dat" or "ns"; ``driver`` is empty for a file and a bare ``dat``."""

    type: str
    driver: str
    name: bytes
    native: tuple = ()  # ((key, value), ...) as written
    filters: tuple = ()  # the id., is., hint. and cred. keys
    text: str = ""

    def ids(self) -> List[Tuple[str, str]]:
        return [(k[3:], v) for k, v in self.filters if k.startswith("id.")]

    def id(self, key: str) -> Optional[str]:
        return next((v for k, v in self.ids() if k == key), None)


@dataclass(frozen=True)
class Reference:
    """Made for a reference to another file: open what is there with the parser that identifies it, and
    select ``name`` in it."""

    name: bytes
    text: str


def _unquote(s: str, part: str) -> bytes:
    raw, out, i = s.encode("utf-8", "surrogateescape"), bytearray(), 0
    while i < len(raw):
        if raw[i] == 0x25:
            pair = raw[i + 1 : i + 3]
            if len(pair) != 2 or any(c not in b"0123456789abcdefABCDEF" for c in pair):
                raise UnipathError(part, "a % needs two hex digits after it")
            out.append(int(pair, 16))
            i += 3
        else:
            out.append(raw[i])
            i += 1
    return bytes(out)


def _text(s: str, part: str) -> str:
    try:
        return _unquote(s, part).decode("utf-8")
    except UnicodeDecodeError:
        raise UnipathError(part, "a query is UTF-8 text") from None


def parse_part(text: str) -> Part:
    scheme, colon, rest = text.partition(":")
    if not colon:
        raise UnipathError(text, "not a URL: it has no scheme")
    path, mark, query = rest.partition("?")
    native, filters = [], []
    for item in query.split("&") if mark and query else []:
        key, _, value = item.partition("=")
        key, value = _text(key, text), _text(value, text)
        if key.startswith(("id.", "is.", "hint.", "cred.")):
            filters.append((key, value))
        else:
            native.append((key[1:] if key.startswith("~") else key, value))
    kind, plus, driver = scheme.partition("+")
    if scheme == "file":
        for host in ("//localhost/", "///"):
            if path.startswith(host):
                path = path[len(host) - 1 :]
                break
        if not path.startswith("/") or path.startswith("//"):
            raise UnipathError(text, "a file URL holds an absolute path: file:///dir/name")
        if native:
            raise UnipathError(text, "a file URL has no key %s" % native[0][0])
        return Part("file", "", _unquote(path, text), (), tuple(filters), text)
    if scheme == "dat":
        kind, driver = "dat", ""
    elif not plus or kind not in ("dat", "ns") or not driver:
        raise UnipathError(text, "pparse opens file:, dat+CODEC: and ns+FORMAT: parts, not %s:" % scheme)
    if path and not path.startswith("/"):
        raise UnipathError(text, "the path of a part begins with /")
    name = _unquote(path[1:], text)
    if kind == "dat" and name:
        raise UnipathError(text, "a dat part has no name: its path is /")
    if native and (kind, driver) != ("dat", "slice"):
        raise UnipathError(text, "%s+%s has no key %s" % (kind, driver, native[0][0]) if driver else "dat has no key %s" % native[0][0])
    return Part(kind, driver, name, tuple(native), tuple(filters), text)


def parse(chain: Union[str, List[str], Tuple[str, ...]]) -> List[Part]:
    """The parts of a unipath, given as one string or as a list of URLs. A first part without a scheme is a
    path as the file system spells it."""
    texts = [t for c in ([chain] if isinstance(chain, str) else chain) for t in c.split("#")]
    if texts and not _has_scheme(texts[0]):
        parts = [Part("file", "", texts[0].encode("utf-8", "surrogateescape"), (), (), texts[0])]
    else:
        parts = [parse_part(texts[0])] if texts else []
    if not parts or parts[0].type != "file" or not parts[0].name:
        raise UnipathError(texts[0] if texts else "", "a unipath starts at a file")
    parts += [parse_part(t) for t in texts[1:]]
    for p in parts[1:]:
        if p.type == "file":
            raise UnipathError(p.text, "a file can only be the first part")
    return parts


def _has_scheme(s: str) -> bool:
    head, colon, _ = s.partition(":")
    return bool(colon) and head[:1].isascii() and head[:1].isalpha() and all(c.isascii() and (c.isalnum() or c in "+.-") for c in head)


def _decimal(s: Optional[str]) -> Optional[int]:
    if not s or not s.isascii() or not s.isdigit() or (len(s) > 1 and s[0] == "0") or int(s) > _U64:
        return None
    return int(s)


def _field(value, key: str):
    if isinstance(value, cbor.PairMap):
        return next((v for k, v in value.pairs if k == key), None)
    return None


def _spelled(v) -> Optional[bytes]:
    """How a path writes a value: names, keys and what ``id.*`` compares with."""
    if v is True or v is False:
        return b"true" if v else b"false"
    if isinstance(v, int):
        return b"%d" % v
    if isinstance(v, str):
        return v.encode("utf-8")
    if isinstance(v, cbor.EncodedText):
        return bytes(v.raw)
    return None


def _shown(name: bytes) -> str:
    return '"%s"' % name.decode("utf-8", "replace")


@dataclass
class At:
    """Where a path has led: a node, or a range of a source that nothing has opened."""

    node: Optional[NodeRef]
    span: Optional[Span]
    name: str


class Resolver:
    """Follows unipaths over one driver, whose policy must be a ``ScanPolicy``. ``open_file`` adds a file to
    the driver's store and sources and returns the source id and length; it is called once per path."""

    def __init__(self, driver, open_file: Callable[[str], Tuple[int, int]]):
        self.driver, self.store, self._open_file = driver, driver.store, open_file
        self._files: Dict[str, Span] = {}
        #: the ``is.*`` keys of the last path that pparse has no way to check
        self.unchecked: List[str] = []

    # ---------- what a caller asks for ----------

    def resolve(self, *chain) -> At:
        """Follow the chain. Nothing but what it goes through is loaded."""
        parts: list = parse(list(chain))
        self.unchecked = []
        policy = self.driver.policy
        depth, policy.depth = policy.depth, 0
        try:
            refs = 0
            while True:
                at = self._follow(parts)
                if isinstance(at, At):
                    return at
                refs += 1
                if refs > MAX_REFS:
                    raise UnipathError(parts[-1].text, "it leads through more than %d references to other files" % MAX_REFS)
                parts = at
        finally:
            policy.depth = depth

    def node(self, *chain) -> NodeRef:
        """The node a chain leads to. One that ends at bytes (a file, a slice) gives the root of what they
        are identified as."""
        at = self.resolve(*chain)
        if at.node is not None:
            return at.node
        policy = self.driver.policy
        depth, policy.depth = policy.depth, 0
        try:
            return self._open_identified(at, parse(list(chain))[-1].text)
        finally:
            policy.depth = depth

    def get(self, *chain):
        """A handle on the object a chain leads to: it loads the rest on access."""
        return self.driver.handle(self.node(*chain))

    def data(self, at: At) -> Span:
        """The bytes of the object: decoded for an archive's entry, the elements for a tensor."""
        return self._data(at, "")[1]

    def pieces(self, span: Span):
        """The bytes of a range, a piece at a time; it ends early where the source does."""
        done = 0
        while done < span.length:
            b = self.driver.read_range(Span(span.source, span.offset + done, min(CHUNK, span.length - done)))
            if not b:
                return
            yield b
            done += len(b)

    # ---------- the walk ----------

    def _follow(self, parts: list):
        """Where the parts lead, or the parts to follow instead when they reach a reference."""
        at = None
        for i, p in enumerate(parts):
            if isinstance(p, Reference):
                root, name, ids = self._open_identified(at, p.text), p.name, []
                at = self._select(root, name, ids, p.text, at, parts[:i])
            elif p.type == "file":
                at = self._file(p)
            elif p.type == "dat" and p.driver in ("", "slice"):
                self._no_ids(p)
                if p.driver:
                    at = At(None, self._slice(p, self._data(at, p.text)[1]), at.name)
            elif p.driver == "pparse":
                at = self._indexes(p, at)
            else:
                root = self._open(at, self._entry(p), p.text)
                if p.type == "dat":
                    at = self._decoded(root, p, at)
                elif p.name:
                    at = self._select(root, p.name, p.ids(), p.text, at, parts[:i])
                else:
                    self._no_ids(p)
                    at = At(root, None, at.name)
            if isinstance(at, list):
                return at + parts[i + 1 :]
            if isinstance(p, Part):
                self._check(p, at)
        return at

    def _no_ids(self, p: Part) -> None:
        for k, _ in p.ids():
            raise UnipathError(p.text, "id.%s has nothing to choose here" % k)

    def _file(self, p: Part) -> At:
        self._no_ids(p)
        path = p.name.decode("utf-8", "surrogateescape")
        if path not in self._files:
            try:
                sid, length = self._open_file(path)
            except OSError as e:
                raise UnipathError(p.text, e.strerror or str(e)) from None
            self._files[path] = Span(sid, 0, length)
        return At(None, self._files[path], path.rsplit("/", 1)[-1])

    @staticmethod
    def _slice(p: Part, span: Span) -> Span:
        keys = dict(p.native)
        offset, length = _decimal(keys.get("offset")), _decimal(keys.get("length"))
        if len(p.native) != 2 or offset is None or length is None:
            raise UnipathError(p.text, "a slice has one offset and one length, both decimal")
        if offset > span.length or length > span.length - offset:
            raise UnipathError(p.text, "the slice reaches past the end: there are %d bytes" % span.length)
        return Span(span.source, span.offset + offset, length)

    def _entry(self, p: Part):
        table = self.driver._table()
        e = table.driver(p.type, p.driver) if table is not None else None
        if e is None:
            raise UnipathError(p.text, "no plugin provides %s+%s" % (p.type, p.driver))
        return e

    def _settle(self, n: NodeRef) -> None:
        """Run the node, if it has not: its children are there after it."""
        if self.store.thunk(n) is not None and self.driver.run_state(n) == "idle":
            self.driver.load(n)

    def _data(self, at: At, part: str) -> Tuple[Optional[NodeRef], Span]:
        """The bytes an object stands for, with the ``data`` node that holds them if there is one."""
        if at.node is None:
            return None, at.span
        n = self.driver._value_node(at.node) or at.node
        self._settle(n)
        if self.store.kind_of(n) != "data":
            for c in self.store.children(n):
                if self.store.kind_of(c) == "data":
                    self._settle(c)
                    n = c
                    break
        span = self.store.node(n).span
        if span is None:
            raise UnipathError(part, "it has no bytes of its own")
        return n, span

    def _opened(self, at: At, part: str, plugin: Optional[str], digest: Optional[bytes]) -> Tuple[Optional[NodeRef], Span]:
        """The node that already holds the object's bytes opened with a parser (any, for None)."""
        data, span = self._data(at, part)
        around = list(self.store.roots())
        if data is not None:
            around = self.store.children(data) + (self.store.children(at.node) if at.node != data else []) + around
        for c in around:
            t = self.store.thunk(c)
            # The range it was opened with: a parser may have set the node's own span to less.
            if t is None or self.store.kind_of(c) == "data" or t.span != span:
                continue
            if plugin is None or (t.parser.id == plugin and t.parser.fixed == digest):
                return c, span
        return None, span

    def _open(self, at: At, entry, part: str) -> NodeRef:
        """The object's bytes read as one format: what the tree has of it, or else a new root."""
        raw = self.driver._profile_fixed(entry.plugin, entry.name)
        if raw is None:
            raise UnipathError(part, "the schema bundle of %s is not there" % entry.name)
        fixed = cbor.decode(raw)
        found, span = self._opened(at, part, entry.plugin, fixed_digest(fixed))
        try:
            if found is None:
                found = self.driver.add_root(entry.plugin, fixed, None, span)
            self._settle(found)
        except DriverError:
            raise UnipathError(part, "it cannot be loaded") from None
        return found

    def _open_identified(self, at: At, part: str) -> NodeRef:
        found, span = self._opened(at, part, None, None)
        if found is not None:
            self._settle(found)
            return found
        kinds = self.driver.identify(at.name, span)
        if len(kinds) != 1:
            names = ", ".join(profile or plugin for plugin, profile in kinds)
            raise UnipathError(part, "several parsers fit it (%s): name one with an ns+ part" % names if kinds else "no plugin identifies it")
        plugin, profile = kinds[0]
        return self._open(at, self.driver._entry(plugin, profile or plugin), part)

    def _problem(self, n: NodeRef) -> str:
        """What went wrong while reading a format, to add to a message."""
        errs = self.store.errors(n)
        return " (reading it failed: %s)" % errs[0][1].message if errs else ""

    def _fits(self, n: NodeRef, ids, base: list, companions) -> bool:
        value = self.store.node(n).value
        for key, want in ids:
            have = _spelled(_field(value, key))
            if have is None:
                return False
            if have != want.encode("utf-8") and not (key in companions and self._same_file(base, have, want)):
                return False
        return True

    @staticmethod
    def _same_file(base: list, name: bytes, url: str) -> bool:
        """Is an absolute reference the file that the relative one means?"""
        try:
            there = parse_part(url)
        except UnipathError:
            return False
        beside = _beside(base, name)
        return there.type == "file" and len(beside) == 1 and beside[0].name == there.name

    def _decoded(self, root: NodeRef, p: Part, at: At) -> At:
        """The bytes a codec gives: those of its only stream, or of the one ``id.*`` chooses."""
        streams = [c for c in self.store.children(root) if self._fits(c, p.ids(), [], ())]
        if len(streams) != 1:
            if streams:
                raise UnipathError(p.text, "it holds %d streams: choose one with id.index" % len(streams))
            raise UnipathError(p.text, "there is no such stream" + self._problem(root))
        data, span = self._data(At(streams[0], None, ""), p.text)
        if self.store.kind_of(data) != "data":
            raise UnipathError(p.text, "the stream could not be decoded" + self._problem(streams[0]))
        return At(data, None, at.name)

    def _select(self, root: NodeRef, name: bytes, ids, part: str, at: At, before: list):
        """The object called ``name`` in a format, or the parts to follow if it is a reference."""
        entry = self.driver._table().entry(self.store.node(root).parser.id)
        companions = entry.companions if entry is not None else ()
        ordinal = next((v for k, v in ids if k == "occurrence"), "last")
        ids = [(k, v) for k, v in ids if k != "occurrence"]
        top = root
        while True:
            self._settle(top)
            children = self.store.children(top)
            named = self._named(children, name)
            if not named:  # a list beside the named things: an archive's entries in a format built on it
                for c in children:
                    if self.store.kind_of(c) == "array":
                        named += self._named(self.store.children(c), name)
            if named:
                found = [c for c in named if self._fits(c, ids, _place(before), companions)]
                if not found:
                    raise UnipathError(part, "none of the %d named %s fits the id. keys" % (len(named), _shown(name)))
                nth = len(found) if ordinal == "last" else _decimal(ordinal)
                if nth is None or not 1 <= nth <= len(found):
                    raise UnipathError(part, 'id.occurrence is "last" or a number from 1 to %d here' % len(found))
                return self._reached(found[nth - 1], name, companions, part, before)
            if self.driver._role(top) in ("object", "array"):
                node = self._pointer(top, name)
                if node is not None:
                    if ids or ordinal != "last":
                        raise UnipathError(part, "id.%s has nothing to choose here" % (ids[0][0] if ids else "occurrence"))
                    return At(node, None, name.rsplit(b"/", 1)[-1].decode("utf-8", "replace"))
                break
            # A format whose objects have no names goes on in the one part that holds something: a document's
            # root, an archive's list of entries, the value of a pickle beside its opcodes.
            if any(_field(self.store.node(c).value, "name") is not None for c in children):
                break
            inner = [c for c in children if self.store.thunk(c) is not None or self.store.child_count(c)]
            if len(inner) != 1 or self.store.kind_of(inner[0]) == "data":
                break
            top = inner[0]
        raise UnipathError(part, "nothing is named %s%s" % (_shown(name), self._problem(root)))

    def _named(self, nodes, name: bytes) -> list:
        return [c for c in nodes if _spelled(_field(self.store.node(c).value, "name")) == name]

    def _reached(self, n: NodeRef, name: bytes, companions, part: str, before: list):
        value = self.store.node(n).value
        for key in companions:
            file = _field(value, key)
            if isinstance(file, str):
                raw = file.encode("utf-8")
                # A file names its companions: it must not lead out of its own directory.
                if not raw or raw.startswith(b"/") or b".." in raw.replace(b"\\", b"/").split(b"/") or b"\0" in raw:
                    raise UnipathError(part, "it refers to %s, which is not a file beside this one" % _shown(raw))
                return _beside(_place(before), raw) + [Reference(name, part)]
        return At(n, None, name.rsplit(b"/", 1)[-1].decode("utf-8", "replace"))

    def _pointer(self, top: NodeRef, name: bytes) -> Optional[NodeRef]:
        """Walk keys and positions, separated by ``/`` as in a JSON pointer (``~1`` is a ``/`` in a key and
        ``~0`` a ``~``)."""
        cur = top
        for step in name.split(b"/"):
            step = step.replace(b"~1", b"/").replace(b"~0", b"~")
            cur = self.driver._value_node(cur)
            if cur is None:
                return None
            self._settle(cur)
            while self.driver._role(cur) == "leaf":  # what was parsed from a value goes on inside it
                kids = self.store.children(cur)
                if len(kids) != 1:
                    return None
                cur = kids[0]
                self._settle(cur)
            number = _decimal(step.decode("ascii", "replace"))
            if self.driver._role(cur) == "array":
                cur = self.store.child_at(cur, number) if number is not None else None
            else:
                view = self.driver._view(cur)
                try:
                    hit = view.get(cbor.encode(step.decode("utf-8")))
                except UnicodeDecodeError:
                    hit = None
                if hit is None and number is not None:
                    hit = view.get(cbor.encode(number))
                cur = hit[1] if hit is not None else None
            if cur is None:
                return None
        return cur

    def _indexes(self, p: Part, at: At) -> At:
        """``ns+pparse:/I0/I1``: positions in the tree of a parser."""
        plugin, version, fixed = p.id("parser"), p.id("pversion"), p.id("fixed")
        if not plugin or not version or any(k not in ("parser", "pversion", "fixed") for k, _ in p.ids()):
            raise UnipathError(p.text, "ns+pparse takes id.parser, id.pversion and perhaps id.fixed")
        if self.driver.plugins.version(plugin) != version:
            raise UnipathError(p.text, "there is no plugin %s of version %s" % (plugin, version))
        for e in self.driver._table().entries:
            raw = self.driver._profile_fixed(plugin, e.name) if e.plugin == plugin else None
            if raw is not None and (hashlib.sha256(raw).hexdigest() == fixed if fixed else raw == cbor.encode(None)):
                node = self._open(at, e, p.text)
                break
        else:
            raise UnipathError(p.text, "no profile of %s has this fixed state" % plugin)
        for step in p.name.split(b"/") if p.name else []:
            index = _decimal(step.decode("ascii", "replace"))
            if index is None:
                raise UnipathError(p.text, "the path of ns+pparse is child positions")
            self._settle(node)
            child = self.store.child_at(node, index)
            if child is None:
                raise UnipathError(p.text, "there is no child %d%s" % (index, self._problem(node)))
            node = child
        return At(node, None, at.name)

    # ---------- is.* ----------

    def _check(self, p: Part, at: At) -> None:
        for key, want in p.filters:
            if key == "is.size":
                have = self._data(at, p.text)[1].length
                if _decimal(want) != have:
                    raise UnipathError(p.text, "is.size is %s, but it has %d bytes" % (want, have))
            elif key == "is.hash":
                for one in want.split(","):
                    self._check_hash(p, at, one)
            elif key.startswith("is.") and key not in self.unchecked:
                self.unchecked.append(key)

    def _check_hash(self, p: Part, at: At, one: str) -> None:
        fields = one.split(":")
        algo, length, offset, want = fields if len(fields) == 4 else (fields[0], "", "", fields[1]) if len(fields) == 2 else ("", "", "", "")
        if not algo or (length and _decimal(length) is None) or (offset and _decimal(offset) is None):
            raise UnipathError(p.text, "is.hash is algorithm:length:offset:value")
        if algo not in ("sha256", "crc32"):
            if "is.hash=" + algo not in self.unchecked:
                self.unchecked.append("is.hash=" + algo)
            return
        span = self._data(at, p.text)[1]
        start = _decimal(offset) if offset else 0
        size = _decimal(length) if length else max(span.length - start, 0)
        if start + size > span.length:
            raise UnipathError(p.text, "is.hash covers more than the %d bytes there are" % span.length)
        sha, crc, got = hashlib.sha256(), 0, 0
        for b in self.pieces(Span(span.source, span.offset + start, size)):
            got += len(b)
            if algo == "sha256":
                sha.update(b)
            else:
                crc = zlib.crc32(b, crc)
        have = sha.hexdigest() if algo == "sha256" else "%08x" % crc
        if got != size or have != want:
            raise UnipathError(p.text, "is.hash does not match: the %s is %s" % (algo, have))


def _place(before: list) -> list:
    """The parts up to the last one that names something among others: a file, or an entry of an archive."""
    for i in range(len(before) - 1, -1, -1):
        p = before[i]
        if isinstance(p, Part) and (p.type == "file" or (p.type == "ns" and p.driver != "pparse" and p.name)):
            return before[: i + 1]
    return []


def _beside(place: list, file: bytes) -> list:
    """The place of a file named relative to the one at ``place``."""
    if not place:
        return []
    last = place[-1]
    head, slash, _ = last.name.rpartition(b"/")
    return place[:-1] + [replace(last, name=head + slash + file, filters=())]
