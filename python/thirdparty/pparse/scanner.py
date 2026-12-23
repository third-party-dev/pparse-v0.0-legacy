"""The scanner skeleton: identify a source from plugin manifests and open it (spec/identification.md);
the Python twin of ``pparse-core``'s scanner, with the same results on the shared cases.

Identification is data, not code: each plugin (and each profile) declares extensions, magic signatures
with offsets, a rank and the names it supersedes. The scanner ranks every entry against a sample of the
source, keeps the top confidence, drops entries that another top-ranked entry supersedes, and reports
what is left, with the fixed state and load policy to open it with.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Callable, List, Optional, Tuple

from . import cbor, msg
from .driver import DONE, IDLE, Driver, DriverError, Policy
from .store import StoreError

# How sure an identification is, in order of confidence.
EXTENSION, MAGIC, STRUCTURE = 0, 1, 2
_RANK = {"extension": EXTENSION, "magic": MAGIC, "structure": STRUCTURE}
CONFIDENCE_NAMES = ("extension", "magic", "structure")


@dataclass(frozen=True)
class FixedChoice:
    """The fixed state a match opens with: ``kind`` is ``none``, ``value`` (canonical CBOR in ``data``)
    or ``bundle_file`` (the file's name in ``data``)."""

    kind: str
    data: object = None

    @classmethod
    def none(cls):
        return cls("none")

    @classmethod
    def value(cls, canonical: bytes):
        return cls("value", bytes(canonical))

    @classmethod
    def bundle_file(cls, name: str):
        return cls("bundle_file", name)


@dataclass(frozen=True)
class Entry:
    name: str  # the plugin id, or the profile name
    plugin: str
    fixed: FixedChoice
    extensions: tuple
    magic: tuple  # ((offset, bytes), ...): any one matches
    rank: str
    supersedes: tuple
    load_policy: object
    companions: tuple = ()  # the fields of a node's value that name a companion file
    drivers: tuple = ()  # the unipath drivers of the plugin ("ns+tar"), in the plugin's own entry

    @classmethod
    def of(cls, name: str, plugin: str, fixed: FixedChoice, i: msg.Identification, drivers=()) -> "Entry":
        companions = tuple(role for c in i.claims for role, _ in c.members)
        return cls(name, plugin, fixed, tuple(i.extensions), tuple((o, bytes(b)) for o, b in i.magic), i.rank, tuple(i.supersedes), i.load_policy, companions, tuple(drivers))


@dataclass(frozen=True)
class Sample:
    name: str  # the base name; extensions are matched against it, ignoring case
    head: bytes  # the first bytes of the source, from offset 0 (see ``Scanner.sample_len``)


class NoProbe:
    """No probes: matches stay at extension or magic confidence."""

    def probe(self, entry: Entry, sample: Sample) -> Optional[bool]:
        return None


@dataclass(frozen=True)
class Match:
    name: str
    plugin: str
    confidence: int
    fixed: FixedChoice
    load_policy: object
    supersedes: tuple = ()


def _lower(s: str) -> str:
    """ASCII-only lowercase, as the Rust scanner does."""
    return "".join(c.lower() if "A" <= c <= "Z" else c for c in s)


class Scanner:
    """The identification table: entries from manifests and bundles."""

    def __init__(self):
        self.entries: List[Entry] = []

    def add_manifest(self, m: msg.Manifest) -> None:
        """Add a plugin and its manifest profiles. A profile with a ``bundle-file`` opens with that file;
        one with an inline ``fixed`` opens with it."""
        self.entries.append(Entry.of(m.id, m.id, FixedChoice.none(), m.identification, m.unipath_drivers))
        for p in m.profiles:
            if p.bundle_file is not None:
                fixed = FixedChoice.bundle_file(p.bundle_file)
            elif p.fixed is None:
                fixed = FixedChoice.none()
            else:
                fixed = FixedChoice.value(cbor.encode(p.fixed))
            self.entries.append(Entry.of(p.name, m.id, fixed, p.identification))

    def add_bundle_profile(self, plugin: str, name: str, file: str, i: msg.Identification) -> None:
        """Add a profile that a schema bundle supplies for ``plugin``, opened with the bundle's ``file``."""
        self.entries.append(Entry.of(name, plugin, FixedChoice.bundle_file(file), i))

    def entry(self, name: str) -> Optional[Entry]:
        return next((e for e in self.entries if e.name == name), None)

    def driver(self, type: str, name: str) -> Optional[Entry]:
        """What opens a unipath part ``type+name:``: the plugin that declares it, or for ``ns`` a profile."""
        want = "%s+%s" % (type, name)
        for e in self.entries:
            if want in e.drivers:
                return e
        return next((e for e in self.entries if type == "ns" and e.name == name and e.name != e.plugin), None)

    def retain_plugins(self, ids) -> None:
        """Drop the entries of plugins that are not in ``ids``."""
        self.entries = [e for e in self.entries if e.plugin in ids]

    def match_for(self, name: str) -> Optional[Match]:
        """An entry by name as a match, for a user who names the parser instead of identifying it."""
        for e in self.entries:
            if e.name == name:
                return Match(e.name, e.plugin, EXTENSION, e.fixed, e.load_policy, e.supersedes)
        return None

    def sample_len(self) -> int:
        """How many bytes of the head any magic signature needs; sample at least this much."""
        return max((o + len(b) for e in self.entries for o, b in e.magic), default=0)

    def candidates(self, sample: Sample, prober=None) -> List[Match]:
        """Every entry that matches, with its confidence, best first (ties by name), before any
        supersedes is applied."""
        prober = prober or NoProbe()
        out = []
        name = _lower(sample.name)
        for e in self.entries:
            magic_hit = any(sample.head[o : o + len(b)] == b and o + len(b) <= len(sample.head) for o, b in e.magic)
            ext_hit = any(x != "" and name.endswith(_lower(x)) for x in e.extensions)
            # A hit never counts for more than the entry says it can know.
            if magic_hit:
                conf = min(_RANK[e.rank], MAGIC)
            elif ext_hit:
                conf = EXTENSION
            else:
                continue
            if e.rank == "structure":
                verdict = prober.probe(e, sample)
                if verdict is True:
                    conf = STRUCTURE
                elif verdict is False:
                    continue
            out.append(Match(e.name, e.plugin, conf, e.fixed, e.load_policy, e.supersedes))
        out.sort(key=lambda m: (-m.confidence, m.name))
        return out

    def identify(self, sample: Sample, prober=None) -> List[Match]:
        """The winners for a source: the top confidence, minus entries another winner supersedes, by
        name. Several winners are possible (equal rank, neither supersedes the other)."""
        all_ = self.candidates(sample, prober)
        if not all_:
            return all_
        top = all_[0].confidence
        top_ranked = [m for m in all_ if m.confidence == top]
        dropped = {s for m in top_ranked for s in m.supersedes}
        return [m for m in top_ranked if m.name not in dropped]

    def open(self, driver: Driver, m: Match, span, bundle_file: Callable[[str], Optional[bytes]]) -> Tuple[object, str]:
        """Open an identified source as a root node over ``span`` and load it as its policy says:
        ``identify`` registers the root and stops, ``lazy`` too (it loads on demand), ``depth n`` loads
        to depth ``n``, ``full`` loads everything. ``bundle_file`` turns a bundle file name into the
        bytes the profile's fixed state holds (``None``: the open fails)."""
        if m.fixed.kind == "none":
            fixed = None
        elif m.fixed.kind == "value":
            try:
                fixed = cbor.decode(m.fixed.data)
            except cbor.CborError as e:
                raise DriverError(DriverError.STORE, StoreError("cbor", str(e))) from None
        else:
            data = bundle_file(m.fixed.data)
            if data is None:
                raise DriverError(DriverError.UNKNOWN_PARSER)
            fixed = bytes(data)
        root = driver.add_root(m.plugin, fixed, None, span)
        lp = m.load_policy
        if isinstance(lp, (msg.Identify, msg.Lazy)):
            return root, IDLE
        driver.policy.depth = lp.n if isinstance(lp, msg.Depth) else None
        return root, driver.load_all(root)


class ScanPolicy(Policy):
    """The driver policy the scanner sets from a match's load policy: children down to ``depth``, or
    everything when ``None``. ``required`` children load regardless (rule 9)."""

    def __init__(self, depth: Optional[int] = None):
        self.depth = depth

    def load_child(self, depth, node) -> bool:
        return self.depth is None or depth <= self.depth
