"""Identification: how a parser says "I can parse this" (PLAN-scanner §5.1).

A parser package describes itself to the registry with a ``ParserInfo``:

- ``probe(sample) -> Optional[Match]``: given a small bounded sample of some
  bytes (``ProbeInput``), report whether this parser can handle them, and how
  sure it is (``Rank``).
- ``supersedes``: registry names of more generic parsers this one specializes
  (pytorch supersedes zip): when both match at the same rank the generic one
  is dropped.
- ``default_load``: how far a scanner should parse a match (``LoadPolicy``).
- ``partial_ok``: whether children can be left unloaded without breaking the
  parent's parse (length-delimited formats). Sequential formats (json, xml,
  pickle, zip) need their children parsed to know where the next one starts.
  This is the scanner's choice per parser: limit while loading, or load
  everything and unload below the policy depth afterwards. The parsers
  themselves say it per child (``NodeContext.queue(child, required=True)``),
  which is what makes a limit safe inside a ``partial_ok`` parser that holds a
  sequential part (the JSON header of a safetensors file).
- ``expansion``: for parsers that build their whole tree in memory, roughly how
  many bytes of parse tree one input byte becomes. A scanner admits
  ``size * expansion`` before loading, so oversized inputs are deferred up front
  instead of growing through many small allocations no single check sees.
- ``claim``: optional companion-file claims (PLAN-scanner §7), see ``Claim``.
- ``container``: optional container implementation (lists entries), see
  ``thirdparty.pparse.lib.container``.

``ParserInfo.extensions``/``magic`` give a default ``probe`` for simple formats.
"""

from __future__ import annotations

import enum
from dataclasses import dataclass, field
from typing import TYPE_CHECKING, Any, Callable, Iterable, List, Mapping, Optional, Sequence, Tuple

if TYPE_CHECKING:
    from .container import Container

PROBE_HEAD = 64 * 1024
PROBE_TAIL = 64 * 1024


class Rank(enum.IntEnum):
    """How sure a probe is."""

    NONE = 0
    EXTENSION = 1  # name only
    MAGIC = 2  # fixed signature matched
    STRUCTURE = 3  # signature plus a structural check


@dataclass(frozen=True)
class ProbeInput:
    """A bounded sample of an entry, shared by all probes.

    Attributes:
        name: Basename.
        path: Path within the scan (directory and container path).
        size: Total size in bytes, if known.
        head: The first bytes (up to ``PROBE_HEAD``).
        tail: The last bytes (up to ``PROBE_TAIL``); empty when the whole entry
            fits in ``head`` or the tail is too expensive to compute.
        container: Registry name of the enclosing container parser, if any.
        read_at: Optional ``f(offset, length) -> bytes`` for random access, when
            the source allows it cheaply (files, stored zip members). Probes
            should read little.
    """

    name: str
    path: str
    size: Optional[int]
    head: bytes
    tail: bytes = b""
    container: Optional[str] = None
    read_at: Optional[Callable[[int, int], bytes]] = None


    @property
    def suffix(self) -> str:
        """Lower-case extension including the dot (``""`` if none)."""
        dot = self.name.rfind(".")
        return self.name[dot:].lower() if dot > 0 else ""


    def first_byte(self) -> bytes:
        """The first non-whitespace byte of ``head`` (``b""`` if none)."""
        stripped = self.head.lstrip(b" \t\r\n\xef\xbb\xbf")
        return stripped[:1]


@dataclass(frozen=True)
class Match:
    """A probe result.

    Attributes:
        rank: How sure the probe is.
        reason: Why it matched (``"magic PK\\x03\\x04"``).
        label: Human description (``"PyTorch checkpoint"``).
        options: ``configure_pparser`` options this match implies (plain values).
    """

    rank: Rank
    reason: str
    label: str = ""
    options: Mapping[str, Any] = field(default_factory=dict)


LOAD_MODES = ("identify", "lazy", "depth", "full")


@dataclass(frozen=True)
class LoadPolicy:
    """How far to parse a matched entry.

    Attributes:
        mode: ``identify`` (create the root only), ``lazy`` (= ``depth`` 1),
            ``depth`` (keep nodes down to ``max_depth`` loaded), ``full``.
        max_depth: Depth for ``depth`` mode (root is depth 0).
        max_nodes: Stop expanding after this many nodes (``None``: no limit).
        max_bytes: Most memory this result may take for bulk reads (``None``: no limit).
        priority: Eviction order under memory pressure: lower is evicted first.
    """

    mode: str = "lazy"
    max_depth: Optional[int] = None
    max_nodes: Optional[int] = None
    max_bytes: Optional[int] = None
    priority: int = 0


    def __post_init__(self) -> None:
        if self.mode not in LOAD_MODES:
            raise ValueError(f"load mode must be one of {LOAD_MODES}, got {self.mode!r}")


    @property
    def depth(self) -> Optional[int]:
        """Effective depth limit (``None``: unlimited)."""
        if self.mode == "lazy":
            return 1
        if self.mode == "depth":
            return self.max_depth if self.max_depth is not None else 1
        return None


    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> LoadPolicy:
        unknown = set(data) - {"mode", "max_depth", "max_nodes", "max_bytes", "priority"}
        if unknown:
            raise ValueError(f"unknown load policy keys: {sorted(unknown)}")
        return cls(**data)


@dataclass(frozen=True)
class Claim:
    """A parser's claim that an anchor entry plus companions form one unit (PLAN-scanner §7).

    Attributes:
        parser: Registry name of the group's parser.
        anchor: Path of the anchor entry (its bytes are the group's bytes).
        members: ``{role: entry path or group id}`` of the companions.
        required: Roles that must be present for the claim to stand.
        rank: Strength of the claim.
        options: ``configure_pparser`` options for the group parser.
    """

    parser: str
    anchor: str
    members: Mapping[str, str]
    required: frozenset = frozenset()
    rank: Rank = Rank.STRUCTURE
    options: Mapping[str, Any] = field(default_factory=dict)


    def all_paths(self) -> Tuple[str, ...]:
        """Anchor and member references (paths or group ids)."""
        return (self.anchor, *self.members.values())


class ListingEntry:
    """What a claim function sees of one sibling (an entry or a formed group)."""

    path: str
    name: str
    size: Optional[int]
    matches: Mapping[str, Match]
    is_group: bool
    group_parser: Optional[str]


class Listing:
    """Read-only view of one directory (or archive directory) for claim functions.

    Provided by the scanner; ``entries`` include groups formed in earlier rounds.
    """

    directory: str
    entries: Sequence[ListingEntry]


    def get(self, path_or_name: str) -> Optional[ListingEntry]:  # pragma: no cover - implemented by scanner
        raise NotImplementedError


    def read(self, path: str, max_bytes: int = 64 << 20) -> bytes:  # pragma: no cover - implemented by scanner
        """Read an entry's bytes (up to ``max_bytes``; raises if larger)."""
        raise NotImplementedError


    def sample(self, path: str) -> Optional[ProbeInput]:  # pragma: no cover - implemented by scanner
        raise NotImplementedError


ProbeFn = Callable[[ProbeInput], Optional[Match]]
ClaimFn = Callable[[Listing], Iterable[Claim]]


@dataclass(frozen=True)
class ParserInfo:
    """Identification metadata for a registered parser (see module docstring)."""

    module: str
    probe: Optional[ProbeFn] = None
    extensions: Tuple[str, ...] = ()
    magic: Tuple[Tuple[int, bytes], ...] = ()
    label: str = ""
    supersedes: Tuple[str, ...] = ()
    default_load: LoadPolicy = LoadPolicy()
    partial_ok: bool = False
    expansion: Optional[float] = None
    claim: Optional[ClaimFn] = None
    container: Optional[Container] = None


    def run_probe(self, sample: ProbeInput) -> Optional[Match]:
        """Probe ``sample``: the parser's own ``probe`` or the extension/magic default."""
        if self.probe is not None:
            return self.probe(sample)
        return default_probe(sample, self.extensions, self.magic, self.label)


def default_probe(
    sample: ProbeInput, extensions: Sequence[str], magic: Sequence[Tuple[int, bytes]], label: str = ""
) -> Optional[Match]:
    """MAGIC when any ``(offset, bytes)`` signature matches ``head``; EXTENSION on a matching suffix."""
    for offset, sig in magic:
        if sample.head[offset : offset + len(sig)] == sig:
            return Match(Rank.MAGIC, f"magic {sig!r} at {offset}", label)
    if extensions and sample.suffix in tuple(e.lower() for e in extensions):
        return Match(Rank.EXTENSION, f"extension {sample.suffix}", label)
    return None


def best_matches(matches: Mapping[str, Match], supersedes: Mapping[str, Sequence[str]]) -> List[str]:
    """Return the parsers that win for one entry (PLAN-scanner §6.3).

    1. Keep only the highest rank present.
    2. Drop parsers that another remaining parser supersedes.
    3. Every remaining parser wins (equal rank -> several results).
    """
    if not matches:
        return []
    top = max(m.rank for m in matches.values())
    if top <= Rank.NONE:
        return []
    winners = [name for name, m in matches.items() if m.rank == top]
    dropped = {gen for name in winners for gen in supersedes.get(name, ()) if gen in winners}
    return sorted(name for name in winners if name not in dropped)
