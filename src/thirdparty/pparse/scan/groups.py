"""Companion claims and their arbitration (PLAN-scanner §7).

Claims are resolved per directory (or archive directory) in rounds:

1. Every job parser with a claim function sees the listing (entries plus the
   groups formed so far) and returns claims.
2. Claims whose references are missing are dropped; so are claims for an
   anchor that is a group or already owned.
3. Membership is exclusive: claims are taken in order of rank, then size, then
   anchor path; a claim touching anything already owned loses (recorded as a
   conflict).
4. Winners become groups. Later rounds only accept claims that include a
   group, which is how a group joins a larger one; its members then belong to
   the larger group implicitly.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Callable, Dict, Iterable, List, Mapping, Optional, Sequence, Tuple

from thirdparty.pparse.lib import Claim, Listing, ListingEntry, Match, ProbeInput

MAX_ROUNDS = 8


@dataclass
class ScanListingEntry(ListingEntry):
    """A listing entry backed by a scanner record or a formed group."""

    path: str
    name: str
    size: Optional[int]
    matches: Mapping[str, Match] = field(default_factory=dict)
    is_group: bool = False
    group_parser: Optional[str] = None


class ScanListing(Listing):
    """The scanner's ``Listing``: one directory's entries plus formed groups."""


    def __init__(
        self,
        directory: str,
        entries: Sequence[ScanListingEntry],
        read: Callable[[str, int], bytes],
        sample: Callable[[str], Optional[ProbeInput]],
        read_max: int,
    ) -> None:
        self.directory = directory
        self.entries = list(entries)
        self._read = read
        self._sample = sample
        self._read_max = read_max
        self._by_path = {e.path: e for e in self.entries}
        self._by_name = {}
        for e in self.entries:
            self._by_name.setdefault(e.name, e)


    def get(self, path_or_name: str) -> Optional[ScanListingEntry]:
        """Look up by full path, by path relative to this directory, or by name."""
        if path_or_name in self._by_path:
            return self._by_path[path_or_name]
        relative = f"{self.directory}/{path_or_name}" if self.directory else path_or_name
        if relative in self._by_path:
            return self._by_path[relative]
        return self._by_name.get(path_or_name)


    def read(self, path: str, max_bytes: Optional[int] = None) -> bytes:
        return self._read(path, min(max_bytes or self._read_max, self._read_max))


    def sample(self, path: str) -> Optional[ProbeInput]:
        return self._sample(path)


@dataclass
class Conflict:
    loser: Claim
    winner: str  # id of the group that owns the contested references
    contested: Tuple[str, ...]


def _valid(claim: Claim, listing: ScanListing, owned: Mapping[str, str], round_no: int) -> Optional[str]:
    """Return why ``claim`` is invalid (``None`` if valid)."""
    anchor = listing.get(claim.anchor)
    if anchor is None:
        return "anchor not found"
    if anchor.is_group:
        return "anchor is a group"
    if not set(claim.required) <= set(claim.members):
        return f"required roles missing: {sorted(set(claim.required) - set(claim.members))}"
    refs = [listing.get(ref) for ref in claim.members.values()]
    if any(ref is None for ref in refs):
        return "member not found"
    if round_no > 1 and not any(ref.is_group for ref in refs if ref is not None):
        return "later rounds only form groups of groups"
    return None


def resolve(
    claim_fns: Mapping[str, Callable[[Listing], Iterable[Claim]]],
    make_listing: Callable[[Sequence[ScanListingEntry]], ScanListing],
    entries: Sequence[ScanListingEntry],
    form_group: Callable[[Claim, ScanListing], ScanListingEntry],
    on_conflict: Callable[[Conflict], None],
    on_error: Callable[[str, BaseException], None],
) -> Dict[str, str]:
    """Run claim rounds for one directory. Returns ``{owned path or group id: group id}``.

    Args:
        claim_fns: ``{parser module: claim function}`` of the job's claim parsers.
        make_listing: Builds a listing from entries (+ formed groups).
        entries: The directory's entries.
        form_group: Creates a group for a winning claim; returns its listing entry.
        on_conflict: Called for each losing claim.
        on_error: Called when a claim function raises.
    """
    owned: Dict[str, str] = {}
    anchored: Dict[str, str] = {}  # anchor path -> parser of the group formed on it
    current = list(entries)
    seen_claims = set()
    for round_no in range(1, MAX_ROUNDS + 1):
        listing = make_listing(current)
        claims: List[Claim] = []
        for module, fn in sorted(claim_fns.items()):
            try:
                for claim in fn(listing):
                    key = (claim.parser, claim.anchor, tuple(sorted(claim.members.items())))
                    if key not in seen_claims:
                        seen_claims.add(key)
                        claims.append(claim)
            except Exception as e:
                on_error(module, e)
        # A parser re-claiming an anchor it already formed a group on (e.g. seeing its own
        # group in a later round) is not a conflict: drop it quietly.
        claims = [c for c in claims if anchored.get(getattr(listing.get(c.anchor), "path", None)) != c.parser]
        claims = [c for c in claims if _valid(c, listing, owned, round_no) is None]
        claims.sort(key=lambda c: (-int(c.rank), -len(c.members), listing.get(c.anchor).path))  # type: ignore[union-attr]
        formed = []
        for claim in claims:
            refs = [listing.get(claim.anchor).path] + [listing.get(r).path for r in claim.members.values()]  # type: ignore[union-attr]
            contested = tuple(r for r in refs if r in owned)
            if contested:
                on_conflict(Conflict(claim, owned[contested[0]], contested))
                continue
            group = form_group(claim, listing)
            anchored[refs[0]] = claim.parser
            for ref in refs:
                owned[ref] = group.path
            formed.append(group)
        if not formed:
            break
        current = current + formed
    return owned
