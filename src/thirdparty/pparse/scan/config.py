"""Scan configuration (PLAN-scanner §6.1)."""

from __future__ import annotations

import json
import re
from dataclasses import dataclass, field, fields
from typing import Any, Dict, List, Mapping, Optional

from thirdparty.pparse.lib import PROBE_HEAD, PROBE_TAIL, LoadPolicy

_SIZE = re.compile(r"^\s*(\d+(?:\.\d+)?)\s*([kmgtp]?)(i?b?)?\s*$", re.I)


def parse_size(value: Any) -> Optional[int]:
    """Parse ``12G``/``512MiB``/``1048576`` (powers of 1024) into bytes; ``None`` passes through."""
    if value is None or isinstance(value, int):
        return value
    m = _SIZE.match(str(value))
    if not m:
        raise ValueError(f"not a size: {value!r}")
    number, unit = float(m.group(1)), m.group(2).lower()
    return int(number * (1024 ** " kmgtp".index(unit or " ")))


@dataclass
class ScanConfig:
    """What to scan and how (see PLAN-scanner §6.1).

    Attributes:
        parsers: Registry modules that may run (the job), or ``["*"]`` for all.
            Short names are accepted (``"json"``, ``"safetensors.index"``).
        include / exclude: ``fnmatch`` globs on entry paths relative to the scan
            root (``*`` also matches ``/``), e.g. ``["**/.git/**"]``.
        max_container_depth: How many archives deep to look (directories don't count).
        max_entry_size: Entries larger than this are listed but not probed.
        follow_symlinks: Follow symbolic links (off: they are reported as skipped).
        probe_head / probe_tail: Sample sizes for probes.
        load: Per-parser ``LoadPolicy`` overrides (dicts are accepted).
        memory_limit: Hard memory limit in bytes (``"12G"`` accepted); ``None`` = ungoverned.
        memory_soft_ratio: Start relieving memory above this fraction of the limit.
        groups: Run companion claims.
        parse_claimed_members: Also parse group members on their own.
        keep_unmatched: ``"report"`` (unmatched entries only in the report) or
            ``"record"`` (also kept as small records on the result).
        report: JSONL report path (``None``: records kept in memory).
        max_open_files: Open file handles kept by lazy file data.
        hard_rlimit: Also set ``RLIMIT_DATA`` slightly above ``memory_limit`` (Linux).
        claim_read_max: Largest entry a claim function may read whole.
        checkpoints: ``"off"`` or ``"persist"``: walk DEFLATE streams (zip, gzip, zlib) and keep
            persistent decoder checkpoints, saved with the result (PLAN-checkpoints decision D2).
        probe_fields: Look inside parsed files for large deferred byte fields that hold a
            compressed stream (gzip, zlib, bzip2, xz; zstd is reported as unsupported); a hit
            becomes a derived child that is probed and parsed like any entry.
        probe_fields_min: Smallest field probed (``"64K"`` accepted).
    """

    parsers: List[str] = field(default_factory=lambda: ["*"])
    include: List[str] = field(default_factory=lambda: ["*"])
    exclude: List[str] = field(default_factory=list)
    max_container_depth: int = 8
    max_entry_size: Optional[int] = None
    follow_symlinks: bool = False
    probe_head: int = PROBE_HEAD
    probe_tail: int = PROBE_TAIL
    load: Dict[str, LoadPolicy] = field(default_factory=dict)
    memory_limit: Optional[int] = None
    memory_soft_ratio: float = 0.8
    groups: bool = True
    parse_claimed_members: bool = False
    keep_unmatched: str = "report"
    report: Optional[str] = None
    max_open_files: int = 64
    hard_rlimit: bool = False
    claim_read_max: int = 64 << 20
    checkpoints: str = "off"
    probe_fields: bool = False
    probe_fields_min: int = 64 * 1024


    def __post_init__(self) -> None:
        self.memory_limit = parse_size(self.memory_limit)
        self.max_entry_size = parse_size(self.max_entry_size)
        self.claim_read_max = parse_size(self.claim_read_max) or 0
        self.probe_fields_min = parse_size(self.probe_fields_min) or 0
        self.load = {name: p if isinstance(p, LoadPolicy) else LoadPolicy.from_dict(p) for name, p in self.load.items()}
        if self.checkpoints not in ("off", "persist"):
            raise ValueError("checkpoints must be 'off' or 'persist'")
        if self.keep_unmatched not in ("report", "record"):
            raise ValueError("keep_unmatched must be 'report' or 'record'")
        if not 0 < self.memory_soft_ratio <= 1:
            raise ValueError("memory_soft_ratio must be in (0, 1]")


    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> ScanConfig:
        """Build from a mapping (unknown keys are an error)."""
        known = {f.name for f in fields(cls)}
        unknown = set(data) - known
        if unknown:
            raise ValueError(f"unknown scan config keys: {sorted(unknown)}")
        return cls(**dict(data))


    @classmethod
    def from_file(cls, path: str) -> ScanConfig:
        """Load a ``.json`` (or ``.toml``, when ``tomli`` is installed) configuration file."""
        if path.endswith(".toml"):
            try:
                import tomli  # Python 3.9/3.10 have no tomllib
            except ImportError:
                try:
                    import tomllib as tomli  # type: ignore[no-redef]
                except ImportError:
                    raise ValueError("TOML configuration needs the 'tomli' package; use JSON") from None
            with open(path, "rb") as fobj:
                return cls.from_dict(tomli.load(fobj))
        with open(path, "r") as fobj:
            return cls.from_dict(json.load(fobj))
