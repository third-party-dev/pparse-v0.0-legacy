"""The scanner: find, identify and parse everything under a path (PLAN-scanner §6).

``Scanner(config).scan(path)`` walks directories and containers breadth first.
For each batch (a directory, or an archive's members):

1. list entries, filter them (include/exclude, symlinks, size);
2. sample each file once and probe it with every job parser; keep the
   top-ranked matches (minus superseded parsers);
3. resolve companion claims per directory into groups (``groups.resolve``);
4. open matched entries as extractions and attach each winning parser's
   result, loaded under its load policy and the memory governor;
5. queue the members of matched containers (zip) as a new batch.

Unmatched entries never become extractions; they only appear in the report.
"""

from __future__ import annotations

import fnmatch
import logging
import os
import time
from collections import deque
from dataclasses import dataclass, field
from typing import Any, Deque, Dict, List, Mapping, Optional

import thirdparty.pparse.lib as pparse
from thirdparty.pparse.lib import (
    Claim,
    Container,
    DirectoryContainer,
    DirectoryExtraction,
    EntryDesc,
    GroupExtraction,
    LoadPolicy,
    Match,
    ProbeInput,
    ScopedContainer,
    TypeRegistry,
)


from . import report as R
from .config import ScanConfig
from .governor import Governor, Measure, Unit
from .groups import Conflict, ScanListing, ScanListingEntry, resolve

log = logging.getLogger(__name__)

PARSER_PREFIX = "thirdparty.pparse.lazy."


class LoadLimitReached(Exception):
    """A non-partial parse hit its ``max_nodes`` limit."""


@dataclass
class _Batch:
    extraction: Any
    container: Container
    name: str  # "directory" or the container parser module
    depth: int
    only: Optional[str] = None  # scan a single file of a directory


@dataclass
class _Record:
    entry: EntryDesc
    batch: _Batch
    sample: Optional[ProbeInput] = None
    matches: Dict[str, Match] = field(default_factory=dict)
    winners: List[str] = field(default_factory=list)
    errors: List[str] = field(default_factory=list)
    extraction: Any = None
    group: Optional[str] = None


@dataclass
class GroupInfo:
    """A formed group."""

    id: str
    claim: Claim
    extraction: GroupExtraction
    result: Dict[str, Any] = field(default_factory=dict)


class ScanResult:
    """What a scan produced.

    Attributes:
        root: The root ``DirectoryExtraction`` (the whole tree hangs off it).
        report: The ``Report`` (iterate it for records).
        groups: ``{group id: GroupInfo}``.
        extractions: ``{entry path: extraction}`` for every opened entry.
        unmatched: Small records of unmatched entries (``keep_unmatched="record"``).
        governor: Memory statistics (``peak``, ``evictions``, ``refusals``).
    """


    def __init__(self, root: Any, report: R.Report, governor: Governor) -> None:
        self.root = root
        self.report = report
        self.governor = governor
        self.groups: Dict[str, GroupInfo] = {}
        self.extractions: Dict[str, Any] = {}
        self.unmatched: List[Dict[str, Any]] = []


    def summary(self) -> Dict[str, Any]:
        summary = self.report.summary()
        summary["groups"] = len(self.groups)
        summary["memory"] = {
            "peak": self.governor.peak,
            "evictions": self.governor.evictions,
            "refusals": self.governor.refusals,
            "limit": self.governor.limit,
        }
        return summary


    def save_xml(self, dest: Any, **options: Any) -> None:
        """Save the whole scan tree (see ``thirdparty.pparse.lib.save_xml``)."""
        pparse.save_xml(self.root, dest, **options)


class Scanner:
    """Scans paths according to a ``ScanConfig``.

    Args:
        config: Scan configuration.
        registry: Parser registry (default: built-ins); the job is
            ``config.parsers`` within it.
        measure: Memory measurement override for the governor (tests).
    """


    def __init__(
        self,
        config: Optional[ScanConfig] = None,
        registry: Optional[TypeRegistry] = None,
        measure: Optional[Measure] = None,
    ) -> None:
        self.config = config or ScanConfig()
        self.registry = registry or pparse.default_registry()
        self.job = self._resolve_parsers(self.config.parsers)
        self.infos = {m: self.registry.info(m) for m in self.job}
        self.supersedes = {m: info.supersedes for m, info in self.infos.items()}
        self.claim_fns = {m: info.claim for m, info in self.infos.items() if info.claim is not None}
        self.policies = {self._resolve_name(k): v for k, v in self.config.load.items()}
        self._measure = measure


    # ----- names -----
    def _resolve_name(self, name: str) -> str:
        if self.registry.has_parser(name):
            return name
        if self.registry.has_parser(PARSER_PREFIX + name):
            return PARSER_PREFIX + name
        raise pparse.RegistryError(f"unknown parser {name!r}; known: {', '.join(self.registry.parsers())}")


    def _resolve_parsers(self, names: List[str]) -> List[str]:
        if names == ["*"] or "*" in names:
            return self.registry.parsers()
        return sorted({self._resolve_name(n) for n in names})


    def policy(self, module: str) -> LoadPolicy:
        """The load policy for ``module`` (config override, else the parser's default)."""
        return self.policies.get(module) or self.infos[module].default_load


    # ----- entry point -----
    def scan(self, path: str) -> ScanResult:
        """Scan ``path`` (a directory, or a single file) and return the result."""
        path = os.path.abspath(path)
        only = None
        if os.path.isdir(path):
            root = DirectoryExtraction(path, name=os.path.basename(path) or path)
        elif os.path.exists(path):
            parent = os.path.dirname(path)
            root = DirectoryExtraction(parent, name=os.path.basename(parent) or parent)
            only = os.path.basename(path)
        else:
            raise FileNotFoundError(path)

        self.report = R.Report(self.config.report)
        self.governor = Governor(
            self.config.memory_limit, self.config.memory_soft_ratio, self._measure, on_evict=self._evicted
        )
        self.governor.note_scan_extraction(root)
        self.result = ScanResult(root, self.report, self.governor)
        self._root_prefix = root.name() + "/"
        pparse.LazyFileData.MAX_OPEN = self.config.max_open_files

        queue: Deque[_Batch] = deque(
            [_Batch(root, DirectoryContainer(self.config.follow_symlinks), "directory", 0, only)]
        )
        restore = self._set_rlimit()
        policy = pparse.default_checkpoint_policy()
        if self.config.checkpoints == "persist":
            import dataclasses

            pparse.set_default_checkpoint_policy(dataclasses.replace(policy, persist=True))
        try:
            with pparse.use_memory_hook(self.governor):
                while queue:
                    self._process(queue.popleft(), queue)
        finally:
            pparse.set_default_checkpoint_policy(policy)
            if restore is not None:
                restore()
            self.report.close()
        return self.result


    def _set_rlimit(self) -> Any:
        if not (self.config.hard_rlimit and self.config.memory_limit):
            return None
        try:
            import resource
        except ImportError:
            return None
        if not hasattr(resource, "RLIMIT_DATA"):
            return None
        old = resource.getrlimit(resource.RLIMIT_DATA)
        soft = int(self.config.memory_limit * 1.1)
        if old[1] != resource.RLIM_INFINITY:
            soft = min(soft, old[1])
        resource.setrlimit(resource.RLIMIT_DATA, (soft, old[1]))
        return lambda: resource.setrlimit(resource.RLIMIT_DATA, old)


    # ----- batches -----
    def _relative(self, path: str) -> str:
        return path[len(self._root_prefix) :] if path.startswith(self._root_prefix) else path


    def _excluded(self, path: str) -> Optional[str]:
        rel = self._relative(path)
        if not path.endswith("/") and not any(fnmatch.fnmatchcase(rel, pat) for pat in self.config.include):
            return "not included"
        for pat in self.config.exclude:
            if fnmatch.fnmatchcase(rel, pat):
                return f"excluded by {pat!r}"
        return None


    def _process(self, batch: _Batch, queue: Deque[_Batch]) -> None:
        try:
            entries = list(batch.container.entries(batch.extraction))
        except Exception as e:
            self.report.event("container-error", path=batch.extraction.name(), container=batch.name, error=_err(e))
            return

        records: List[_Record] = []
        for entry in entries:
            if batch.only is not None and entry.name != batch.only:
                continue
            reason = self._excluded(entry.path)
            if entry.is_dir and reason is None:
                reason = self._excluded(entry.path + "/")  # ".git/*" also excludes ".git"
            if entry.is_dir:
                if reason is None or reason == "not included":
                    child = self._open_entry(batch, entry)
                    queue.append(_Batch(child, batch.container, batch.name, batch.depth))
                    self.report.entry({"path": entry.path, "kind": "dir", "status": R.DIRECTORY})
                else:
                    self._skip(entry, reason, "dir")
                continue
            if reason is not None:
                self._skip(entry, reason)
                continue
            kind = (
                entry.key[0] if isinstance(entry.key, tuple) and entry.key and isinstance(entry.key[0], str) else "file"
            )
            if kind in ("symlink", "unreadable", "special"):
                self._skip(entry, kind)
                continue
            if self.config.max_entry_size is not None and (entry.size or 0) > self.config.max_entry_size:
                self._skip(entry, f"larger than max_entry_size ({entry.size} bytes)")
                continue
            records.append(self._probe(batch, entry))

        by_path = {r.entry.path: r for r in records}
        owned: Dict[str, str] = {}
        if self.config.groups and self.claim_fns and records:
            owned = self._groups(batch, records, by_path)

        for record in records:
            path = record.entry.path
            if path in owned:
                record.group = owned[path]
                if not self.config.parse_claimed_members:
                    self._report_record(record, R.CLAIMED, {})
                    continue
            if not record.winners:
                if record.errors:
                    self._report_record(record, R.ERROR, {})
                    continue
                self._report_record(record, R.UNMATCHED, {})
                if self.config.keep_unmatched == "record":
                    self.result.unmatched.append({"path": path, "size": record.entry.size})
                continue
            extraction = self._open(record)
            if extraction is None:
                self._report_record(record, R.ERROR, {})
                continue
            results = {m: self._attach(extraction, m, record.matches[m].options) for m in record.winners}
            self._report_record(record, _combined(results), results)
            if self.config.probe_fields and batch.depth < self.config.max_container_depth:
                fields = self._probe_fields(extraction, path)
                if fields:
                    queue.append(_Batch(extraction, _FieldsContainer(fields), "fields", batch.depth + 1))
            if batch.depth < self.config.max_container_depth:
                for module in record.winners:
                    container = self.infos[module].container
                    if container is not None and results[module]["status"] in (R.MATCHED, R.PARTIAL):
                        queue.append(self._child_batch(extraction, container, module, record))

        for group in [g for g in self.result.groups.values() if g.extraction.source() is batch.extraction]:
            if not group.result:
                self._parse_group(group)
                module = group.claim.parser
                container = self.infos[module].container
                if (container is not None and batch.depth < self.config.max_container_depth
                        and group.result["status"] in (R.MATCHED, R.PARTIAL)):
                    queue.append(self._child_batch(group.extraction, container, module, by_path[group.claim.anchor]))


    def _child_batch(self, extraction: Any, container: Container, module: str, record: _Record) -> _Batch:
        if isinstance(container, ScopedContainer):
            try:
                files, complete = self._companion_scope(record)
                container = container.with_scope(files, complete)
            except (OSError, ValueError) as error:
                self.report.event("container-error", path=record.entry.path, container=module, error=_err(error))
        return _Batch(extraction, container, module, record.batch.depth + 1)


    def _companion_scope(self, record: _Record) -> tuple[dict, bool]:
        """Collect entry openers under the anchor's directory using scan filters."""
        anchor, batch = record.entry, record.batch
        prefix = anchor.dirname + "/" if anchor.dirname else ""
        pending = [(batch, 0)]
        files = {}
        visited = 0
        complete = True
        while pending:
            current, nesting = pending.pop()
            if nesting > 64:
                raise ValueError("companion directory depth limit exceeded")
            entries, all_keys = current.container.companion_entries(current.extraction)
            complete = complete and all_keys
            for entry in entries:
                if not entry.path.startswith(prefix) or entry.path == anchor.path:
                    continue
                visited += 1
                if visited > 100_000:
                    raise ValueError("companion scope listing limit exceeded")
                if entry.is_dir:
                    if isinstance(current.extraction, DirectoryExtraction) and self._excluded(entry.path + "/") is None:
                        owner = self._open_entry(current, entry)
                        pending.append((_Batch(owner, current.container, current.name, current.depth), nesting + 1))
                    elif isinstance(current.extraction, DirectoryExtraction):
                        complete = False
                    continue
                if self._excluded(entry.path) is not None:
                    complete = False
                    continue
                if isinstance(entry.key, tuple) and entry.key and entry.key[0] in ("symlink", "unreadable", "special"):
                    complete = False
                    continue
                if self.config.max_entry_size is not None and (entry.size or 0) > self.config.max_entry_size:
                    complete = False
                    continue
                files[entry.path[len(prefix):]] = lambda batch=current, item=entry: self._open_entry(batch, item)
        return files, complete


    def _probe_fields(self, extraction: Any, path: str, max_nodes: int = 100_000) -> List[Any]:
        """Derived children for compressed byte fields left unloaded by the parse (``probe_fields``)."""
        found: List[Any] = []
        stack = [n for n in extraction.results().values() if n is not None]
        seen: set = set()
        while stack and len(seen) < max_nodes:
            node = stack.pop()
            if id(node) in seen:
                continue
            seen.add(id(node))
            if node.is_loaded():
                stack.extend(node.child_nodes())
                continue
            length = node.length()
            if length is None or length < self.config.probe_fields_min:
                continue
            loc = pparse.locate(node)
            if loc.data is not extraction.data():
                continue
            try:
                codec = pparse.sniff_codec(loc.read(0, 64 * 1024))
            except Exception as e:
                self.report.event("field-error", path=path, offset=loc.offset, error=_err(e))
                continue
            if codec is None:
                continue
            if codec == "zstd":
                self.report.event("field-codec", path=path, offset=loc.offset, codec=codec, status="not supported")
                continue
            name = f"{path}@{loc.offset:x}.{codec}"
            child = pparse.derive_field(extraction, codec, pparse.Range(loc.data.open(loc.offset), length), name=name)
            self.governor.note_scan_extraction(child)
            self.result.extractions[name] = child
            self.report.event("field-codec", path=path, offset=loc.offset, codec=codec, status="derived")
            found.append(child)
        return found


    def _skip(self, entry: EntryDesc, reason: str, kind: str = "file") -> None:
        self.report.entry({"path": entry.path, "kind": kind, "size": entry.size, "status": R.SKIPPED, "reason": reason})


    def _probe(self, batch: _Batch, entry: EntryDesc) -> _Record:
        record = _Record(entry, batch)
        try:
            record.sample = batch.container.sample(
                batch.extraction, entry, self.config.probe_head, self.config.probe_tail
            )
        except Exception as e:
            record.errors.append(f"sample: {_err(e)}")
            return record
        for module, info in self.infos.items():
            try:
                match = info.run_probe(record.sample)
            except Exception as e:
                record.errors.append(f"probe {module}: {_err(e)}")
                continue
            if match is not None:
                record.matches[module] = match
        record.winners = pparse.best_matches(record.matches, self.supersedes)
        return record


    def _open_entry(self, batch: _Batch, entry: EntryDesc) -> Any:
        existing = self.result.extractions.get(entry.path)
        if existing is not None:
            return existing
        extraction = batch.container.open_entry(batch.extraction, entry)
        self.governor.note_scan_extraction(extraction)
        self.result.extractions[entry.path] = extraction
        return extraction


    def _open(self, record: _Record) -> Any:
        if record.extraction is None:
            try:
                record.extraction = self._open_entry(record.batch, record.entry)
            except Exception as e:
                record.errors.append(f"open: {_err(e)}")
                return None
        return record.extraction


    # ----- groups -----
    def _groups(self, batch: _Batch, records: List[_Record], by_path: Mapping[str, _Record]) -> Dict[str, str]:
        owned: Dict[str, str] = {}
        by_dir: Dict[str, List[_Record]] = {}
        for record in records:
            by_dir.setdefault(record.entry.dirname, []).append(record)


        def read(path: str, max_bytes: int) -> bytes:
            record = by_path[path]
            return batch.container.read(batch.extraction, record.entry, max_bytes)


        def sample(path: str) -> Optional[ProbeInput]:
            record = by_path.get(path)
            return record.sample if record is not None else None

        for directory, dir_records in sorted(by_dir.items()):
            entries = [ScanListingEntry(r.entry.path, r.entry.name, r.entry.size, dict(r.matches)) for r in dir_records]


            def make_listing(current: Any, _d: str = directory) -> ScanListing:
                return ScanListing(_d, current, read, sample, self.config.claim_read_max)


            def form(claim: Claim, listing: ScanListing) -> ScanListingEntry:
                return self._form_group(batch, claim, listing, by_path)

            owned.update(
                resolve(
                    self.claim_fns,
                    make_listing,
                    entries,
                    form,
                    self._conflict,
                    lambda module, e: self.report.event(
                        "claim-error", parser=module, directory=directory, error=_err(e)
                    ),
                )
            )
        return owned


    def _form_group(
        self, batch: _Batch, claim: Claim, listing: ScanListing, by_path: Mapping[str, _Record]
    ) -> ScanListingEntry:
        anchor = listing.get(claim.anchor)
        assert anchor is not None
        anchor_ex = self._open(by_path[anchor.path])
        members = {}
        for role, ref in claim.members.items():
            entry = listing.get(ref)
            assert entry is not None
            members[role] = (
                self.result.groups[entry.path].extraction if entry.is_group else self._open(by_path[entry.path])
            )
        if anchor_ex is None or any(m is None for m in members.values()):
            raise RuntimeError(f"could not open the members of {claim.anchor}")
        group_id = f"{anchor.path}#group"
        group_ex = GroupExtraction(anchor_ex, members, name=group_id)
        batch.extraction.add_child(group_ex)
        self.governor.note_scan_extraction(group_ex)
        self.result.extractions[group_id] = group_ex
        self.result.groups[group_id] = GroupInfo(group_id, claim, group_ex)
        return ScanListingEntry(group_id, group_id.rsplit("/", 1)[-1], None, {}, True, claim.parser)


    def _parse_group(self, group: GroupInfo) -> None:
        claim = group.claim
        members = {role: m.name() for role, m in group.extraction.members().items()}
        if claim.parser not in self.infos:
            group.result = {"parser": claim.parser, "status": R.ERROR, "error": "group parser is not in the job"}
        else:
            group.result = self._attach(group.extraction, claim.parser, claim.options)
        parent = group.extraction.claimed_by()
        self.report.entry(
            {
                "path": group.id,
                "kind": "group",
                "status": R.GROUP if group.result["status"] == R.MATCHED else group.result["status"],
                "parser": claim.parser,
                "anchor": group.extraction.anchor().name(),
                "members": members,
                "parent_group": parent.name() if parent is not None else None,
                "results": {claim.parser: group.result},
            }
        )


    def _conflict(self, conflict: Conflict) -> None:
        self.report.event(
            "claim-conflict",
            parser=conflict.loser.parser,
            anchor=conflict.loser.anchor,
            winner=conflict.winner,
            contested=list(conflict.contested),
        )


    # ----- attaching and loading -----
    def _attach(self, extraction: Any, module: str, options: Mapping[str, Any]) -> Dict[str, Any]:
        """Run ``module`` on ``extraction`` under its load policy; return the result summary."""
        info = self.infos[module]
        policy = self.policy(module)
        result: Dict[str, Any] = {"parser": module, "mode": policy.mode}
        started = time.monotonic()
        try:
            parser = self.registry.parser(module)(**dict(options))(extraction)
            root = parser.new_result_root()
        except Exception as e:
            result.update(status=R.ERROR, error=_err(e))
            return result
        result["key"] = parser.id()
        unit = self.governor.register(
            Unit(f"{extraction.name()}[{parser.id()}]", extraction, root, policy.priority, policy.max_bytes)
        )
        self.governor.current = unit
        counter = [0, 0]  # nodes, max depth
        try:
            if policy.mode != "identify":
                if info.expansion:
                    # Whole-tree parsers allocate many small objects no read check sees:
                    # reserve their estimated size up front (PLAN-scanner §9.3).
                    size = _data_size(extraction)
                    if size:
                        self.governor.admit(int(size * info.expansion), f"estimated {module.rsplit('.', 1)[-1]} parse")
                self._load(root, info.partial_ok, policy, counter)
            result["status"] = R.MATCHED
        except pparse.EndOfDataException as e:
            result.update(status=R.PARTIAL, error=str(e))
        except pparse.MemoryBudgetExceeded as e:
            result.update(status=R.DEFERRED, error=str(e))
        except MemoryError:
            result.update(status=R.DEFERRED, error="MemoryError (hard limit)")
        except LoadLimitReached as e:
            result.update(status=R.LIMITED, error=str(e))
        except pparse.UnsupportedFormatException as e:
            result.update(status=R.ERROR, error=str(e))
        except Exception as e:
            result.update(status=R.ERROR, error=_err(e))
        finally:
            self.governor.current = None
        result.update(nodes=counter[0], depth=counter[1], ms=round((time.monotonic() - started) * 1000, 1))
        if self.governor.pressure():
            self.governor.relieve()
        return result


    def _load(self, root: Any, partial_ok: bool, policy: LoadPolicy, counter: List[int]) -> None:
        depth = policy.depth
        max_nodes = policy.max_nodes
        governor = self.governor


        def callback(node: Any) -> bool:
            counter[0] += 1
            counter[1] = max(counter[1], recursion.current_depth())
            # A node its parser queued as required is loaded whatever is answered here
            # (the JSON header of a safetensors file), so "skip" is not available for it.
            skippable = partial_ok and not recursion.must_load()
            if max_nodes is not None and counter[0] > max_nodes:
                if skippable:
                    return True
                raise LoadLimitReached(f"max_nodes {max_nodes} reached")
            if skippable and counter[0] % 256 == 0 and governor.pressure():
                return True  # stop deepening under memory pressure
            return False

        max_depth = depth if (partial_ok and depth is not None) else pparse.RecursionControl.MAX_DEPTH
        recursion = pparse.RecursionControl(max_depth=max_depth, callback=callback)
        root.load(recursion=recursion)
        if depth is not None and not partial_ok:
            _prune(root, depth)


    # ----- reporting -----
    def _report_record(self, record: _Record, status: str, results: Mapping[str, Any]) -> None:
        entry = record.entry
        out: Dict[str, Any] = {"path": entry.path, "kind": "file", "size": entry.size, "status": status}
        if record.matches:
            out["matches"] = {
                m: {"rank": match.rank.name, "reason": match.reason} for m, match in record.matches.items()
            }
        if record.winners:
            out["winners"] = record.winners
        if results:
            out["results"] = dict(results)
        if record.group is not None:
            out["group"] = record.group
        if record.batch.name != "directory":
            out["container"] = record.batch.name
        if record.errors:
            out["errors"] = record.errors
        self.report.entry(out)


    def _evicted(self, unit: Unit) -> None:
        self.report.event("evicted", unit=unit.key, priority=unit.priority)


def _combined(results: Mapping[str, Mapping[str, Any]]) -> str:
    """An entry's status from its results: matched if all are, else the first other status."""
    statuses = [r["status"] for r in results.values()]
    for status in (R.ERROR, R.DEFERRED, R.LIMITED, R.PARTIAL):
        if status in statuses:
            return status
    return R.MATCHED


def _data_size(extraction: Any) -> int:
    data = extraction.data() if hasattr(extraction, "data") else None
    length = getattr(data, "length", None)
    return int(length) if length else 0


def _err(e: BaseException) -> str:
    return f"{type(e).__name__}: {e}"


def _prune(root: Any, depth: int) -> None:
    """Unload re-parseable, complete nodes deeper than ``depth`` (root is depth 0)."""
    stack = [(root, 0)]
    seen = set()
    while stack:
        node, d = stack.pop()
        if id(node) in seen:
            continue
        seen.add(id(node))
        if d > depth and node.can_reparse() and node.is_complete():
            node.unload()
            continue
        stack.extend((child, d + 1) for child in node.child_nodes())


class _FieldsContainer(pparse.Container):
    """The derived children ``probe_fields`` made for one extraction, listed as entries."""


    def __init__(self, children: List[Any]) -> None:
        self.children = children


    def entries(self, extraction: Any) -> Any:
        for child in self.children:
            yield pparse.EntryDesc(child.name().rsplit("/", 1)[-1], child.name(), None, False, child)


    def sample(self, extraction: Any, entry: Any, head: int, tail: int) -> Any:
        reader = entry.key.open()
        try:
            data = reader.peek(head)
        except pparse.EndOfDataException:
            data = b""
        return pparse.ProbeInput(entry.name, entry.path, None, bytes(data), b"", "fields")


    def read(self, extraction: Any, entry: Any, max_bytes: int) -> bytes:
        return bytes(entry.key.open().peek(max_bytes))


    def open_entry(self, extraction: Any, entry: Any) -> Any:
        return entry.key
