"""Apache TVM parameters, Graph Executor JSON, and Relax VM streams."""

from __future__ import annotations

import json
import re
from pathlib import PurePosixPath

import thirdparty.pparse.lib as pparse
from thirdparty.pparse.lib.identify import Claim, LoadPolicy, Match, ParserInfo, Rank

from .state import PARAMS, VM, TvmStart, TvmState

MODULE = "thirdparty.pparse.lazy.tvm"
CACHE_NAMES = ("tensor-cache.json", "tensor-cache-b16.json", "ndarray-cache.json")
MAX_CACHE_JSON = 4 << 20


def cache_members(document):
    records = document.get("records") if isinstance(document, dict) else None
    if not isinstance(records, list):
        return set()
    return {
        name
        for shard in records
        if isinstance(shard, dict)
        and isinstance(shard.get("records"), list)
        and isinstance(name := shard.get("dataPath"), str)
        and name not in ("", ".", "..")
        and "/" not in name
        and "\\" not in name
        and "\0" not in name
    }


def probe(sample):
    head = sample.head[:4096]
    if head.startswith(PARAMS) and (len(head) < 16 or head[8:16] == bytes(8)):
        return Match(Rank.MAGIC, "TVM parameter-list magic", "TVM parameters")
    layout = VM.get(int.from_bytes(head[:8], "little"))
    if len(head) >= 8 and layout:
        n = int.from_bytes(head[8:16], "little")
        version = head[16 : 16 + n] if len(head) >= 16 + n and n <= 32 else b""
        reason = f"Relax VM layout {layout}"
        if re.fullmatch(rb"[0-9]+\.[0-9]+", version):
            reason += f", version {version.decode()}"
        return Match(Rank.MAGIC, reason, "TVM Relax VM executable")
    if sample.suffix != ".json" or sample.first_byte() != b"{":
        return None
    evidence = head + sample.tail[-4096:]
    if re.search(rb'"op"\s*:\s*"tvm_op"', evidence) and all(
        b'"' + key + b'"' in evidence for key in (b"nodes", b"dltype", b"node_row_ptr")
    ):
        return Match(Rank.STRUCTURE, "Graph Executor op and entry metadata", "TVM graph")
    if sample.name in CACHE_NAMES and all(
        b'"' + key + b'"' in evidence for key in (b"records", b"dataPath", b"byteOffset")
    ):
        return Match(Rank.STRUCTURE, "TVM tensor cache shard layout", "TVM tensor cache")
    return None


def claim(listing):
    entries = {entry.name: entry for entry in listing.entries if not entry.is_group}
    for name, anchor in entries.items():
        match = anchor.matches.get(MODULE)
        if match is None or not name.endswith(".json"):
            continue
        if name in CACHE_NAMES:
            try:
                shards = cache_members(json.loads(listing.read(anchor.path, MAX_CACHE_JSON)))
            except (ValueError, OSError, RecursionError):
                continue
            members = {part: entries[part].path for part in sorted(shards) if part in entries}
            if members:
                yield Claim(MODULE, anchor.path, members, frozenset(), Rank.STRUCTURE)
        else:
            param = entries.get(PurePosixPath(name).with_suffix(".params").name)
            if param is not None and MODULE in param.matches:
                yield Claim(MODULE, anchor.path, {"params": param.path}, frozenset({"params"}), Rank.STRUCTURE)


@pparse.parser_factory(MODULE)
def configure_pparser(blob=False):
    class Parser(pparse.Parser):
        def __init__(self, source, id="tvm"):
            super().__init__(source, id, TvmState)
            self.blob = blob

        @staticmethod
        def match_extension(fname):
            return fname.lower().endswith(".ro") or fname in CACHE_NAMES

        @staticmethod
        def match_magic(cursor):
            head = bytes(cursor.peek(8))
            return head == PARAMS or (len(head) == 8 and int.from_bytes(head, "little") in VM)

        def make_root_node(self, parent=None):
            return self.new_node(parent, reader=self.source().open(), state=TvmStart, value={})

    return Parser


INFO = ParserInfo(
    MODULE,
    probe=probe,
    claim=claim,
    label="TVM",
    partial_ok=True,
    supersedes=("thirdparty.pparse.lazy.json",),
    default_load=LoadPolicy("depth", max_depth=64),
)


def register(registry):
    registry.register_parser(MODULE, configure_pparser, INFO)
    registry.register_type(TvmState)
