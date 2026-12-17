"""NNabla NNP, protobuf text and binary, and C Runtime NNB."""

from dataclasses import replace

import thirdparty.pparse.lib as pparse
from thirdparty.pparse.lazy.zip.container import ZipContainer, central_directory_names
from thirdparty.pparse.lib.identify import Claim, LoadPolicy, Match, ParserInfo, ProbeInput, Rank

from .binary import BINARY, NnablaBinaryContext, configure_binary
from .meta import (
    HDF_MAGIC,
    MODULE,
    PARAMETER_NAMES,
    TEXT_NETWORK,
    TEXT_PARAMETER,
    TEXT_SUFFIXES,
    VERSION_NAME,
    VERSION_TEXT,
    ZIP_MAGIC,
    nnb_order,
)
from .state import NnablaParsingState, NnablaStart


@pparse.parser_factory(MODULE)
def configure_pparser(encoding=None, companions=False):
    class Parser(pparse.Parser):
        def __init__(self, source, id="nnabla"):
            super().__init__(source, id, NnablaParsingState)
            self.encoding = encoding
            self.companions = companions

        @staticmethod
        def match_extension(fname):
            return bool(fname and fname.lower().endswith((".nnp", ".nnb", *TEXT_SUFFIXES)))

        @staticmethod
        def match_magic(cursor):
            head = bytes(cursor.peek(4096))
            return bool(TEXT_NETWORK.search(head) and b"variable" in head)

        def make_root_node(self, parent=None):
            return self.new_node(parent, reader=self.source().open(), value={}, state=NnablaStart)

    return Parser


def _archive_version(head):
    if len(head) < 30 or not head.startswith(ZIP_MAGIC):
        return None
    method = int.from_bytes(head[8:10], "little")
    size = int.from_bytes(head[18:22], "little")
    name_len = int.from_bytes(head[26:28], "little")
    extra_len = int.from_bytes(head[28:30], "little")
    start = 30 + name_len + extra_len
    if method or not 1 <= size <= 64 or head[30 : 30 + name_len] != VERSION_NAME.encode():
        return None
    raw = head[start : start + size].strip()
    return raw.decode("ascii") if len(head) >= start + size and VERSION_TEXT.fullmatch(raw) else None


def probe(sample: ProbeInput):
    head = bytes(sample.head[:4096])
    if head.startswith(ZIP_MAGIC):

        def directory_read(offset, length):
            return sample.read_at(offset, length) if sample.read_at is not None and length <= 65536 else b""

        names = central_directory_names(replace(sample, read_at=directory_read))
        basenames = [name.rsplit("/", 1)[-1] for name in names or []]
        version = _archive_version(head)
        if VERSION_NAME in basenames and any(
            name.lower().endswith((*TEXT_SUFFIXES, ".protobuf")) for name in basenames
        ):
            reason = f"ZIP with NNabla members, v{version}" if version else "ZIP with NNabla members"
            return Match(Rank.STRUCTURE, reason, "NNabla NNP", {"encoding": "nnp"})
        if names is None and version and sample.suffix == ".nnp":
            return Match(Rank.MAGIC, f"NNP version member v{version}", "NNabla NNP", {"encoding": "nnp"})
        return None
    if sample.name == "parameter.protobuf" and head.startswith(b"\xc2\x0c"):
        return Match(
            Rank.MAGIC, "NNabla parameter tag and canonical filename", "NNabla parameters", {"encoding": "binary"}
        )
    if b"\0" not in head and (
        TEXT_NETWORK.search(head)
        and (sample.suffix == ".nntxt" or b"variable" in head)
        or sample.suffix == ".nntxt"
        and TEXT_PARAMETER.search(head)
    ):
        return Match(Rank.STRUCTURE, "NNabla network or parameter text fields", "NNabla text", {"encoding": "text"})
    order = nnb_order(head, sample.size)
    if order is not None:
        return Match(
            Rank.STRUCTURE,
            f"NNB memory table v{int.from_bytes(head[:4], 'little' if order == '<' else 'big')}",
            "NNabla NNB",
            {"encoding": "nnb"},
        )
    if sample.suffix in (".nntxt", ".nnb"):
        encoding = "text" if sample.suffix == ".nntxt" else "nnb"
        return Match(Rank.EXTENSION, f"extension {sample.suffix}", "NNabla", {"encoding": encoding})
    return None


def claim(listing):
    for entry in listing.entries:
        match = entry.matches.get(MODULE)
        if entry.is_group or not match or match.options.get("encoding") != "text" or match.rank != Rank.STRUCTURE:
            continue
        members = {}
        for name in PARAMETER_NAMES:
            candidate = listing.get(name)
            if candidate is None or candidate.is_group:
                continue
            sample = listing.sample(candidate.path)
            magic = b"\xc2\x0c" if name.endswith(".protobuf") else HDF_MAGIC
            if sample is not None and sample.head.startswith(magic):
                members["parameter"] = candidate.path
                break
        version = listing.get(VERSION_NAME)
        if version is not None and not version.is_group and (version.size or 0) <= 64:
            info = listing.sample(version.path)
            if info is not None and VERSION_TEXT.fullmatch(info.head.strip()):
                members["version"] = version.path
        if members:
            yield Claim(MODULE, entry.path, members, rank=Rank.STRUCTURE, options={"encoding": "text"})


class NnablaContainer(ZipContainer):
    def entries(self, extraction):
        if bytes(extraction.open().peek(4)) == ZIP_MAGIC:
            yield from super().entries(extraction)


INFO = ParserInfo(
    MODULE,
    probe=probe,
    label="NNabla",
    claim=claim,
    container=NnablaContainer(),
    supersedes=("thirdparty.pparse.lazy.zip", "thirdparty.pparse.lazy.protobuf_text"),
    default_load=LoadPolicy("full", max_nodes=1_000_000),
)


def register(registry):
    registry.register_parser(MODULE, configure_pparser, INFO)
    registry.register_parser(BINARY, configure_binary)
    registry.register_type(NnablaParsingState)
    registry.register_type(NnablaBinaryContext)
