"""Progressive NPY/NPZ parser. NPY roots contain header, tensor and regions;
NPZ roots contain the ZIP entry tree and lazy member extractions.
"""

from __future__ import annotations

from dataclasses import replace

import thirdparty.pparse.lib as pparse
from thirdparty.pparse.lib.container import EntryDesc, sample_reader
from thirdparty.pparse.lib.identify import PROBE_HEAD, PROBE_TAIL, LoadPolicy, Match, ParserInfo, ProbeInput, Rank
from thirdparty.pparse.lazy.zip.container import (
    EOCD_SIG,
    LFH_SIG,
    ZIP64_EOCD_SIG,
    ZipContainer,
    central_directory_names,
)

from .meta import MAGIC, MAX_DIRECTORY_SIZE
from .state import NumpyParsingStart, NumpyParsingState

MODULE = "thirdparty.pparse.lazy.numpy"
ZIP_SIGNATURES = (LFH_SIG, EOCD_SIG, ZIP64_EOCD_SIG)


@pparse.parser_factory(MODULE)
def configure_pparser():
    class Parser(pparse.Parser):
        def __init__(self, source, id="numpy"):
            super().__init__(source, id, NumpyParsingState)

        @staticmethod
        def match_extension(fname):
            return bool(fname) and fname.lower().endswith((".npy", ".npz"))

        @staticmethod
        def match_magic(cursor):
            return cursor.peek(len(MAGIC)) == MAGIC

        def make_root_node(self, parent=None, init_state=NumpyParsingStart):
            return self.new_node(parent, value={}, reader=self._source.open(), state=init_state)

    return Parser


def probe(sample: ProbeInput) -> Match | None:
    head = bytes(sample.head[:8])
    if head.startswith(MAGIC):
        version = head[6:8]
        reason = f"NPY magic v{version[0]}.{version[1]}" if len(version) == 2 else "NPY magic"
        return Match(Rank.MAGIC, reason, "NumPy array")
    if head[:4] in ZIP_SIGNATURES:
        # The ZIP helper can fetch the whole directory. Limit the optional read
        # for identification, including when an adversarial EOCD advertises it.
        def read_directory(offset, length):
            if sample.read_at is None or length > MAX_DIRECTORY_SIZE:
                return b""
            return sample.read_at(offset, length)

        names = central_directory_names(replace(sample, read_at=read_directory))
        if names is not None:
            if names and all(name.endswith(".npy") for name in names):
                return Match(Rank.STRUCTURE, "ZIP directory contains only .npy entries", "NumPy archive")
            if not names and sample.suffix == ".npz" and head[:4] in (EOCD_SIG, ZIP64_EOCD_SIG):
                return Match(Rank.STRUCTURE, "empty ZIP with .npz suffix", "NumPy archive")
            return None
        if sample.suffix == ".npz" and head.startswith(LFH_SIG):
            return Match(Rank.MAGIC, "ZIP magic with .npz suffix; directory not sampled", "NumPy archive")
    if sample.suffix == ".npy":
        return Match(Rank.EXTENSION, "extension .npy", "NumPy array")
    return None


class NumpyContainer(ZipContainer):
    """Walk NPZ using ZIP and let the scanner inspect an NPY object payload."""

    def entries(self, extraction):
        head = extraction.open().peek(4)
        if head == LFH_SIG:
            yield from super().entries(extraction)
            return
        if head != MAGIC[:4]:
            return
        root = extraction.results().get("numpy")
        if root is None or not root.is_complete():
            return
        index = root.value.get("pickle_child")
        if index is not None:
            child = extraction.children()[index]
            yield EntryDesc("objects.pkl", child.name(), child.open().final_length(), key=child)

    def sample(self, extraction, entry, head=PROBE_HEAD, tail=PROBE_TAIL):
        if isinstance(entry.key, pparse.Extraction):
            return sample_reader(entry.name, entry.path, entry.key.open(), entry.size, head, tail, MODULE)
        return super().sample(extraction, entry, head, tail)

    def read(self, extraction, entry, max_bytes):
        if isinstance(entry.key, pparse.Extraction):
            if entry.size > max_bytes:
                raise ValueError(f"{entry.path} exceeds {max_bytes} bytes")
            pparse.memory.admit(entry.size, "NPY object pickle")
            return entry.key.open().peek(entry.size)
        return super().read(extraction, entry, max_bytes)

    def open_entry(self, extraction, entry):
        if isinstance(entry.key, pparse.Extraction):
            return entry.key
        return super().open_entry(extraction, entry)


INFO = ParserInfo(
    MODULE,
    probe=probe,
    label="NumPy NPY/NPZ",
    supersedes=("thirdparty.pparse.lazy.zip",),
    partial_ok=True,
    default_load=LoadPolicy("full"),
    container=NumpyContainer(),
)


def register(registry):
    registry.register_parser(MODULE, configure_pparser, INFO)
    registry.register_type(NumpyParsingState)
