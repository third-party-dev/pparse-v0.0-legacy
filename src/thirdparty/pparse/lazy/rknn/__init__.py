"""Rockchip RKNN envelopes. Only the embedded shared objects are scanner entries."""

import struct

import thirdparty.pparse.lib as pparse
from thirdparty.pparse.lib.container import Container, EntryDesc, sample_reader
from thirdparty.pparse.lib.identify import LoadPolicy, Match, ParserInfo, ProbeInput, Rank

from .state import VERSIONS, Header, RknnState, header_size

MODULE = "thirdparty.pparse.lazy.rknn"


def _root(data, size):
    if data[4:8] != b"RKNN":
        return False
    t = struct.unpack_from("<I", data)[0]
    if t < 8 or t % 4 or t + 4 > len(data):
        return False
    v = t - struct.unpack_from("<i", data, t)[0]
    if v < 8 or v + 4 > len(data):
        return False
    n, m = struct.unpack_from("<HH", data, v)
    return (
        n >= 6
        and not n % 2
        and m >= 4
        and v + n <= len(data)
        and (v + n <= t or t + m <= v)
        and (size is None or max(t + m, v + n) <= size)
    )


def probe(sample: ProbeInput):
    head = sample.head[:4096]
    size = sample.size
    if head.startswith(b"CYPTRKNN"):
        return Match(Rank.MAGIC, "CYPTRKNN encrypted", "RKNN")
    if head.startswith(b"RKNN"):
        reason = "RKNN"
        if len(head) >= 16:
            version = struct.unpack_from("<Q", head, 8)[0]
            reason += f" v{version}"
            if version in VERSIONS and len(head) >= 24:
                length = struct.unpack_from("<Q", head, 16)[0]
                h = header_size(version, length, head)
                end = h + length
                if size is None or end + 8 <= size:
                    if version in (2, 6) and _root(head[h:end], length):
                        return Match(Rank.STRUCTURE, reason + " FlatBuffers", "RKNN")
                    block = head[end : end + 9]
                    if len(block) < 9 and size is not None and end >= size - min(len(sample.tail), 4096):
                        block = sample.tail[end - size :][:9]
                    if len(block) == 9 and block[8:] == b"{" and size is not None:
                        stop = end + 8 + int.from_bytes(block[:8], "little")
                        if stop == size or (version == 2 and h == 24 and stop + 16 <= size):
                            return Match(Rank.STRUCTURE, reason + " JSON", "RKNN")
        return Match(Rank.MAGIC, reason, "RKNN")
    if _root(head, size):
        return Match(Rank.STRUCTURE, "bare RKNN FlatBuffers", "RKNN")
    if sample.suffix == ".rknn":
        return Match(Rank.EXTENSION, "extension .rknn", "RKNN")
    return None


@pparse.parser_factory(MODULE)
def configure_pparser():
    class Parser(pparse.Parser):
        def __init__(self, source, id="rknn"):
            super().__init__(source, id, RknnState)

        @staticmethod
        def match_extension(fname):
            return fname.lower().endswith(".rknn")

        @staticmethod
        def match_magic(cursor):
            return probe(ProbeInput("", "", None, bytes(cursor.peek(4096)))) is not None

        def make_root_node(self, parent=None):
            return self.new_node(parent, reader=self.source().open(), state=Header, value={})

    return Parser


class Libraries(Container):
    def entries(self, extraction):
        for child in extraction.children():
            if child.name().endswith(".so"):
                yield EntryDesc(child.name().rsplit("/", 1)[-1], child.name(), child.open().final_length(), key=child)

    def sample(self, extraction, entry, head, tail):
        return sample_reader(entry.name, entry.path, entry.key.open(), entry.size, head, tail, MODULE)

    def read(self, extraction, entry, max_bytes):
        if entry.size > max_bytes:
            raise ValueError("RKNN library exceeds read budget")
        return bytes(entry.key.open().peek(entry.size))

    def open_entry(self, extraction, entry):
        return entry.key


INFO = ParserInfo(
    MODULE,
    probe=probe,
    label="RKNN",
    partial_ok=True,
    container=Libraries(),
    default_load=LoadPolicy("depth", max_depth=32, max_nodes=200000),
)


def register(registry):
    registry.register_parser(MODULE, configure_pparser, INFO)
    registry.register_type(RknnState)
