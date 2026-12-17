"""Hailo HEF, HN and HAR. See docs/formats/FORMAT-hailo.md."""

import re

import thirdparty.pparse.lib as pparse
from thirdparty.pparse.lazy.tar import meta as tar
from thirdparty.pparse.lazy.tar.container import TarContainer
from thirdparty.pparse.lib.identify import LoadPolicy, Match, ParserInfo, Rank

from .state import MAGIC, Archive, Document, HailoState, Header

MODULE = "thirdparty.pparse.lazy.hailo"


def _har_header(head):
    block = head[:512]
    if len(block) != 512 or block[257:262] != b"ustar" or not tar.checksum_ok(block):
        return False
    name = block[:100].split(b"\0", 1)[0]
    return name.endswith((b".hn", b".metadata.json", b".hef", b".npz", b".alls"))


def _has_keys(head, *keys):
    return head.lstrip().startswith(b"{") and all(re.search(rb'"' + key + rb'"\s*:', head) for key in keys)


def probe(sample):
    head = sample.head[:4096]
    if head.startswith(MAGIC):
        version = f" v{int.from_bytes(head[4:8], 'big')}" if len(head) >= 8 else ""
        return Match(Rank.MAGIC, f"HEF signature{version}", "Hailo HEF", {"encoding": "hef"})
    if sample.suffix == ".har" and _har_header(head):
        return Match(Rank.STRUCTURE, "Tar header with Hailo member", "Hailo HAR", {"encoding": "har"})
    if _has_keys(head, b"name", b"net_params", b"layers"):
        return Match(Rank.STRUCTURE, "HN graph keys", "Hailo HN", {"encoding": "hn"})
    if sample.name.endswith(".metadata.json") and _has_keys(head, b"state", b"hn"):
        return Match(Rank.STRUCTURE, "HAR manifest keys", "Hailo manifest", {"encoding": "manifest"})
    if sample.suffix in (".hef", ".hn"):
        return Match(Rank.EXTENSION, f"extension {sample.suffix}", "Hailo", {"encoding": sample.suffix[1:]})
    return None


@pparse.parser_factory(MODULE)
def configure_pparser(encoding=None):
    class Parser(pparse.Parser):
        def __init__(self, source, id="hailo"):
            super().__init__(source, id, HailoState)

        @staticmethod
        def match_magic(cursor):
            return bytes(cursor.peek(4)) == MAGIC

        @staticmethod
        def match_extension(fname):
            return bool(fname and fname.lower().endswith((".hef", ".hn", ".har", ".metadata.json")))

        def make_root_node(self, parent=None):
            source = self.source()
            reader = source.open()
            name = source.name() or ""
            kind = encoding
            if kind is None:
                head = bytes(reader.peek(512))
                if head.startswith(MAGIC):
                    kind = "hef"
                elif _har_header(head) or name.endswith(".har"):
                    kind = "har"
                elif name.endswith(".metadata.json") or _has_keys(head, b"state", b"hn"):
                    kind = "manifest"
                elif head.lstrip().startswith(b"{") or name.endswith(".hn"):
                    kind = "hn"
                else:
                    kind = "hef"
            state = {"hef": Header, "har": Archive, "hn": Document, "manifest": Document}[kind]
            return self.new_node(parent, reader=reader, value={"format": kind}, state=state)

    return Parser


class HarContainer(TarContainer):
    def entries(self, extraction):
        result = extraction.results().get("hailo")
        if result is not None and result._value.get("format") == "har":
            yield from super().entries(extraction)


def register(registry):
    registry.register_parser(
        MODULE,
        configure_pparser,
        ParserInfo(
            MODULE,
            probe=probe,
            container=HarContainer(),
            label="Hailo",
            supersedes=("thirdparty.pparse.lazy.tar", "thirdparty.pparse.lazy.json"),
            default_load=LoadPolicy("depth", max_depth=64),
            partial_ok=True,
        ),
    )
    registry.register_type(HailoState)
