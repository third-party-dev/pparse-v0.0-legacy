"""ML.NET ZIP repositories, Model.key streams, and DataView schema members."""

from dataclasses import replace
import struct

import thirdparty.pparse.lib as pparse
from thirdparty.pparse.lazy.zip.container import ZipContainer, central_directory_names, local_header_names
from thirdparty.pparse.lib.container import EntryDesc
from thirdparty.pparse.lib.identify import PROBE_HEAD, PROBE_TAIL, LoadPolicy, Match, ParserInfo, Rank

from .meta import EMBEDDED, IDV_MAGIC, MODEL_MAGIC, MODULE, ZIP_MAGIC, ZIP_ROOTS, path_name
from .state import MlnetState, Start


@pparse.parser_factory(MODULE)
def configure_pparser(encoding=None):
    class Parser(pparse.Parser):
        def __init__(self, source, id="mlnet"):
            super().__init__(source, id, MlnetState)
            self.encoding = encoding

        @staticmethod
        def match_extension(fname):
            return bool(fname and fname.lower().endswith((".mlnet", ".idv")))

        @staticmethod
        def match_magic(cursor):
            return bytes(cursor.peek(8)) in (MODEL_MAGIC, IDV_MAGIC)

        def make_root_node(self, parent=None):
            return self.new_node(parent, reader=self.source().open(), value={}, state=Start)

    return Parser


def _version(value, words):
    return ".".join(str(value >> shift & 0xFFFF) for shift in range(16 * (words - 1), -1, -16))


def probe(sample):
    head = bytes(sample.head[:4096])
    if head.startswith(MODEL_MAGIC):
        version = f" v{_version(int.from_bytes(head[8:12], 'little'), 2)}" if len(head) >= 12 else ""
        return Match(Rank.MAGIC, f"ML.NET Model.key{version}", "ML.NET component", {"encoding": "model"})
    if head.startswith(IDV_MAGIC):
        version = f" v{_version(int.from_bytes(head[8:16], 'little'), 4)}" if len(head) >= 16 else ""
        return Match(Rank.MAGIC, f"ML.NET IDV{version}", "ML.NET IDV", {"encoding": "idv"})
    if head.startswith(ZIP_MAGIC):

        def directory_read(offset, length):
            if sample.read_at is not None and length <= 65536:
                return sample.read_at(offset, length)
            return b""

        names = central_directory_names(replace(sample, read_at=directory_read))
        if names is not None:
            if ZIP_ROOTS.intersection(map(path_name, names)):
                return Match(
                    Rank.STRUCTURE,
                    "ZIP directory has an ML.NET Model.key root",
                    "ML.NET archive",
                    {"encoding": "archive"},
                )
            return None
        names = set(map(path_name, local_header_names(head[:1024])))
        if "TrainingInfo/Version.txt" in names and (sample.suffix == ".mlnet" or ZIP_ROOTS.intersection(names)):
            return Match(Rank.MAGIC, "partial ZIP with ML.NET members", "ML.NET archive", {"encoding": "archive"})
    name = path_name(sample.name).rsplit("/", 1)[-1]
    if name in EMBEDDED and len(head) >= 4 and sample.container in (MODULE, "thirdparty.pparse.lazy.zip"):
        (length,) = struct.unpack_from("<i", head)
        if length > 0 and sample.size == length + 4:
            return Match(
                Rank.STRUCTURE,
                "ML.NET side-stream byte-array length",
                "ML.NET embedded model",
                {"encoding": "embedded"},
            )
    if sample.suffix == ".mlnet":
        return Match(Rank.EXTENSION, "extension .mlnet", "ML.NET archive", {"encoding": "archive"})
    return None


class MlnetContainer(ZipContainer):
    """Expose repository members and framed ONNX/GraphDef payloads to the scanner."""

    def entries(self, extraction):
        if bytes(extraction.open().peek(4)) == ZIP_MAGIC:
            seen = {}
            for entry in super().entries(extraction):
                member = path_name(entry.key.name)
                if member.endswith("/"):
                    continue
                path = f"{extraction.name()}/{member}"
                previous = seen.get(path, 0)
                seen[path] = previous + 1
                yield replace(entry, name=member.rsplit("/", 1)[-1], path=f"{path}#{previous}" if previous else path)
            return
        root = extraction.results().get("mlnet")
        if root is not None and root.is_complete() and root.value.get("format") == "embedded":
            child = extraction.children()[root.value["child"]]
            yield EntryDesc(child.name(), f"{extraction.name()}/{child.name()}", child.open().final_length(), key=child)

    def sample(self, extraction, entry, head=PROBE_HEAD, tail=PROBE_TAIL):
        if isinstance(entry.key, pparse.Extraction):
            from thirdparty.pparse.lib.identify import ProbeInput

            return ProbeInput(
                entry.name,
                entry.path,
                entry.size,
                bytes(entry.key.open().peek(min(head, entry.size))),
                container=MODULE,
            )
        return super().sample(extraction, entry, head, tail)

    def read(self, extraction, entry, max_bytes):
        if isinstance(entry.key, pparse.Extraction):
            if entry.size > max_bytes:
                raise ValueError(f"{entry.path} exceeds limit {max_bytes}")
            pparse.memory.admit(entry.size, "ML.NET embedded model")
            return entry.key.open().peek(entry.size)
        return super().read(extraction, entry, max_bytes)

    def open_entry(self, extraction, entry):
        if isinstance(entry.key, pparse.Extraction):
            return entry.key
        return super().open_entry(extraction, entry)


INFO = ParserInfo(
    MODULE,
    probe=probe,
    label="ML.NET",
    container=MlnetContainer(),
    supersedes=("thirdparty.pparse.lazy.zip",),
    default_load=LoadPolicy("full", max_nodes=1_000_000),
)


def register(registry):
    registry.register_parser(MODULE, configure_pparser, INFO)
    registry.register_type(MlnetState)
