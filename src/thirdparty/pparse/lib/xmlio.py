"""XML serialization of pparse extraction trees (Plan 2).

``save_xml(extraction, dest)`` writes everything reachable from a root
``Extraction`` -- child extractions and their provenance, parsers and their
options, result node trees, values and (optionally) parser contexts -- to one
XML document. ``load_xml(src)`` rebuilds the tree, possibly on another machine,
so parsing can continue.

The document is an index into the data, not a copy of it: bulk bytes are never
embedded, and nodes that can re-parse themselves are written unloaded when
their values are expensive.

Document layout::

    <pparse version="1" generator="thirdparty.pparse">
      <extraction id="e0" type="BytesExtraction" name="...">
        <datasource type="FileData|FileMmapData|HttpCachedData|BytesIoData|Slice|Derived|File" .../>
        <reader kind="range" start="0" length="N" pos="0"/>
        <parser id="p0" key="json" module="thirdparty.pparse.lazy.json" format_version="1">
          <options type="map">...</options>
        </parser>
        <children> <extraction .../> ... </children>
      </extraction>
      <results>
        <result extraction="e0" key="json" parser="p0"> <node id="n0" .../> </result>
        <result extraction="e1" key="zip" parser="p1" root="n7"/>
      </results>
      <detached> <node .../> </detached>   (only for parents referenced but not otherwise reachable)
    </pparse>

Extractions and parsers are written before any node, so nodes only ever refer
back to them. Node and container ``ref``s always point backwards in document
order; ``parent="nX"`` (cross-boundary parents) is the only forward reference
and is resolved after the whole document is read.

Both directions stream: the writer emits as it walks (no in-memory document),
and the reader consumes ``XMLPullParser`` events in document order and
discards elements as soon as they are consumed.
"""

from __future__ import annotations

import base64
import gzip
import io
import json
import logging
import math
import os
import struct
import zlib
import xml.etree.ElementTree as ET
from collections import OrderedDict, deque
from dataclasses import dataclass, field
from typing import IO, Any, Callable, Deque, Dict, Iterator, List, Optional, Tuple, Union

from thirdparty.pparse.steps import Steps
from thirdparty.pparse.steps import drive as _drive

from . import constants
from .container import DirectoryExtraction, GroupExtraction
from .data import BytesIoData, Data, DerivedData, FileData, FileMmapData, HttpCachedData, LazyFileData, SplicedData
from .constants import AGAIN, ASCEND, NEXT
from .exceptions import EndOfDataException
from .extraction import BytesExtraction, Extraction
from .node import UNLOADED_VALUE, Node
from .node_context import InitSnapshot, NodeContext, state_is_resumable, state_xml_fields, state_xml_restore
from .plain import annotated_types, key_label
from .provenance import Derived, File, Provenance, Root, Slice, Spliced
from .reader import Cursor, Range, Reader
from .registry import RegistryError, TypeRegistry, default_registry

log = logging.getLogger(__name__)

FORMAT_VERSION = 3  # highest version read; documents use the lowest version whose features they need
# <context pending="...">: what the node's last state step returned, when Node.load() had
# not acted on it yet (it was waiting for a queued child). Absent: nothing pending.
_PENDING_NAMES = {NEXT: "next", ASCEND: "ascend"}
_PENDING_VALUES = {name: result for result, name in _PENDING_NAMES.items()}

V2_FEATURES = (
    "DirectoryExtraction, GroupExtraction, LazyFileData and Spliced data sources, "
    "Derived recipes other than zip-inflate/zip-stored"
)
V1_RECIPES = ("zip-inflate", "zip-stored")  # the only Derived recipes a version-1 reader knows
V3_FEATURES = 'pending lengths (size/length="pending": Derived outputs and open-ended ranges)'
PENDING = "pending"


def _extra_json(extra: Dict[str, Any]) -> Optional[str]:
    """Checkpoint specifics other than the gzip member keys, as JSON (``None`` if there are none)."""
    rest = {k: v for k, v in sorted(extra.items()) if k not in ("member", "member_out", "start")}
    return json.dumps(rest, separators=(",", ":")) if rest else None


def _len_out(length: Optional[int]) -> Any:
    """An XML length attribute value: the number, or ``"pending"`` when not known yet."""
    return PENDING if length is None else length


def _json_params(params: Optional[dict]) -> Optional[str]:
    """Codec parameters as compact JSON (sorted keys, so a document is stable)."""
    import json

    return None if not params else json.dumps(params, sort_keys=True, separators=(",", ":"))


def _params_in(text: Optional[str], label: str) -> Optional[dict]:
    import json

    if text is None:
        return None
    try:
        params = json.loads(text)
    except ValueError as e:
        raise XmlImportError(f"{label}: codec params are not JSON ({e})") from None
    if not isinstance(params, dict):
        raise XmlImportError(f"{label}: codec params must be a JSON object")
    return params


def _len_in(text: str) -> Optional[int]:
    """Parse a length attribute written by ``_len_out``."""
    return None if text == PENDING else int(text)

# At index fidelity, strings/bytes/sequences longer than this are "expensive", and so is a
# re-parseable node whose value costs more than INDEX_COST_BUDGET (roughly: leaves).
INDEX_CHEAP_MAX = 256
INDEX_COST_BUDGET = 1024

# Parser options that name host files (Plan 2 §5 "Schema options and portability").
HOST_PATH_OPTIONS = ("pb_path", "json_schema_path")

FIDELITIES = ("index", "values", "resume")


# Default for ``ExportOptions.indent_max``: indentation stops growing at this many levels.
XML_INDENT_MAX = 256

_NESTED: Any = object()  # returned by XmlReader._read_leaf for a value element that has child elements


def _safe_repr(value: Any) -> str:
    """``repr(value)`` for messages; a value nested too deeply for ``repr`` is named by its type."""
    try:
        return repr(value)
    except RecursionError:
        return f"<{type(value).__name__}: too deeply nested to show>"


# ----- errors -----


class XmlError(Exception):
    """Base class for XML serialization errors."""


class XmlExportError(XmlError):
    """The tree contains state that cannot be exported."""


class XmlImportError(XmlError):
    """The document is malformed, refers to unknown names, or cannot be resolved."""


class XmlVerifyError(XmlImportError):
    """A data source does not match the length/hash recorded in the document."""


class XmlSecurityError(XmlImportError):
    """The document contains constructs that are refused (DTDs, entity declarations)."""


# ----- options -----


@dataclass
class ExportOptions:
    """Options for ``save_xml``.

    Attributes:
        fidelity: ``"index"`` (offsets, cheap values), ``"values"`` (all loaded
            values) or ``"resume"`` (values plus parser contexts).
        inline_buffer_max: Largest buffer/bytes value embedded inline. Defaults
            to ``constants.INLINE_BUFFER_MAX`` at export time.
        verify: Hash recorded for file/HTTP sources: ``"sampled"`` or ``"full"``.
        hash_chunk: Hash window/read size.
        hash_samples: Number of interior windows for ``"sampled"``.
        relative_to: Directory ``rel=`` paths are relative to (default: the
            directory of the output file).
        compress: gzip the output (default: when the path ends with ``.gz``).
        checkpoints: Decoder checkpoints of derived streams (PLAN-checkpoints-2-deflate §7):
            ``"full"`` (boundaries, windows and the frontier), ``"boundaries"`` (no windows)
            or ``"none"`` (only the frontier, which resume needs).
        checkpoint_inline_max: Budget for encoded checkpoint windows in one document;
            past it, windows are dropped from the largest streams first.
        indent_max: Deepest indentation, in levels of two spaces. Elements nested
            deeper than this stay at that column, so the size of a document grows
            with the number of elements and not with the square of the nesting
            depth. ``None``: no limit (every level is indented). ``0``: no
            indentation (one element per line, at column 0). The setting changes
            white space between elements only; documents load the same.
    """

    fidelity: str = "values"
    inline_buffer_max: Optional[int] = None
    verify: str = "sampled"
    hash_chunk: int = 1 << 20
    hash_samples: int = 16
    relative_to: Optional[str] = None
    compress: Optional[bool] = None
    checkpoints: str = "full"
    checkpoint_inline_max: int = 64 << 20
    indent_max: Optional[int] = XML_INDENT_MAX


@dataclass
class ImportOptions:
    """Options for ``load_xml``.

    Attributes:
        registry: Allow-list of parsers and classes (default: built-ins).
        path_map: ``{old_prefix: new_prefix}`` rewrites for recorded paths.
        search_dirs: Extra directories to look for files in.
        verify: ``"hash"`` (length + recorded hash), ``"length"`` or ``"none"``.
        allow_append: Accept sources longer than recorded if the recorded prefix
            verifies (resume a parse that stopped on a truncated file).
        http_session: Session object used to re-open ``HttpCachedData`` sources.
    """

    registry: Optional[TypeRegistry] = None
    path_map: Dict[str, str] = field(default_factory=dict)
    search_dirs: List[str] = field(default_factory=list)
    verify: str = "hash"
    allow_append: bool = False
    http_session: Any = None


# ----- small helpers -----
def _xml_legal(text: str) -> bool:
    """Return whether ``text`` survives an XML 1.0 round trip as element/attribute text."""
    for ch in text:
        o = ord(ch)
        if o < 0x20 and ch not in "\t\n":
            return False  # (also excludes \r, which parsers normalize)
        if 0xD800 <= o <= 0xDFFF or o in (0xFFFE, 0xFFFF):
            return False
    return True


def _esc_text(text: str) -> str:
    return text.replace("&", "&amp;").replace("<", "&lt;").replace(">", "&gt;")


def _esc_attr(text: str) -> str:
    return (
        text.replace("&", "&amp;")
        .replace("<", "&lt;")
        .replace(">", "&gt;")
        .replace('"', "&quot;")
        .replace("\t", "&#9;")
        .replace("\n", "&#10;")
        .replace("\r", "&#13;")
    )


def _b64(data: bytes) -> str:
    return base64.b64encode(data).decode("ascii")


def _unb64(text: Optional[str]) -> bytes:
    return base64.b64decode((text or "").encode("ascii"), validate=False)


def _pack_pieces(pieces: List[Tuple[int, int, int]]) -> str:
    import struct as _struct
    import zlib as _zlib

    return _b64(_zlib.compress(b"".join(_struct.pack("<QQQ", *p) for p in pieces)))


def _unpack_pieces(text: Optional[str]) -> List[Tuple[int, int, int]]:
    import struct as _struct
    import zlib as _zlib

    try:
        raw = _zlib.decompress(_unb64(text))
    except (_zlib.error, ValueError) as e:
        raise XmlImportError(f"spliced pieces are not valid zlib+base64 ({e})") from None
    if len(raw) % 24:
        raise XmlImportError("spliced pieces are not a multiple of 24 bytes")
    return [_struct.unpack_from("<QQQ", raw, i) for i in range(0, len(raw), 24)]


def _set_key(value: Any) -> Tuple[str, str]:
    return (type(value).__name__, repr(value))


Attrs = List[Tuple[str, Any]]


def _needs_v3(extraction: Extraction) -> bool:
    if not isinstance(extraction, BytesExtraction):
        return False
    data = extraction.data()
    prov = extraction.provenance()
    return (
        (isinstance(data, DerivedData) and (data.length is None or data.source_length is None))
        or (isinstance(prov, Slice) and prov.length is None)
        or (isinstance(extraction._reader, Range) and extraction._reader.is_pending())
    )


def _needs_v2(extraction: Extraction) -> bool:
    if isinstance(extraction, (DirectoryExtraction, GroupExtraction)):
        return True
    data = extraction.data() if isinstance(extraction, BytesExtraction) else None
    if isinstance(data, DerivedData) and data.recipe not in V1_RECIPES:
        return True
    return isinstance(data, (LazyFileData, SplicedData))


class _Emitter:
    """Streaming, indented XML writer (no mixed content)."""


    def __init__(self, out: IO[str], indent_max: Optional[int] = None) -> None:
        self.out = out
        self.depth = 0
        self.indent_max = indent_max
        # Line starts ("\n" + indentation) by depth, up to the limit.
        self._pads: List[str] = ["\n"]


    def _pad(self) -> str:
        depth = self.depth
        if self.indent_max is not None and depth > self.indent_max:
            depth = self.indent_max
        pads = self._pads
        while len(pads) <= depth:
            pads.append(pads[-1] + "  ")
        return pads[depth]


    def _attrs(self, attrs: Attrs) -> str:
        return "".join(f' {k}="{_esc_attr(str(v))}"' for k, v in attrs if v is not None)


    def declaration(self) -> None:
        self.out.write('<?xml version="1.0" encoding="utf-8"?>')


    def start(self, tag: str, attrs: Attrs = ()) -> None:  # type: ignore[assignment]
        self.out.write(f"{self._pad()}<{tag}{self._attrs(list(attrs))}>")
        self.depth += 1


    def end(self, tag: str) -> None:
        self.depth -= 1
        self.out.write(f"{self._pad()}</{tag}>")


    def leaf(self, tag: str, attrs: Attrs = (), text: Optional[str] = None) -> None:  # type: ignore[assignment]
        a = self._attrs(list(attrs))
        if text is None or text == "":
            self.out.write(f"{self._pad()}<{tag}{a}/>")
        else:
            self.out.write(f"{self._pad()}<{tag}{a}>{_esc_text(text)}</{tag}>")


# =====================================================================================
# Writer
# =====================================================================================


class XmlWriter:
    """Writes one extraction tree as a pparse XML document.

    Args:
        out: Text stream to write to.
        options: Export options.
        registry: Registry used to name classes (default: built-ins).
        base_dir: Directory ``rel=`` paths are relative to.
    """


    def __init__(
        self,
        out: IO[str],
        options: Optional[ExportOptions] = None,
        registry: Optional[TypeRegistry] = None,
        base_dir: Optional[str] = None,
    ) -> None:
        self.options = options or ExportOptions()
        if self.options.fidelity not in FIDELITIES:
            raise ValueError(f"fidelity must be one of {FIDELITIES}")
        if self.options.verify not in ("sampled", "full"):
            raise ValueError("verify must be 'sampled' or 'full'")
        self.inline_max = (
            constants.INLINE_BUFFER_MAX if self.options.inline_buffer_max is None else self.options.inline_buffer_max
        )
        indent_max = self.options.indent_max
        if indent_max is not None and (isinstance(indent_max, bool) or not isinstance(indent_max, int) or indent_max < 0):
            raise ValueError("indent_max must be None, 0 or a positive integer")
        self.registry = registry or default_registry()
        self.base_dir = self.options.relative_to or base_dir
        self.em = _Emitter(out, indent_max)

        self._ids: Dict[int, str] = {}
        self._keep: List[Any] = []  # keeps objects alive so id() stays unique
        self._counters: Dict[str, int] = {}
        self._written: set = set()  # ids of objects fully written
        self._pending_parents: List[Node] = []
        self._extractions: List[Extraction] = []
        self._path: List[str] = []
        # (node, node's parser, node's extraction) for the node whose value/context is being written.
        self._node_stack: List[Tuple[Node, Any, Extraction]] = []


    # ----- ids -----
    def id_for(self, obj: Any, prefix: str) -> str:
        """Return ``obj``'s document id, assigning ``<prefix><n>`` on first use."""
        key = id(obj)
        if key not in self._ids:
            n = self._counters.get(prefix, 0)
            self._counters[prefix] = n + 1
            self._ids[key] = f"{prefix}{n}"
            self._keep.append(obj)
        return self._ids[key]


    def seen(self, obj: Any) -> Optional[str]:
        """Return ``obj``'s id if it has already been written in full."""
        return self._ids.get(id(obj)) if id(obj) in self._written else None


    def _fail(self, message: str) -> XmlExportError:
        where = "".join(self._path) or "<document>"
        return XmlExportError(f"{where}: {message}")


    # ----- document -----
    def write_document(self, root: Extraction) -> None:
        root = root.root()
        stack = [root]
        while stack:
            extraction = stack.pop()
            self._extractions.append(extraction)
            stack.extend(reversed(extraction.children()))

        self._cp_plans = self._checkpoint_plans()
        self.em.declaration()
        if self._cp_plans or any(_needs_v3(e) for e in self._extractions):
            version = 3
        else:
            version = 2 if any(_needs_v2(e) for e in self._extractions) else 1
        self.em.start("pparse", [("version", version), ("generator", "thirdparty.pparse")])
        _drive(self._write_extraction(root))

        self.em.start("results")
        for extraction in self._extractions:
            eid = self.id_for(extraction, "e")
            for key, node in extraction.results().items():
                if node is None:
                    continue
                parser = self._node_parser(node) or extraction.parsers().get(key)
                attrs: Attrs = [
                    ("extraction", eid),
                    ("key", key),
                    ("parser", self.id_for(parser, "p") if parser is not None else None),
                ]
                done = self.seen(node)
                if done is not None:
                    self.em.leaf("result", attrs + [("root", done)])
                    continue
                self.em.start("result", attrs)
                self._path = [f"{extraction.name()}[{key!r}]"]
                _drive(self._write_node(node, enclosing=None, parser=parser, extraction=extraction))
                self.em.end("result")
        self.em.end("results")

        pending = [n for n in self._pending_parents if id(n) not in self._written]
        if pending:
            self.em.start("detached")
            while pending:
                node = pending.pop(0)
                if id(node) in self._written:
                    continue
                self._path = ["<detached>"]
                _drive(self._write_node(node, enclosing=None, parser=None, extraction=None))
                pending.extend(n for n in self._pending_parents if id(n) not in self._written and n not in pending)
            self.em.end("detached")

        self.em.end("pparse")
        self.em.out.write("\n")


    # ----- checkpoints (PLAN-checkpoints-2-deflate §7) -----
    def _checkpoint_plans(self) -> Dict[int, Any]:
        """Save plans for every derived stream's checkpoint index, with the per-document budget applied."""
        from .checkpoints import apply_budget, save_plan

        plans: Dict[int, Any] = {}
        for extraction in self._extractions:
            data = extraction.data() if isinstance(extraction, BytesExtraction) else None
            if not isinstance(data, DerivedData) or id(data) in plans:
                continue
            if data.length is not None and data.length <= self.inline_max:
                continue  # written inline: nothing to restore
            idx = data.checkpoint_index()
            if idx is None:
                continue
            plan = save_plan(idx, data.policy, self.options.checkpoints, data.known_length())
            if plan is not None:
                plans[id(data)] = plan
        apply_budget(list(plans.values()), self.options.checkpoint_inline_max)
        return plans


    def _write_checkpoints(self, plan: Any) -> None:
        idx = plan.index
        self.em.start(
            "checkpoints",
            [
                ("codec", idx.codec),
                ("spacing", plan.spacing),
                ("complete", "true" if idx.complete else "false"),
                ("out_length", _len_out(idx.out_length)),
                ("dropped", plan.dropped),
                ("persist", "true" if idx.persist else None),
                ("min_stream", idx.policy.min_stream if idx.persist and idx.policy else None),
                ("max_windows", idx.policy.max_windows if idx.persist and idx.policy else None),
                ("pins", " ".join(str(t) for t in sorted(idx.pin_targets)) or None),
            ],
        )
        if plan.boundaries and idx.boundaries:
            pairs = b"".join(struct.pack("<QQ", b, o) for b, o in idx.boundaries)
            self.em.leaf("boundaries", [("count", len(idx.boundaries)), ("encoding", "u64le-pairs+zlib+base64")], _b64(zlib.compress(pairs)))
        if plan.boundaries and idx.members:
            triples = [(i, byte, out) for i, (byte, out) in sorted(idx.members.items())]
            self.em.leaf("members", [("count", len(triples)), ("encoding", "u64le-triples+zlib+base64")], _pack_pieces(triples))
        if plan.boundaries and idx.member_ends:
            ends = b"".join(struct.pack("<QQ", i, byte) for i, byte in sorted(idx.member_ends.items()))
            self.em.leaf("member_ends", [("count", len(idx.member_ends)), ("encoding", "u64le-pairs+zlib+base64")], _b64(zlib.compress(ends)))
        for cp in plan.windows:
            self._write_checkpoint("checkpoint", cp, plan.encoded[cp.in_bit])
        if idx.frontier is not None:
            from .checkpoints import encode_window

            self._write_checkpoint("frontier", idx.frontier, encode_window(idx.frontier.window))
        self.em.end("checkpoints")


    def _write_checkpoint(self, tag: str, cp: Any, encoded: str) -> None:
        attrs: Attrs = [
            ("in_bit", cp.in_bit),
            ("out", cp.out),
            ("verify", cp.verify.hex() or None),
            ("verify_len", cp.verify_len or None),
            ("pinned", "true" if cp.pinned else None),
            ("member", cp.extra.get("member")),
            ("member_out", cp.extra.get("member_out")),
            ("start", "true" if cp.member_start else None),
            ("extra", _extra_json(cp.extra)),
        ]
        if not cp.window:
            self.em.leaf(tag, attrs)
            return
        self.em.start(tag, attrs)
        self.em.leaf("window", [("encoding", "zlib+base64")], encoded)
        self.em.end(tag)


    # ----- extractions, data, parsers -----
    def _write_extraction(self, extraction: Extraction) -> Steps:
        if isinstance(extraction, DirectoryExtraction):
            type_name = "DirectoryExtraction"
        elif isinstance(extraction, GroupExtraction):
            type_name = "GroupExtraction"
        elif isinstance(extraction, BytesExtraction):
            type_name = "BytesExtraction"
        else:
            raise XmlExportError(f"cannot export extraction type {type(extraction).__name__}")
        self.em.start(
            "extraction",
            [
                ("id", self.id_for(extraction, "e")),
                ("type", type_name),
                ("name", extraction.name()),
            ],
        )
        if isinstance(extraction, DirectoryExtraction):
            self.em.start("datasource", [("type", "Directory")])
            self._write_path(extraction.path(), self.base_dir)
            self.em.end("datasource")
        elif isinstance(extraction, GroupExtraction):
            self.em.start("datasource", [("type", "Group"), ("anchor", self.id_for(extraction.anchor(), "e"))])
            for role, member in extraction.members().items():
                self.em.leaf("member", [("role", role), ("ref", self.id_for(member, "e"))])
            self.em.end("datasource")
            self.em.leaf("reader", self._reader_attrs(extraction._reader, with_pos=True))
        else:
            self._write_datasource(extraction)
            self.em.leaf("reader", self._reader_attrs(extraction._reader, with_pos=True))
        for key, parser in extraction.parsers().items():
            if parser is not None:
                self._write_parser(key, parser)
        children = extraction.children()
        if children:
            self.em.start("children")
            for child in children:
                yield self._write_extraction(child)
            self.em.end("children")
        self.em.end("extraction")


    def _reader_attrs(self, reader: Reader, with_pos: bool) -> Attrs:
        if isinstance(reader, Range):
            attrs: Attrs = [("kind", "range"), ("start", reader.start()), ("length", _len_out(reader.final_length()))]
        else:
            attrs = [("kind", "cursor")]
        if with_pos:
            attrs.append(("pos", reader.tell()))
        return attrs


    def _verify_attrs(self, data: Data) -> Tuple[Attrs, str]:
        opts = self.options
        length = data.length
        if opts.verify == "full":
            digest = data.digest("sha256", chunk=opts.hash_chunk, length=length)
            return [("length", length), ("algo", "sha256"), ("chunk", opts.hash_chunk)], digest
        digest = data.digest("sha256-sampled", chunk=opts.hash_chunk, samples=opts.hash_samples, length=length)
        return [
            ("length", length),
            ("algo", "sha256-sampled"),
            ("chunk", opts.hash_chunk),
            ("samples", opts.hash_samples),
        ], digest


    def _write_path(self, path: str, relative_to_dir: Optional[str]) -> None:
        abs_path = os.path.abspath(path)
        rel = None
        if relative_to_dir:
            try:
                rel = os.path.relpath(abs_path, relative_to_dir)
            except ValueError:  # different drives (windows)
                rel = None
        kind = "windows" if os.name == "nt" else "posix"
        self.em.leaf("path", [("kind", kind), ("rel", rel)], abs_path)


    def _write_verify(self, data: Data) -> None:
        attrs, digest = self._verify_attrs(data)
        self.em.leaf("verify", attrs, digest)


    def _write_datasource(self, extraction: BytesExtraction) -> None:
        prov = extraction.provenance()
        data = extraction.data()

        if isinstance(prov, Slice):
            self.em.leaf(
                "datasource",
                [
                    ("type", "Slice"),
                    ("of", self.id_for(prov.parent(), "e")),
                    ("offset", prov.offset),
                    ("length", _len_out(prov.length)),
                ],
            )
            return

        if isinstance(prov, Spliced):
            parent = prov.parent()
            self.em.start(
                "datasource",
                [
                    ("type", "Spliced"),
                    ("of", self.id_for(parent, "e") if parent is not None else None),
                    ("size", data.length),
                    ("complete", "true" if data.complete else "false"),
                ],
            )
            self.em.leaf("pieces", [("encoding", "u64le-triples+zlib+base64")], _pack_pieces(data.pieces))
            self.em.end("datasource")
            return

        if isinstance(prov, Derived):
            attrs: Attrs = [
                ("type", "Derived"),
                ("recipe", prov.recipe),
                ("of", self.id_for(prov.parent(), "e")),
                ("offset", prov.offset),
                ("length", _len_out(prov.length)),
                ("size", _len_out(data.length)),
                ("crc32", prov.crc32),
                ("params", _json_params(data.params)),
            ]
            plan = self._cp_plans.get(id(data))
            inline = None
            if data.length is not None and data.length <= self.inline_max:
                try:
                    inline = self._buffer_bytes(data)
                except EndOfDataException:
                    inline = None  # its source is cut short: keep the recipe, it decodes once the data is there
            if inline is not None:
                self.em.start("datasource", attrs)
                self.em.leaf("inline", [("encoding", "base64")], _b64(inline))
                self.em.end("datasource")
            elif plan is not None:
                self.em.start("datasource", attrs)
                self._write_checkpoints(plan)
                self.em.end("datasource")
            else:
                self.em.leaf("datasource", attrs)
            return

        if isinstance(prov, File):
            parent = prov.parent()
            rel_dir = None
            if parent is not None and parent.data() is not None and hasattr(parent.data(), "path"):
                rel_dir = os.path.dirname(os.path.abspath(parent.data().path()))
            self.em.start(
                "datasource",
                [
                    ("type", "File"),
                    ("data", type(data).__name__),
                    ("relative_to", self.id_for(parent, "e") if parent is not None else None),
                ],
            )
            self._write_path(prov.path, rel_dir or self.base_dir)
            self._write_verify(data)
            self.em.end("datasource")
            return

        if not isinstance(prov, Root):
            raise XmlExportError(f"extraction {extraction.name()!r} has unknown provenance {prov!r}")

        if isinstance(data, (FileData, FileMmapData, LazyFileData)):
            self.em.start(
                "datasource", [("type", "LazyFile" if isinstance(data, LazyFileData) else type(data).__name__)]
            )
            self._write_path(data.path(), self.base_dir)
            self._write_verify(data)
            self.em.end("datasource")
        elif isinstance(data, HttpCachedData):
            self.em.start(
                "datasource",
                [
                    ("type", "HttpCachedData"),
                    ("url", data.url),
                    ("chunk_size", data.chunk_size),
                    ("chunk_max_count", data.chunk_max_count),
                    ("etag", data.etag),
                    ("last_modified", data.last_modified),
                ],
            )
            self._write_verify(data)
            self.em.end("datasource")
        elif isinstance(data, (BytesIoData, DerivedData)):
            raw = self._buffer_bytes(data)
            if len(raw) > self.inline_max:
                raise XmlExportError(
                    f"extraction {extraction.name()!r} is an in-memory buffer of {len(raw)} bytes "
                    f"(> inline_buffer_max {self.inline_max}) with no recipe to rebuild it"
                )
            self.em.start("datasource", [("type", "BytesIoData"), ("length", len(raw))])
            self.em.leaf("inline", [("encoding", "base64")], _b64(raw))
            self.em.end("datasource")
        else:
            raise XmlExportError(f"extraction {extraction.name()!r}: cannot export data type {type(data).__name__}")


    @staticmethod
    def _buffer_bytes(data: Data) -> bytes:
        if isinstance(data, (BytesIoData, DerivedData)):
            return data.buffer().getvalue()
        return data.open(0).peek(data.length)


    def _write_parser(self, key: str, parser: Any) -> None:
        module = parser.module()
        options = parser.options()
        for name in HOST_PATH_OPTIONS:
            if name in options:
                log.warning(
                    "parser %s option %s=%r is a host file path; the document depends on that file "
                    "(prefer pkg_namespace/relative_path)",
                    module,
                    name,
                    options[name],
                )
        self.em.start(
            "parser",
            [
                ("id", self.id_for(parser, "p")),
                ("key", key),
                ("module", module),
                (
                    "format_version",
                    getattr(type(parser), "_pparse_format_version", None)
                    or self.registry.parser_format_version(module),
                ),
            ],
        )
        self._path = [f"<parser {module}>.options"]
        step = self._write_value("options", options, track=False)
        if step is not None:
            _drive(step)
        self.em.end("parser")


    # ----- nodes -----
    @staticmethod
    def _node_parser(node: Node) -> Any:
        return node._ctx.parser() if node._ctx is not None else None


    def _node_snapshot(self, node: Node) -> Optional[InitSnapshot]:
        """The snapshot a node can restart from (captured, or its current state if never started)."""
        ctx = node._ctx
        if ctx is None:
            return None
        if ctx._init_snapshot is not None:
            return ctx._init_snapshot
        if ctx._state_stack and not ctx._done:
            return ctx._current_as_init(node)
        return None


    def _extraction_for(self, node: Node, parser: Any, extraction: Optional[Extraction]) -> Extraction:
        data = node._reader.data()
        candidates = []
        if parser is not None:
            candidates.append(parser.source())
        if extraction is not None:
            candidates.append(extraction)
        candidates.extend(self._extractions)
        for candidate in candidates:
            if isinstance(candidate, BytesExtraction) and candidate.data() is data:
                return candidate
        raise self._fail("node reads data that belongs to no exported extraction")


    def _write_node(self, node: Node, enclosing: Optional[Node], parser: Any, extraction: Optional[Extraction]) -> Steps:
        nid = self.id_for(node, "n")
        self._written.add(id(node))
        ctx = node._ctx
        node_parser = self._node_parser(node)
        attrs: Attrs = [("id", nid)]

        if type(node) is not Node:
            attrs.append(("class", self._name_of(type(node))))
        if ctx is not None and type(ctx) is not NodeContext:
            attrs.append(("ctx", self._name_of(type(ctx))))
        if node_parser is not None and node_parser is not parser:
            attrs.append(("parser", self.id_for(node_parser, "p")))
            parser = node_parser
        node_extraction = self._extraction_for(node, parser, extraction)
        # Mirror the reader: parser= sets the extraction; otherwise inherit it.
        if any(k == "parser" for k, _ in attrs):
            default_extraction = parser.source()
        elif extraction is not None:
            default_extraction = extraction
        else:
            default_extraction = parser.source() if parser is not None else None
        if node_extraction is not default_extraction:
            attrs.append(("ex", self.id_for(node_extraction, "e")))

        if ctx is None:
            attrs.append(("synthetic", "1"))
        else:
            ctx_parent = ctx._parent
            if ctx_parent is not enclosing:
                if ctx_parent is None:
                    attrs.append(("parent", ""))
                else:
                    attrs.append(("parent", self.id_for(ctx_parent, "n")))
                    if id(ctx_parent) not in self._written:
                        self._pending_parents.append(ctx_parent)

        reader = node._reader
        attrs.append(("offset", reader.tell()))
        if isinstance(reader, Range):
            if reader.start() != reader.tell():
                attrs.append(("start", reader.start()))
            attrs.append(("length", _len_out(reader.final_length())))

        snapshot = self._node_snapshot(node)
        fidelity = self.options.fidelity
        value = node._value

        # Contexts (resume fidelity), and whether the node restarts instead of resuming.
        write_context = False
        restart = False
        if ctx is not None and fidelity == "resume" and ctx._state_stack:
            if all(state_is_resumable(s) for s in ctx._state_stack) or ctx._done:
                write_context = True
            else:
                restart = snapshot is not None

        # Re-parseable nodes are written unloaded when they are still in progress
        # (they restart) or their value is expensive (keeps import lazy).
        unload = value is UNLOADED_VALUE or restart
        if not unload and snapshot is not None and ctx is not None:
            if write_context:
                # Finished nodes still drop expensive values; import restarts them.
                unload = ctx._done and self._expensive(value)
            else:
                unload = not ctx._done or self._expensive(value)

        self._node_stack.append((node, parser, node_extraction))
        self._path.append(f".<node@{reader.tell()}>")
        try:
            self.em.start("node", attrs)
            if not unload:
                step = self._write_value("value", value)
                if step is not None:
                    yield step
            if snapshot is not None:
                yield self._write_snapshot(ctx, snapshot)
            if write_context:
                yield self._write_context(node)
            self.em.end("node")
        finally:
            self._path.pop()
            self._node_stack.pop()


    def _name_of(self, cls: type) -> str:
        try:
            return self.registry.name_of(cls)
        except RegistryError:
            raise self._fail(f"class {cls.__module__}.{cls.__qualname__} is not registered") from None


    def _expensive(self, value: Any) -> bool:
        """Whether a re-parseable node's value is too costly to embed at this fidelity.

        - ``values``: bulk data only -- ``BytesIO`` buffers, bytes/strings longer
          than ``inline_buffer_max``, and sequences of more than
          ``inline_buffer_max // 8`` elements.
        - ``index``: anything beyond a small total budget (``INDEX_COST_BUDGET``).

        Descends into synthetic nodes (their values are part of this value: they
        cannot be re-parsed on their own). Child nodes with contexts are structure,
        not cost: they are judged on their own, so containers keep their child nodes.
        """
        index = self.options.fidelity == "index"
        text_max = INDEX_CHEAP_MAX if index else self.inline_max
        seq_max = INDEX_CHEAP_MAX if index else max(1, self.inline_max // 8)
        cost = 0
        stack = [value]
        seen: set = set()
        while stack:
            v = stack.pop()
            if isinstance(v, Node):
                if v._ctx is None and id(v) not in seen:
                    seen.add(id(v))
                    stack.append(v._value)
                continue
            if isinstance(v, io.BytesIO):
                return True
            if isinstance(v, (bytes, bytearray, str)):
                if len(v) > text_max:
                    return True
                cost += 1 + len(v) // 64
            elif isinstance(v, (list, tuple, set, frozenset, dict)):
                if id(v) in seen:
                    continue
                seen.add(id(v))
                items = list(v.values()) if isinstance(v, dict) else list(v)
                leaves = sum(1 for item in items if not (isinstance(item, Node) and item._ctx is not None))
                if leaves > seq_max:
                    return True
                cost += leaves
                if isinstance(v, dict):
                    stack.extend(v.keys())
                stack.extend(items)
            else:
                cost += 1
            if index and cost > INDEX_COST_BUDGET:
                return True
        return False


    def _write_states(self, states: List[Tuple[str, Dict[str, Any]]]) -> Steps:
        self.em.start("states")
        for name, fields in states:
            if fields:
                self.em.start("state", [("name", name)])
                step = self._write_value("fields", fields, track=False)
                if step is not None:
                    yield step
                self.em.end("state")
            else:
                self.em.leaf("state", [("name", name)])
        self.em.end("states")


    def _encode_fields(self, ctx: NodeContext, fields: Dict[str, Any]) -> Dict[str, Any]:
        try:
            return {name: ctx._xml_encode_field(name, value) for name, value in fields.items()}
        except (TypeError, KeyError) as e:
            raise self._fail(f"cannot encode context field: {e}") from None


    def _write_snapshot(self, ctx: NodeContext, snap: InitSnapshot) -> Steps:
        attrs: Attrs = [("pos", snap.pos), ("start", snap.start), ("end", snap.end), ("field_start", snap.field_start)]
        for prefix, bounds in (("r", snap.reader), ("nr", snap.node_reader)):
            if bounds is not None:
                kind, start, length = bounds
                attrs.append((f"{prefix}kind", kind))
                if kind == "range":
                    attrs += [(f"{prefix}start", start), (f"{prefix}length", _len_out(length))]
        self.em.start("init", attrs)
        yield self._write_states([(cls.__name__, fields) for cls, fields in snap.states])
        step = self._write_value("fields", self._encode_fields(ctx, snap.fields), track=False)
        if step is not None:
            yield step
        if snap.value is not UNLOADED_VALUE:
            step = self._write_value("value", snap.value)
            if step is not None:
                yield step
        self.em.end("init")


    def _write_context(self, node: Node) -> Steps:
        ctx = node._ctx
        assert ctx is not None
        self.em.start(
            "context",
            [
                ("pos", ctx.tell()),
                ("start", ctx._start),
                ("end", ctx._end),
                ("field_start", ctx._field_start),
                ("done", "1" if ctx._done else None),
                ("pending", None if ctx._done else _PENDING_NAMES.get(ctx._step_result)),
                # Only matters while the node waits in its parent's queue.
                ("required", "1" if ctx._required and not ctx._done else None),
            ],
        )
        self.em.leaf("reader", self._reader_attrs(ctx._reader, with_pos=False))
        yield self._write_states([(type(s).__name__, state_xml_fields(s)) for s in ctx._state_stack])
        try:
            fields = ctx._xml_fields()  # already ref-encoded
        except (TypeError, KeyError) as e:
            raise self._fail(f"cannot encode context field: {e}") from None
        step = self._write_value("fields", fields, track=False)
        if step is not None:
            yield step
        step = self._write_value("descendants", list(ctx._descendants), track=False)
        if step is not None:
            yield step
        self.em.end("context")


    # ----- value codec -----
    def _write_value(self, tag: str, value: Any, attrs: Optional[Attrs] = None, track: bool = True) -> Optional[Steps]:
        """Write ``value`` as element ``tag`` (``<value>``, ``<entry>``, ``<options>``, ...).

        ``track=False`` writes a top-level wrapper container (options, field maps)
        by value, without an id; containers nested inside it are still tracked.

        Returns:
            ``None`` when the element has been written (scalars, bytes, references,
            empty containers). Otherwise the steps that write it, started but not
            run: the caller must ``yield`` them (or pass them to ``_drive``)
            before it writes anything else.
        """
        attrs = list(attrs or [])
        t = type(value)

        if value is None:
            self.em.leaf(tag, attrs + [("type", "none")])
        elif t is bool:
            self.em.leaf(tag, attrs + [("type", "bool")], "true" if value else "false")
        elif t is int:
            self.em.leaf(tag, attrs + [("type", "int")], str(value))
        elif t is float:
            text = repr(value) if not (math.isnan(value) or math.isinf(value)) else str(value)
            self.em.leaf(tag, attrs + [("type", "float"), ("hex", value.hex())], text)
        elif t is str:
            if _xml_legal(value):
                self.em.leaf(tag, attrs + [("type", "str")], value)
            else:
                raw = value.encode("utf-8", "surrogatepass")
                self.em.leaf(tag, attrs + [("type", "str"), ("encoding", "base64")], _b64(raw))
        elif t is bytes:
            self._write_bytes(tag, attrs, value)
        elif value is UNLOADED_VALUE:
            self.em.leaf(tag, attrs + [("type", "unloaded")])
        elif isinstance(value, Node):
            done = self.seen(value)
            if done is not None:
                self.em.leaf(tag, attrs + [("type", "ref"), ("ref", done)])
            else:
                return self._write_node_entry(tag, attrs, value)
        elif t in annotated_types():
            return self._write_annotated(tag, attrs, value)
        elif t is io.BytesIO:
            done = self._ids.get(id(value))
            if done is not None:
                self.em.leaf(tag, attrs + [("type", "ref"), ("ref", done)])
                return None
            raw = value.getvalue()
            if len(raw) > self.inline_max:
                raise self._fail(
                    f"BytesIO of {len(raw)} bytes exceeds inline_buffer_max ({self.inline_max}) "
                    "and its node cannot re-parse it"
                )
            cid = self.id_for(value, "c")
            self.em.leaf(
                tag,
                attrs + [("type", "buffer"), ("id", cid), ("encoding", "base64"), ("pos", value.tell())],
                _b64(raw),
            )
        elif t in (list, dict, set, OrderedDict) and not track:
            kind = {list: "list", dict: "map", set: "set", OrderedDict: "odict"}[t]
            return self._write_container(tag, attrs + [("type", kind)], value)
        elif t in (list, dict, set, OrderedDict):
            done = self._ids.get(id(value))
            if done is not None:
                self.em.leaf(tag, attrs + [("type", "ref"), ("ref", done)])
                return None
            cid = self.id_for(value, "c")
            kind = {list: "list", dict: "map", set: "set", OrderedDict: "odict"}[t]
            return self._write_container(tag, attrs + [("type", kind), ("id", cid)], value)
        elif t in (tuple, frozenset):
            return self._write_container(tag, attrs + [("type", t.__name__)], value)
        else:
            raise self._fail(f"{t.__module__}.{t.__qualname__} is not a plain value (rule R1)")
        return None


    def _write_node_entry(self, tag: str, attrs: Attrs, node: Node) -> Steps:
        self.em.start(tag, attrs + [("type", "node")])
        enclosing, parser, extraction = self._node_stack[-1] if self._node_stack else (None, None, None)
        yield self._write_node(node, enclosing=enclosing, parser=parser, extraction=extraction)
        self.em.end(tag)


    def _write_container(self, tag: str, attrs: Attrs, value: Any) -> Optional[Steps]:
        """Write a container; an empty one at once, otherwise as steps (see ``_write_value``)."""
        if len(value) == 0:
            self.em.leaf(tag, attrs)
            return None
        return self._write_items(tag, attrs, value)


    def _write_items(self, tag: str, attrs: Attrs, value: Any) -> Steps:
        self.em.start(tag, attrs)
        if isinstance(value, dict):
            for k, v in value.items():
                self._path.append(f"[{key_label(k)}]")
                if type(k) is str and _xml_legal(k):
                    step = self._write_value("entry", v, [("name", k)])
                    if step is not None:
                        yield step
                else:
                    self.em.start("item")
                    step = self._write_value("entry", k)
                    if step is not None:
                        yield step
                    step = self._write_value("entry", v)
                    if step is not None:
                        yield step
                    self.em.end("item")
                self._path.pop()
        else:
            items = sorted(value, key=_set_key) if isinstance(value, (set, frozenset)) else value
            for i, v in enumerate(items):
                self._path.append(f"[{i}]")
                step = self._write_value("entry", v)
                if step is not None:
                    yield step
                self._path.pop()
        self.em.end(tag)


    def _write_annotated(self, tag: str, attrs: Attrs, value: Any) -> Optional[Steps]:
        cls = type(value)
        attrs = attrs + [
            ("class", f"{cls.__module__}.{cls.__qualname__}"),
            ("hint", getattr(value, "_pparse_type", None)),
        ]
        if isinstance(value, bytes):
            self._write_bytes(tag, attrs, bytes(value))
            return None
        base = tuple if isinstance(value, tuple) else list
        return self._write_container(tag, attrs + [("type", base.__name__)], base(value))


    def _write_bytes(self, tag: str, attrs: Attrs, value: bytes) -> None:
        if len(value) <= self.inline_max:
            self.em.leaf(tag, attrs + [("type", "bytes"), ("encoding", "base64")], _b64(value))
            return
        where = self._find_verbatim(value)
        if where is None:
            raise self._fail(
                f"bytes value of {len(value)} bytes exceeds inline_buffer_max ({self.inline_max}), "
                "is not a verbatim slice of its node's data, and its node cannot re-parse it"
            )
        extraction, offset = where
        self.em.leaf(
            tag,
            attrs
            + [("type", "range"), ("ex", self.id_for(extraction, "e")), ("offset", offset), ("length", len(value))],
        )


    def _find_verbatim(self, value: bytes) -> Optional[Tuple[Extraction, int]]:
        """Locate ``value`` verbatim inside the current node's byte range."""
        if not self._node_stack:
            return None
        node, _parser, extraction = self._node_stack[-1]
        if not isinstance(node._reader, Range):
            return None
        data = extraction.data()
        start, end = node._reader.start(), node._reader.start() + node._reader.known_length()
        candidates = [node.tell(), end - len(value), start, node.tell() + 4]
        for offset in candidates:
            if offset < start or offset + len(value) > end:
                continue
            probe = 4096
            if data.open(offset).peek(min(probe, len(value))) != value[:probe]:
                continue
            tail = value[-probe:]
            if data.open(offset + len(value) - len(tail)).peek(len(tail)) != tail:
                continue
            if data.open(offset).peek(len(value)) == value:
                return extraction, offset
        return None


# =====================================================================================
# Reader
# =====================================================================================


class _Events:
    """Pull-parser event stream with DTD/entity rejection and element disposal."""

    CHUNK = 1 << 16
    FORBIDDEN = (b"<!DOCTYPE", b"<!ENTITY")


    def __init__(self, stream: IO[bytes]) -> None:
        self.stream = stream
        self.parser = ET.XMLPullParser(events=("start", "end"))
        self.pending: Deque[Tuple[str, ET.Element]] = deque()
        self.stack: List[ET.Element] = []
        self._dispose: Optional[ET.Element] = None
        self._tail = b""
        self._eof = False


    def _fill(self) -> None:
        while not self.pending and not self._eof:
            chunk = self.stream.read(self.CHUNK)
            if not chunk:
                self._eof = True
                self.parser.close()
            else:
                window = self._tail + chunk
                for bad in self.FORBIDDEN:
                    if bad in window:
                        raise XmlSecurityError(f"document contains {bad.decode()} (DTDs/entities are refused)")
                self._tail = chunk[-16:]
                self.parser.feed(chunk)
            self.pending.extend(self.parser.read_events())


    def next(self) -> Tuple[str, ET.Element]:
        if self._dispose is not None:
            elem = self._dispose
            self._dispose = None
            elem.clear()
            if self.stack:
                try:
                    self.stack[-1].remove(elem)
                except ValueError:
                    pass
        self._fill()
        if not self.pending:
            raise XmlImportError("unexpected end of document")
        event, elem = self.pending.popleft()
        if event == "start":
            self.stack.append(elem)
        else:
            self.stack.pop()
            self._dispose = elem
        return event, elem


    def child_or_end(self, parent: ET.Element) -> Optional[ET.Element]:
        """Return the next child start element of ``parent``, or ``None`` at ``parent``'s end."""
        event, elem = self.next()
        if event == "end":
            if elem is not parent:
                raise XmlImportError(f"malformed document near <{elem.tag}>")
            return None
        return elem


    def text(self, elem: ET.Element) -> str:
        """Consume a leaf element and return its text."""
        event, end = self.next()
        if event != "end" or end is not elem:
            raise XmlImportError(f"<{elem.tag}> must not have child elements")
        return elem.text or ""


    def skip(self, elem: ET.Element) -> None:
        depth = 1
        while depth:
            event, _ = self.next()
            depth += 1 if event == "start" else -1


def _int(elem: ET.Element, name: str, default: Optional[int] = None) -> Optional[int]:
    value = elem.get(name)
    if value is None or value == "":
        return default
    try:
        return int(value)
    except ValueError:
        raise XmlImportError(f"<{elem.tag} {name}={value!r}> is not an integer") from None


def _req(elem: ET.Element, name: str) -> str:
    value = elem.get(name)
    if value is None:
        raise XmlImportError(f"<{elem.tag}> is missing attribute {name!r}")
    return value


class XmlReader:
    """Rebuilds an extraction tree from a pparse XML document.

    Args:
        stream: Binary stream of the document.
        options: Import options.
        xml_dir: Directory of the document file (for ``rel=`` paths).
    """


    def __init__(
        self, stream: IO[bytes], options: Optional[ImportOptions] = None, xml_dir: Optional[str] = None
    ) -> None:
        self.options = options or ImportOptions()
        self.registry = self.options.registry or default_registry()
        self.xml_dir = xml_dir
        self.ev = _Events(stream)
        self.ids: Dict[str, Any] = {}
        self.deferred: List[Callable[[], None]] = []
        self._recorded_len: Dict[int, int] = {}
        self._snapshot_raw: Dict[int, Tuple[Any, Any]] = {}  # id(node) -> recorded <init> bounds
        self._node_stack: List[Tuple[Node, Any, Extraction]] = []
        self.root: Optional[Extraction] = None


    # ----- ids -----
    def register(self, xml_id: Optional[str], obj: Any) -> Any:
        if xml_id:
            if xml_id in self.ids:
                raise XmlImportError(f"duplicate id {xml_id!r}")
            self.ids[xml_id] = obj
        return obj


    def resolve(self, ref: str) -> Any:
        try:
            return self.ids[ref]
        except KeyError:
            raise XmlImportError(f"broken reference {ref!r}") from None


    def defer(self, fn: Callable[[], None]) -> None:
        self.deferred.append(fn)


    # ----- document -----
    def read_document(self) -> Extraction:
        event, root = self.ev.next()
        if event != "start" or root.tag != "pparse":
            raise XmlImportError("document root is not <pparse>")
        version = _int(root, "version")
        if version is None or version > FORMAT_VERSION:
            raise XmlImportError(f"unsupported pparse document version {root.get('version')!r} (max {FORMAT_VERSION})")

        while True:
            child = self.ev.child_or_end(root)
            if child is None:
                break
            if child.tag == "extraction":
                if self.root is not None:
                    raise XmlImportError("document has more than one root <extraction>")
                self.root = _drive(self._read_extraction(child, parent=None))
            elif child.tag == "results":
                _drive(self._read_results(child))
            elif child.tag == "detached":
                while True:
                    node_el = self.ev.child_or_end(child)
                    if node_el is None:
                        break
                    _drive(self._read_node(node_el, enclosing=None, parser=None, extraction=None))
            else:
                raise XmlImportError(f"unexpected <{child.tag}> in <pparse>")

        for fn in self.deferred:
            fn()
        if self.root is None:
            raise XmlImportError("document has no <extraction>")
        return self.root


    # ----- paths, verification -----
    def _resolve_path(
        self,
        abs_path: str,
        rel: Optional[str],
        rel_dirs: List[Optional[str]],
        exists: Callable[[str], bool] = os.path.isfile,
    ) -> Tuple[str, bool]:
        """Find a recorded file (or directory, with ``exists=os.path.isdir``). Returns ``(path, moved)``."""
        tried = []
        candidates: List[str] = []
        for old, new in sorted(self.options.path_map.items(), key=lambda kv: -len(kv[0])):
            if abs_path == old or abs_path.startswith(old.rstrip("/\\") + os.sep):
                candidates.append(new + abs_path[len(old) :])
                break
        candidates.append(abs_path)
        if rel:
            for d in rel_dirs:
                if d:
                    candidates.append(os.path.join(d, rel))
        for d in self.options.search_dirs:
            if rel:
                candidates.append(os.path.join(d, rel))
            candidates.append(os.path.join(d, os.path.basename(abs_path)))
        for candidate in candidates:
            tried.append(candidate)
            if exists(candidate):
                return os.path.abspath(candidate), os.path.abspath(candidate) != abs_path
        raise XmlImportError(f"file {abs_path!r} not found; tried: {', '.join(tried)}")


    def _verify(self, data: Data, elem_attrs: Dict[str, str], digest: str, label: str) -> None:
        recorded = int(elem_attrs["length"])
        actual = data.length
        self._recorded_len[id(data)] = recorded
        mode = self.options.verify
        if mode == "none":
            log.warning("verification disabled for %s", label)
            return
        if actual != recorded:
            if not (self.options.allow_append and actual is not None and actual > recorded):
                raise XmlVerifyError(f"{label}: length {actual} != recorded {recorded}")
        if mode == "length":
            return
        algo = elem_attrs.get("algo", "sha256-sampled")
        chunk = int(elem_attrs.get("chunk", 1 << 20))
        samples = int(elem_attrs.get("samples", 16))
        try:
            got = data.digest(algo, chunk=chunk, samples=samples, length=recorded)
        except ValueError as e:
            raise XmlVerifyError(f"{label}: cannot verify: {e}") from None
        if got != digest:
            raise XmlVerifyError(f"{label}: {algo} {got} != recorded {digest}")


    def _range_length(self, data: Data, start: int, length: Optional[int], grow: bool = True) -> Optional[int]:
        """``length``, extended to the new end when the source grew and the range ended at the old end.

        A range that ended at the old end of the data usually means "to the end", so with
        ``allow_append`` it follows the data. That is wrong for a node that had finished: its
        range is its real extent. ``grow=False`` keeps the recorded length (``_read_node`` passes
        it once it knows the node is done).
        """
        recorded = self._recorded_len.get(id(data))
        if length is None:
            return None  # open-ended: runs to the end of the data anyway
        if (
            grow
            and self.options.allow_append
            and recorded is not None
            and start + length == recorded
            and data.length is not None
            and data.length > recorded
        ):
            return data.length - start
        return length


    def _range(self, data: Data, start: int, length: Optional[int], grow: bool = True) -> Range:
        """A Range over ``data`` (extended when the source grew, see ``_range_length``; open-ended if ``None``)."""
        length = self._range_length(data, start, length, grow)
        if length is None:
            return Range.open_ended(data.open(start))
        return Range(data.open(start), length)


    def _reader(self, data: Data, attrs: Dict[str, str], pos: Optional[int], grow: bool = True) -> Reader:
        kind = attrs.get("kind", "range")
        if kind == "range":
            start = int(attrs["start"])
            reader: Reader = self._range(data, start, _len_in(attrs["length"]), grow)
            reader.seek(start if pos is None else pos)
            return reader
        if kind == "cursor":
            return Cursor(data, 0 if pos is None else pos)
        raise XmlImportError(f"unknown reader kind {kind!r}")


    # ----- extractions -----
    def _read_extraction(self, elem: ET.Element, parent: Optional[Extraction]) -> Steps:
        xml_id = _req(elem, "id")
        type_name = elem.get("type", "BytesExtraction")
        cls = self.registry.type(type_name, base=Extraction)
        if not issubclass(cls, (BytesExtraction, DirectoryExtraction)):
            raise XmlImportError(f"cannot import extraction type {type_name!r}")
        name = elem.get("name")

        ds_el = self.ev.child_or_end(elem)
        if ds_el is None or ds_el.tag != "datasource":
            raise XmlImportError(f"<extraction id={xml_id!r}> must start with <datasource>")

        extraction: Extraction
        if issubclass(cls, DirectoryExtraction):
            if ds_el.get("type") != "Directory":
                raise XmlImportError("a DirectoryExtraction needs a Directory datasource")
            path_el = self.ev.child_or_end(ds_el)
            if path_el is None or path_el.tag != "path":
                raise XmlImportError("Directory datasource is missing <path>")
            rel = path_el.get("rel")
            recorded = self.ev.text(path_el)
            if self.ev.child_or_end(ds_el) is not None:
                raise XmlImportError("unexpected element in Directory datasource")
            found, _moved = self._resolve_path(recorded, rel, [self.xml_dir], os.path.isdir)
            extraction = cls(found, name=name)
        elif issubclass(cls, GroupExtraction):
            if ds_el.get("type") != "Group":
                raise XmlImportError("a GroupExtraction needs a Group datasource")
            anchor = self.resolve(_req(ds_el, "anchor"))
            members: Dict[str, Extraction] = {}
            while True:
                m_el = self.ev.child_or_end(ds_el)
                if m_el is None:
                    break
                if m_el.tag != "member":
                    raise XmlImportError(f"unexpected <{m_el.tag}> in Group datasource")
                members[_req(m_el, "role")] = self.resolve(_req(m_el, "ref"))
                self.ev.text(m_el)
            rd_el = self.ev.child_or_end(elem)
            if rd_el is None or rd_el.tag != "reader":
                raise XmlImportError(f"<extraction id={xml_id!r}> is missing <reader>")
            self.ev.text(rd_el)
            extraction = cls(anchor, members, name=name)
        else:
            data, provenance = self._read_datasource(ds_el, parent)

            rd_el = self.ev.child_or_end(elem)
            if rd_el is None or rd_el.tag != "reader":
                raise XmlImportError(f"<extraction id={xml_id!r}> is missing <reader>")
            attrs = dict(rd_el.attrib)
            self.ev.text(rd_el)
            reader = self._reader(data, attrs, _int(rd_el, "pos"))

            extraction = cls(name=name, reader=reader, provenance=provenance)
        if parent is not None:
            parent.add_child(extraction)
        self.register(xml_id, extraction)

        while True:
            child = self.ev.child_or_end(elem)
            if child is None:
                break
            if child.tag == "parser":
                self._read_parser(child, extraction)
            elif child.tag == "children":
                while True:
                    sub = self.ev.child_or_end(child)
                    if sub is None:
                        break
                    yield self._read_extraction(sub, extraction)
            else:
                raise XmlImportError(f"unexpected <{child.tag}> in <extraction>")
        return extraction


    def _read_path_and_verify(
        self, elem: ET.Element, data_type: str, rel_dirs: List[Optional[str]], label: str
    ) -> Tuple[Data, str]:
        path_el = self.ev.child_or_end(elem)
        if path_el is None or path_el.tag != "path":
            raise XmlImportError(f"{label}: <datasource> is missing <path>")
        rel = path_el.get("rel")
        abs_path = self.ev.text(path_el)
        found, moved = self._resolve_path(abs_path, rel, rel_dirs)
        if moved:
            log.info("%s: %s resolved to %s", label, abs_path, found)
        cls = {
            "FileData": FileData, "FileMmapData": FileMmapData, "LazyFile": LazyFileData, "LazyFileData": LazyFileData,
        }.get(data_type)
        if cls is None:
            raise XmlImportError(f"{label}: unknown file data type {data_type!r}")
        data = cls(path=found)
        self._read_verify(elem, data, f"{label} ({found})")
        return data, found


    def _read_verify(self, elem: ET.Element, data: Data, label: str) -> None:
        v_el = self.ev.child_or_end(elem)
        if v_el is None or v_el.tag != "verify":
            raise XmlImportError(f"{label}: <datasource> is missing <verify>")
        attrs = dict(v_el.attrib)
        digest = self.ev.text(v_el)
        self._verify(data, attrs, digest, label)
        if self.ev.child_or_end(elem) is not None:
            raise XmlImportError(f"{label}: unexpected element after <verify>")


    def _read_datasource(self, elem: ET.Element, parent: Optional[Extraction]) -> Tuple[Data, Provenance]:
        kind = _req(elem, "type")
        label = f"datasource {kind}"

        if kind in ("FileData", "FileMmapData", "LazyFile"):
            data, _ = self._read_path_and_verify(elem, kind, [self.xml_dir], label)
            return data, Root(data)

        if kind == "File":
            rel_to = elem.get("relative_to")
            parent_ex = self.resolve(rel_to) if rel_to else parent
            rel_dir = None
            if parent_ex is not None and hasattr(parent_ex.data(), "path"):
                rel_dir = os.path.dirname(parent_ex.data().path())
            data, found = self._read_path_and_verify(elem, elem.get("data", "FileData"), [rel_dir, self.xml_dir], label)
            return data, File(found, relative_to=parent_ex)

        if kind == "HttpCachedData":
            if self.options.http_session is None:
                raise XmlImportError(f"{label}: an http_session is required to re-open {elem.get('url')!r}")
            data = HttpCachedData(
                _req(elem, "url"),
                chunk_size=_int(elem, "chunk_size", HttpCachedData.CHUNK_SIZE),
                chunk_max_count=_int(elem, "chunk_max_count", HttpCachedData.MAX_CHUNKS),
                session=self.options.http_session,
            )
            recorded_etag = elem.get("etag")
            if recorded_etag and data.etag and recorded_etag != data.etag and self.options.verify != "none":
                raise XmlVerifyError(f"{label}: ETag {data.etag!r} != recorded {recorded_etag!r}")
            self._read_verify(elem, data, f"{label} ({data.url})")
            return data, Root(data)

        if kind == "BytesIoData":
            inline = self._read_inline(elem, label)
            data = BytesIoData(io.BytesIO(inline))
            return data, Root(data)

        if kind == "Slice":
            of = self.resolve(_req(elem, "of"))
            self.ev.text(elem)
            data = of.data()
            return data, Slice(of, int(_req(elem, "offset")), _len_in(_req(elem, "length")))

        if kind == "Spliced":
            of = self.resolve(elem.get("of")) if elem.get("of") else None
            child = self.ev.child_or_end(elem)
            if child is None or child.tag != "pieces":
                raise XmlImportError(f"{label}: missing <pieces>")
            pieces = _unpack_pieces(self.ev.text(child))
            if self.ev.child_or_end(elem) is not None:
                raise XmlImportError(f"{label}: unexpected element after <pieces>")
            complete = elem.get("complete", "false")
            if complete not in ("true", "1", "false", "0"):
                raise XmlImportError(f"{label}: complete={complete!r} is not a boolean")
            source = of.data() if of is not None else None
            source_length = getattr(source, "length", None)
            for kind, offset, length in pieces:
                if kind == SplicedData.DATA and isinstance(source_length, int) and offset + length > source_length:
                    raise XmlVerifyError(f"{label}: spliced piece {offset}+{length} is past the source end {source_length}")
            try:
                data = SplicedData(source, pieces, complete in ("true", "1"))
            except ValueError as e:
                raise XmlVerifyError(f"{label}: {e}") from None
            if data.length != int(_req(elem, "size")):
                raise XmlVerifyError(f"{label}: spliced size {data.length} != recorded {_req(elem, 'size')}")
            return data, Spliced(of)

        if kind == "Derived":
            of = self.resolve(_req(elem, "of"))
            crc = _int(elem, "crc32")
            offset, length, size = int(_req(elem, "offset")), _len_in(_req(elem, "length")), _len_in(_req(elem, "size"))
            inline = None
            index = None
            child = self.ev.child_or_end(elem)
            if child is not None:
                if child.tag == "inline":
                    inline = _unb64(self.ev.text(child))
                elif child.tag == "checkpoints":
                    index = self._read_checkpoints(child, label)
                else:
                    raise XmlImportError(f"{label}: unexpected <{child.tag}>")
                if self.ev.child_or_end(elem) is not None:
                    raise XmlImportError(f"{label}: unexpected element after <{child.tag}>")
            try:
                params = _params_in(elem.get("params"), label)
                data = DerivedData(
                    of.data(), _req(elem, "recipe"), offset, length, size, crc32=crc, inline=inline, index=index, params=params
                )
            except ValueError as e:
                raise XmlVerifyError(f"{label}: {e}") from None
            if index is not None and index.codec != data.codec.name:
                raise XmlVerifyError(f"{label}: checkpoints for codec {index.codec!r} on a {data.codec.name!r} stream")
            return data, Derived(of, data.recipe, offset, length, crc)

        raise XmlImportError(f"unknown datasource type {kind!r}")


    def _read_checkpoints(self, elem: ET.Element, label: str) -> Any:
        from .checkpoints import CheckpointIndex, check_index

        label = f"{label} <checkpoints>"
        idx = CheckpointIndex(_req(elem, "codec"), int(_req(elem, "spacing")))
        idx.complete = elem.get("complete") == "true"
        idx.out_length = _len_in(elem.get("out_length", PENDING))
        idx.dropped = _int(elem, "dropped", 0) or 0
        idx.persist = elem.get("persist") == "true"
        if idx.persist:
            from .checkpoints import CheckpointPolicy

            defaults = CheckpointPolicy()
            idx.policy = CheckpointPolicy(
                persist=True,
                spacing=idx.spacing,
                min_stream=_int(elem, "min_stream", defaults.min_stream),
                max_windows=_int(elem, "max_windows", defaults.max_windows),
            )
        idx.pin_targets = {int(t) for t in (elem.get("pins") or "").split()}
        while True:
            child = self.ev.child_or_end(elem)
            if child is None:
                break
            if child.tag == "boundaries":
                try:
                    raw = zlib.decompress(_unb64(self.ev.text(child)))
                except (zlib.error, ValueError) as e:
                    raise XmlImportError(f"{label}: boundaries are not valid zlib+base64 ({e})") from None
                if len(raw) % 16 or len(raw) // 16 != _int(child, "count", len(raw) // 16):
                    raise XmlImportError(f"{label}: boundaries do not match their count")
                for i in range(0, len(raw), 16):
                    if not idx.add_boundary(*struct.unpack_from("<QQ", raw, i)):
                        raise XmlVerifyError(f"{label}: boundaries are not increasing")
            elif child.tag == "members":
                for i, byte, out in _unpack_pieces(self.ev.text(child)):
                    idx.members[i] = (byte, out)
            elif child.tag == "member_ends":
                try:
                    raw = zlib.decompress(_unb64(self.ev.text(child)))
                except (zlib.error, ValueError) as e:
                    raise XmlImportError(f"{label}: member_ends are not valid zlib+base64 ({e})") from None
                if len(raw) % 16:
                    raise XmlImportError(f"{label}: member_ends are not a multiple of 16 bytes")
                for i in range(0, len(raw), 16):
                    member, byte = struct.unpack_from("<QQ", raw, i)
                    idx.member_ends[member] = byte
            elif child.tag in ("checkpoint", "frontier"):
                cp = self._read_checkpoint(child, label)
                if child.tag == "frontier":
                    idx.frontier = cp
                else:
                    idx.add_checkpoint(cp)
            else:
                raise XmlImportError(f"{label}: unexpected <{child.tag}>")
        problems = check_index(idx)
        if problems:
            raise XmlVerifyError(f"{label}: {'; '.join(problems)}")
        return idx


    def _read_checkpoint(self, elem: ET.Element, label: str) -> Any:
        from .checkpoints import Checkpoint, decode_window

        window = b""
        child = self.ev.child_or_end(elem)
        if child is not None:
            if child.tag != "window":
                raise XmlImportError(f"{label}: unexpected <{child.tag}> in <{elem.tag}>")
            try:
                window = decode_window(self.ev.text(child))
            except (zlib.error, ValueError) as e:
                raise XmlImportError(f"{label}: window is not valid zlib+base64 ({e})") from None
            if self.ev.child_or_end(elem) is not None:
                raise XmlImportError(f"{label}: unexpected element after <window>")
        extra: Dict[str, Any] = {}
        for key in ("member", "member_out"):
            if elem.get(key) is not None:
                extra[key] = _int(elem, key)
        if elem.get("start") == "true":
            extra["start"] = True
        if elem.get("extra"):
            try:
                loaded = json.loads(elem.get("extra") or "")
            except ValueError:
                raise XmlImportError(f"{label}: extra is not JSON") from None
            if not isinstance(loaded, dict) or not all(isinstance(v, int) and not isinstance(v, bool) for v in loaded.values()):
                raise XmlImportError(f"{label}: extra must be a JSON object of integers")
            extra.update(loaded)
        try:
            verify = bytes.fromhex(elem.get("verify") or "")
        except ValueError:
            raise XmlImportError(f"{label}: verify is not hex") from None
        return Checkpoint(
            int(_req(elem, "in_bit")), int(_req(elem, "out")), window, verify, _int(elem, "verify_len", 0) or 0,
            extra, elem.get("pinned") == "true",
        )


    def _read_inline(self, elem: ET.Element, label: str) -> bytes:
        child = self.ev.child_or_end(elem)
        if child is None or child.tag != "inline":
            raise XmlImportError(f"{label}: missing <inline>")
        raw = _unb64(self.ev.text(child))
        if self.ev.child_or_end(elem) is not None:
            raise XmlImportError(f"{label}: unexpected element after <inline>")
        return raw


    # ----- parsers -----
    def _read_parser(self, elem: ET.Element, extraction: Extraction) -> None:
        module = _req(elem, "module")
        key = _req(elem, "key")
        factory = self.registry.parser(module)
        version = _int(elem, "format_version", 1)
        supported = self.registry.parser_format_version(module)
        if version is None or version > supported:
            raise XmlImportError(
                f"parser {module} state format_version {version} is newer than supported ({supported})"
            )

        options: Dict[str, Any] = {}
        child = self.ev.child_or_end(elem)
        if child is not None:
            if child.tag != "options":
                raise XmlImportError(f"unexpected <{child.tag}> in <parser>")
            options = self._read_value(child)
            if self.ev.child_or_end(elem) is not None:
                raise XmlImportError("unexpected element after <options>")
        if not isinstance(options, dict):
            raise XmlImportError(f"parser {module} options must be a map")

        for name in HOST_PATH_OPTIONS:
            if name in options:
                path = options[name]
                log.warning("parser %s option %s=%r is a host file path", module, name, path)
                try:
                    found, moved = self._resolve_path(path, None, [])
                except XmlImportError:
                    raise XmlImportError(
                        f"parser {module} ({key}): option {name}={path!r} names a file that was not found"
                    ) from None
                if moved:
                    log.warning("parser %s option %s remapped to %r", module, name, found)
                    options[name] = found

        parser = factory(**options)(extraction, key)
        self.register(_req(elem, "id"), parser)


    # ----- results and nodes -----
    def _read_results(self, elem: ET.Element) -> Steps:
        while True:
            res = self.ev.child_or_end(elem)
            if res is None:
                break
            if res.tag != "result":
                raise XmlImportError(f"unexpected <{res.tag}> in <results>")
            extraction = self.resolve(_req(res, "extraction"))
            key = _req(res, "key")
            parser = self.resolve(res.get("parser")) if res.get("parser") else None
            root_ref = res.get("root")
            if root_ref:
                self.ev.text(res)
                extraction.add_result(key, self.resolve(root_ref))
                continue
            node_el = self.ev.child_or_end(res)
            if node_el is None or node_el.tag != "node":
                raise XmlImportError("<result> must contain a <node> or have root=")
            node = yield self._read_node(node_el, enclosing=None, parser=parser, extraction=extraction)
            if self.ev.child_or_end(res) is not None:
                raise XmlImportError("<result> must contain exactly one <node>")
            extraction.add_result(key, node)


    def _read_node(
        self, elem: ET.Element, enclosing: Optional[Node], parser: Any, extraction: Optional[Extraction]
    ) -> Steps:
        reg = self.registry
        if elem.get("parser"):
            parser = self.resolve(elem.get("parser"))
            extraction = parser.source()
        elif parser is not None and extraction is None:
            extraction = parser.source()
        if elem.get("ex"):
            extraction = self.resolve(elem.get("ex"))
        if extraction is None:
            raise XmlImportError(f"<node id={elem.get('id')!r}> has no extraction")

        data = extraction.data()
        offset = int(_req(elem, "offset"))
        node_range: Optional[Tuple[int, Optional[int]]] = None
        if elem.get("length") is not None:
            start = _int(elem, "start", offset)
            node_range = (start, _len_in(_req(elem, "length")))
            reader: Reader = self._range(data, start, node_range[1])
            reader.seek(offset)
        else:
            reader = Cursor(data, offset)

        cls = reg.type(elem.get("class"), base=Node) if elem.get("class") else Node
        if elem.get("synthetic") == "1":
            node = cls.synthetic(reader, UNLOADED_VALUE)
            node._xml_parent = enclosing  # type: ignore[attr-defined]
        else:
            if parser is None:
                raise XmlImportError(f"<node id={elem.get('id')!r}> has no parser")
            ctx_cls = reg.type(elem.get("ctx"), base=NodeContext) if elem.get("ctx") else NodeContext
            node = cls.__new__(cls)
            Node.__init__(node, reader, parser, default_value=UNLOADED_VALUE, parent=None, ctx_class=ctx_cls)
            parent_ref = elem.get("parent")
            if parent_ref is None:
                node._ctx._parent = enclosing
            elif parent_ref:
                ctx = node._ctx


                def fix(ctx: NodeContext = ctx, ref: str = parent_ref) -> None:
                    ctx._parent = self.resolve(ref)

                self.defer(fix)
        self.register(_req(elem, "id"), node)

        self._node_stack.append((node, parser, extraction))
        has_context = False
        try:
            while True:
                child = self.ev.child_or_end(elem)
                if child is None:
                    break
                if child.tag == "value":
                    value = self._read_leaf(child)
                    if value is _NESTED:
                        value = yield self._read_nested(child)
                    node._value = value
                elif child.tag == "init":
                    yield self._read_snapshot(child, node, parser)
                elif child.tag == "context":
                    yield self._read_context(child, node, parser, data)
                    has_context = True
                else:
                    raise XmlImportError(f"unexpected <{child.tag}> in <node>")
        finally:
            self._node_stack.pop()
        # A node exported with a value but without a context was complete (in-progress
        # nodes are exported unloaded, or with their context at resume fidelity).
        if node._ctx is not None and not has_context and node._value is not UNLOADED_VALUE:
            node._ctx._done = True
        if node._ctx is not None and node._ctx._done:
            self._keep_finished_extent(node, data, node_range)
        return node


    def _keep_finished_extent(self, node: Node, data: Data, node_range: Optional[Tuple[int, Optional[int]]]) -> None:
        """Undo the ``allow_append`` extension for a node that had finished (see ``_range_length``).

        Whether a node is done is only known after its ``<context>`` was read, so its ranges
        are first built like any other and corrected here.
        """
        if node_range is not None and node_range[1] is not None:
            start, length = node_range
            if self._range_length(data, start, length) != length:
                at = node._reader.tell()
                node._reader = Range(data.open(start), length)
                node._reader.seek(at)
        snap = node._ctx._init_snapshot
        raw = self._snapshot_raw.pop(id(node), None)
        if snap is not None and raw is not None:
            snap.reader, snap.node_reader = raw


    def _read_states(self, elem: ET.Element, parser: Any) -> Steps:
        states = []
        while True:
            st = self.ev.child_or_end(elem)
            if st is None:
                break
            if st.tag != "state":
                raise XmlImportError(f"unexpected <{st.tag}> in <states>")
            name = _req(st, "name")
            try:
                cls = parser._init_state_as_cls(name)
            except Exception:
                raise XmlImportError(f"state {name!r} is not a state of parser {parser.module()}") from None
            fields: Dict[str, Any] = {}
            f_el = self.ev.child_or_end(st)
            if f_el is not None:
                fields = self._read_leaf(f_el)
                if fields is _NESTED:
                    fields = yield self._read_nested(f_el)
                if self.ev.child_or_end(st) is not None:
                    raise XmlImportError("unexpected element in <state>")
            states.append((cls, fields))
        return states


    def _decode_fields(self, ctx: NodeContext, fields: Dict[str, Any]) -> Dict[str, Any]:
        declared = ctx.xml_field_names()
        out = {}
        for name, value in fields.items():
            if name not in declared:
                raise XmlImportError(f"{type(ctx).__name__} has no declared field {name!r}")
            try:
                out[name] = ctx._xml_decode_field(name, value)
            except (KeyError, TypeError, NotImplementedError) as e:
                raise XmlImportError(f"{type(ctx).__name__}.{name}: cannot resolve {_safe_repr(value)}: {e}") from None
        return out


    def _read_snapshot(self, elem: ET.Element, node: Node, parser: Any) -> Steps:
        ctx = node._ctx
        if ctx is None:
            raise XmlImportError("<init> on a synthetic node")
        attrs = dict(elem.attrib)
        if "pos" not in attrs or "start" not in attrs:
            raise XmlImportError("<init> requires pos= and start=")
        states: List[Tuple[type, Dict[str, Any]]] = []
        fields: Dict[str, Any] = {}
        value: Any = UNLOADED_VALUE
        while True:
            child = self.ev.child_or_end(elem)
            if child is None:
                break
            if child.tag == "states":
                states = yield self._read_states(child, parser)
            elif child.tag == "fields":
                raw = self._read_leaf(child)
                if raw is _NESTED:
                    raw = yield self._read_nested(child)
                fields = self._decode_fields(ctx, raw)
            elif child.tag == "value":
                value = self._read_leaf(child)
                if value is _NESTED:
                    value = yield self._read_nested(child)
            else:
                raise XmlImportError(f"unexpected <{child.tag}> in <init>")
        bounds = []
        raw_bounds = []  # as recorded, for a node that turns out to be finished
        data = node._reader.data()
        for prefix in ("r", "nr"):
            kind = attrs.get(f"{prefix}kind")
            if kind is None:
                bounds.append(None)
                raw_bounds.append(None)
            elif kind == "range":
                start = int(attrs[f"{prefix}start"])
                length = _len_in(attrs[f"{prefix}length"])
                bounds.append(("range", start, self._range_length(data, start, length)))
                raw_bounds.append(("range", start, length))
            else:
                bounds.append(("cursor", 0, -1))
                raw_bounds.append(("cursor", 0, -1))
        if raw_bounds != bounds:
            self._snapshot_raw[id(node)] = tuple(raw_bounds)
        ctx._init_snapshot = InitSnapshot(
            pos=int(attrs["pos"]),
            start=int(attrs["start"]),
            end=int(attrs["end"]) if attrs.get("end") else None,
            field_start=int(attrs["field_start"]) if attrs.get("field_start") else None,
            states=states,
            fields=fields,
            value=value,
            reader=bounds[0],
            node_reader=bounds[1],
        )


    def _read_context(self, elem: ET.Element, node: Node, parser: Any, data: Data) -> Steps:
        ctx = node._ctx
        if ctx is None:
            raise XmlImportError("<context> on a synthetic node")
        pos = int(_req(elem, "pos"))
        ctx._start = int(_req(elem, "start"))
        ctx._end = _int(elem, "end")
        ctx._field_start = _int(elem, "field_start")
        ctx._done = elem.get("done") == "1"
        pending = elem.get("pending")
        if pending is not None and pending not in _PENDING_VALUES:
            raise XmlImportError(f"unknown pending={pending!r} in <context>")
        ctx._step_result = _PENDING_VALUES.get(pending, AGAIN)
        ctx._required = elem.get("required") == "1"
        while True:
            child = self.ev.child_or_end(elem)
            if child is None:
                break
            if child.tag == "reader":
                attrs = dict(child.attrib)
                self.ev.text(child)
                ctx._reader = self._reader(data, attrs, pos, grow=not ctx._done)
            elif child.tag == "states":
                stack = []
                for cls, fields in (yield self._read_states(child, parser)):
                    state = cls()
                    state_xml_restore(state, fields)
                    stack.append(state)
                ctx._state_stack = stack
            elif child.tag == "fields":
                raw = self._read_leaf(child)
                if raw is _NESTED:
                    raw = yield self._read_nested(child)
                ctx._xml_restore(raw)
            elif child.tag == "descendants":
                raw = self._read_leaf(child)
                if raw is _NESTED:
                    raw = yield self._read_nested(child)
                ctx._descendants = list(raw)
            else:
                raise XmlImportError(f"unexpected <{child.tag}> in <context>")
        ctx._reader.seek(pos)


    # ----- value codec -----
    def _read_value(self, elem: ET.Element) -> Any:
        """Read a value element (``<value>``, ``<entry>``, ``<options>``, ...). Not for use inside a step."""
        value = self._read_leaf(elem)
        return _drive(self._read_nested(elem)) if value is _NESTED else value


    def _read_leaf(self, elem: ET.Element) -> Any:
        """Read a value element that has no child elements.

        Returns:
            The value, or ``_NESTED`` (nothing consumed) when the element holds a
            node or a container: the caller then yields ``_read_nested(elem)``.
        """
        t = elem.get("type", "map")
        enc = elem.get("encoding")

        if t == "none":
            self.ev.text(elem)
            return None
        if t == "bool":
            return self.ev.text(elem).strip() == "true"
        if t == "int":
            return int(self.ev.text(elem).strip())
        if t == "float":
            text = self.ev.text(elem)
            h = elem.get("hex")
            return float.fromhex(h) if h else float(text)
        if t == "str":
            text = self.ev.text(elem)
            return _unb64(text).decode("utf-8", "surrogatepass") if enc == "base64" else text
        if t == "bytes":
            raw = _unb64(self.ev.text(elem))
            return self._annotate(elem, raw)
        if t == "range":
            self.ev.text(elem)
            ex = self.resolve(_req(elem, "ex"))
            length = int(_req(elem, "length"))
            raw = ex.data().open(int(_req(elem, "offset"))).peek(length)
            if len(raw) != length:
                raise XmlImportError(f"range value: read {len(raw)} of {length} bytes")
            return self._annotate(elem, raw)
        if t == "unloaded":
            self.ev.text(elem)
            return UNLOADED_VALUE
        if t == "ref":
            self.ev.text(elem)
            return self.resolve(_req(elem, "ref"))
        if t == "json":  # import only (hand-written documents)
            import json

            return json.loads(self.ev.text(elem))
        if t == "buffer":
            buf = io.BytesIO(_unb64(self.ev.text(elem)))
            buf.seek(_int(elem, "pos", 0) or 0)
            return self.register(elem.get("id"), buf)
        if t in ("node", "list", "tuple", "set", "frozenset", "map", "odict"):
            return _NESTED
        raise XmlImportError(f"unknown value type {t!r}")


    def _read_nested(self, elem: ET.Element) -> Steps:
        """Steps that read a node entry or a container (see ``_read_leaf``) and return its value."""
        t = elem.get("type", "map")
        if t == "node":
            node_el = self.ev.child_or_end(elem)
            if node_el is None or node_el.tag != "node":
                raise XmlImportError('<entry type="node"> must contain a <node>')
            enclosing, parser, extraction = self._node_stack[-1] if self._node_stack else (None, None, None)
            node = yield self._read_node(node_el, enclosing=enclosing, parser=parser, extraction=extraction)
            if self.ev.child_or_end(elem) is not None:
                raise XmlImportError('<entry type="node"> must contain exactly one <node>')
            return node
        if t in ("list", "tuple", "set", "frozenset"):
            mutable: Any = [] if t in ("list", "tuple", "frozenset") else set()
            if t in ("list", "set"):
                self.register(elem.get("id"), mutable)
            while True:
                child = self.ev.child_or_end(elem)
                if child is None:
                    break
                v = self._read_leaf(child)
                if v is _NESTED:
                    v = yield self._read_nested(child)
                if isinstance(mutable, set):
                    mutable.add(v)
                else:
                    mutable.append(v)
            if t == "tuple":
                return self._annotate(elem, tuple(mutable))
            if t == "frozenset":
                return frozenset(mutable)
            return self._annotate(elem, mutable)
        if t in ("map", "odict"):
            mapping: Dict[Any, Any] = OrderedDict() if t == "odict" else {}
            self.register(elem.get("id"), mapping)
            while True:
                child = self.ev.child_or_end(elem)
                if child is None:
                    break
                if child.tag == "item":
                    k_el = self.ev.child_or_end(child)
                    if k_el is None:
                        raise XmlImportError("<item> must contain a key and a value")
                    k = self._read_leaf(k_el)
                    if k is _NESTED:
                        k = yield self._read_nested(k_el)
                    v_el = self.ev.child_or_end(child)
                    if v_el is None:
                        raise XmlImportError("<item> must contain a key and a value")
                    v = self._read_leaf(v_el)
                    if v is _NESTED:
                        v = yield self._read_nested(v_el)
                    mapping[k] = v
                    if self.ev.child_or_end(child) is not None:
                        raise XmlImportError("<item> must contain exactly two entries")
                else:
                    name = child.get("name")
                    if name is None:
                        raise XmlImportError("map entry is missing name=")
                    if name in mapping:
                        raise XmlImportError(f"duplicate map entry {name!r}")
                    v = self._read_leaf(child)
                    if v is _NESTED:
                        v = yield self._read_nested(child)
                    mapping[name] = v
            return mapping
        raise XmlImportError(f"unknown value type {t!r}")


    def _annotate(self, elem: ET.Element, value: Any) -> Any:
        cls_name = elem.get("class")
        if not cls_name:
            return value
        for cls in annotated_types():
            if f"{cls.__module__}.{cls.__qualname__}" == cls_name:
                hint = _int(elem, "hint")
                return cls(value, hint) if hint is not None else cls(value)
        raise XmlImportError(f"annotated type {cls_name!r} is not registered")


# =====================================================================================
# Public API
# =====================================================================================


PathOrFile = Union[str, "os.PathLike[str]", IO[Any]]


def save_xml(extraction: Extraction, dest: PathOrFile, registry: Optional[TypeRegistry] = None, **options: Any) -> None:
    """Write ``extraction``'s whole tree (from its root) to ``dest`` as pparse XML.

    Args:
        extraction: Any extraction of the tree; its root is exported.
        dest: A path (``.gz`` suffix compresses) or a text/binary file object.
        registry: Registry used to name classes (default: built-ins).
        **options: ``ExportOptions`` fields.

    Raises:
        XmlExportError: If the tree holds state that cannot be exported.
    """
    opts = ExportOptions(**options)
    if isinstance(dest, (str, os.PathLike)):
        path = os.fspath(dest)
        compress = opts.compress if opts.compress is not None else path.endswith(".gz")
        base_dir = os.path.dirname(os.path.abspath(path))
        opener = gzip.open if compress else open
        with opener(path, "wt", encoding="utf-8", newline="\n") as fobj:  # type: ignore[operator]
            XmlWriter(fobj, opts, registry, base_dir=base_dir).write_document(extraction)
        return

    fobj = dest
    if isinstance(fobj, (io.RawIOBase, io.BufferedIOBase)) or "b" in getattr(fobj, "mode", ""):
        if opts.compress:
            fobj = gzip.GzipFile(fileobj=fobj, mode="wb")  # type: ignore[arg-type]
        text = io.TextIOWrapper(fobj, encoding="utf-8", newline="\n")  # type: ignore[arg-type]
        try:
            XmlWriter(text, opts, registry, base_dir=opts.relative_to).write_document(extraction)
        finally:
            text.flush()
            text.detach()
            if opts.compress:
                fobj.close()
        return
    XmlWriter(fobj, opts, registry, base_dir=opts.relative_to).write_document(extraction)  # type: ignore[arg-type]


def save_xml_string(extraction: Extraction, registry: Optional[TypeRegistry] = None, **options: Any) -> str:
    """Return the pparse XML for ``extraction``'s tree as a string."""
    out = io.StringIO()
    save_xml(extraction, out, registry=registry, **options)
    return out.getvalue()


def load_xml(src: Union[PathOrFile, bytes], **options: Any) -> Extraction:
    """Rebuild an extraction tree from pparse XML.

    Args:
        src: A path (gzip detected automatically), a binary/text file object, or
            the document as ``bytes``.
        **options: ``ImportOptions`` fields.

    Returns:
        The root ``Extraction``.

    Raises:
        XmlImportError: If the document is invalid or cannot be resolved
            (``XmlVerifyError``/``XmlSecurityError`` are subclasses).
        RegistryError: If the document names an unregistered parser or class.
    """
    return load_xml_with_ids(src, **options)[0]


def load_xml_with_ids(src: Union[PathOrFile, bytes], **options: Any) -> Tuple[Extraction, Dict[str, Any]]:
    """Like ``load_xml``, and also return the document's ids (``"n12"``, ``"e3"``, ...) mapped to their objects."""
    opts = ImportOptions(**options)

    def read(reader: XmlReader) -> Tuple[Extraction, Dict[str, Any]]:
        root = reader.read_document()
        return root, dict(reader.ids)

    if isinstance(src, bytes):
        return read(XmlReader(_maybe_gunzip(io.BytesIO(src)), opts))
    if isinstance(src, (str, os.PathLike)):
        path = os.fspath(src)
        with open(path, "rb") as fobj:
            return read(XmlReader(_maybe_gunzip(fobj), opts, xml_dir=os.path.dirname(os.path.abspath(path))))
    stream: Any = src
    if isinstance(stream, io.TextIOBase):
        stream = io.BytesIO(stream.read().encode("utf-8"))
    return read(XmlReader(_maybe_gunzip(stream), opts))


def _maybe_gunzip(stream: IO[bytes]) -> IO[bytes]:
    head = stream.read(2)
    rest: IO[bytes]
    if hasattr(stream, "seek") and stream.seekable():
        stream.seek(-len(head), io.SEEK_CUR)
        rest = stream
    else:
        rest = _Prefixed(head, stream)
    if head == b"\x1f\x8b":
        return gzip.GzipFile(fileobj=rest, mode="rb")  # type: ignore[return-value]
    return rest


class _Prefixed(io.RawIOBase):
    """A read-only stream that yields ``prefix`` before the rest of ``stream``."""


    def __init__(self, prefix: bytes, stream: IO[bytes]) -> None:
        self.prefix = prefix
        self.stream = stream


    def readable(self) -> bool:
        return True


    def read(self, size: int = -1) -> bytes:
        if self.prefix:
            out, self.prefix = self.prefix, b""
            if size is None or size < 0:
                return out + self.stream.read()
            return out + self.stream.read(max(0, size - len(out)))
        return self.stream.read(size)


def iter_document_summary(src: PathOrFile) -> Iterator[Tuple[str, Dict[str, str]]]:
    """Yield ``(tag, attributes)`` for extractions, datasources, parsers and results (for ``xmlstate info``)."""
    if isinstance(src, (str, os.PathLike)):
        fobj: Any = open(os.fspath(src), "rb")
    else:
        fobj = src
    try:
        ev = _Events(_maybe_gunzip(fobj))
        interesting = {"pparse", "extraction", "datasource", "parser", "result"}
        nodes = 0
        while True:
            try:
                event, elem = ev.next()
            except XmlImportError:
                break
            if event == "start":
                if elem.tag in interesting:
                    yield elem.tag, dict(elem.attrib)
                elif elem.tag == "node":
                    nodes += 1
            elif elem.tag == "pparse":
                break
        yield "nodes", {"count": str(nodes)}
    finally:
        if isinstance(src, (str, os.PathLike)):
            fobj.close()
