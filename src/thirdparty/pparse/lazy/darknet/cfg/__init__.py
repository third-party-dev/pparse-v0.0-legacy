"""Darknet ``.cfg`` files: sections of ``key=value`` options describing a network layer by layer.

Value layout of the root (result key ``darknet_cfg``)::

    {"sections": [Node, ...], "crlf": bool, "tail_unterminated": bool, "next_line": int}

Section node value (the first is ``[net]``, ``index`` -1; the others are layers 0, 1, ...)::

    {"type": "convolutional", "header": "[convolutional]", "index": 3, "line": 17, "lines": 9,
     "options": {"filters": "64", ...}, "duplicate_keys": [[key, value]], "warnings": [...], "errors": [...],
     "crlf": bool, "unterminated": bool}

See docs/formats/FORMAT-darknet.md "cfg grammar". The layout engine (``lazy/darknet/meta.py``) turns the
sections into shapes and tensors.
"""

from __future__ import annotations

import re
from typing import Any, Optional, Type

import thirdparty.pparse.lib as pparse
from thirdparty.pparse.lazy.darknet import meta
from thirdparty.pparse.lazy.darknet.cfg.state import DarknetCfgParsingPreamble, DarknetCfgParsingState
from thirdparty.pparse.lib.identify import LoadPolicy, Match, ParserInfo, ProbeInput, Rank

MODULE = "thirdparty.pparse.lazy.darknet.cfg"
KNOWN = {
    "convolutional", "connected", "maxpool", "avgpool", "route", "shortcut", "upsample", "yolo", "region", "detection",
    "reorg", "softmax", "dropout", "cost", "batchnorm", "local", "rnn", "gru", "lstm", "crnn", "conv_lstm",
    "deconvolutional", "normalization", "crop", "activation", "logistic", "implicit",
}  # fmt: skip


@pparse.parser_factory(MODULE)
def configure_pparser(**kwargs: Any) -> Type[pparse.Parser]:

    class Parser(pparse.Parser):

        @staticmethod
        def match_extension(fname: str) -> bool:
            return bool(fname) and fname.endswith(".cfg")

        @staticmethod
        def match_magic(cursor: pparse.Cursor) -> bool:
            return _plausible(bytes(cursor.peek(4096)))

        def make_root_node(
            self,
            parent: Optional[pparse.Node] = None,
            init_state: Type[DarknetCfgParsingState] = DarknetCfgParsingPreamble,
        ) -> pparse.Node:
            init_state = self._init_state_as_cls(init_state)
            root = pparse.Node(
                self._source.open(), self, parent=parent,
                default_value=dict(sections=[], crlf=False, tail_unterminated=False, next_line=1),
            )  # fmt: skip
            root.ctx()._next_state(init_state)
            return root

        def __init__(self, source: pparse.Extraction, id: str = "darknet_cfg") -> None:
            super().__init__(source, id, DarknetCfgParsingState)

        @staticmethod
        def from_reader(reader: pparse.Reader, parent: Optional[Any] = None, name: str = "data.cfg") -> pparse.Parser:
            return Parser(pparse.BytesExtraction.for_reader(name, reader, parent=parent))

        @staticmethod
        def from_fpath(fpath: str, parent: Optional[Any] = None) -> pparse.Parser:
            """A parser over the file at ``fpath``; with ``parent`` the extraction is linked as its child."""
            data_source = pparse.FileData(path=fpath)
            data_range = pparse.Range(data_source.open(), data_source.length)
            provenance = None
            if parent is not None:
                parent_extraction = parent if isinstance(parent, pparse.Extraction) else parent.ctx().parser().source()
                provenance = pparse.File(fpath, relative_to=parent_extraction)
            return Parser(pparse.BytesExtraction.for_reader(fpath, data_range, parent=parent, provenance=provenance))

    return Parser


HEADER = re.compile(rb"^\[([A-Za-z_0-9]+)\]$")


def _plausible(head: bytes) -> bool:
    """``[net]``/``[network]`` as the first non-comment line and a known layer header after it."""
    lines = [re.sub(rb"[ \t\r]", b"", line) for line in head.split(b"\n")]
    lines = [line for line in lines if line and line[:1] not in b"#;"]
    if not lines or lines[0].lower() not in (b"[net]", b"[network]"):
        return False
    return any(
        (m := HEADER.match(line)) and meta.canonical(m.group(1).decode("ascii", "replace")) in KNOWN
        for line in lines[1:]
    )


def probe(sample: ProbeInput) -> Optional[Match]:
    """``[net]`` then a known layer header in the head (STRUCTURE); a bare ``.cfg`` suffix gives no match."""
    if _plausible(sample.head):
        return Match(Rank.STRUCTURE, "[net] followed by layer sections", "Darknet cfg")
    return None


INFO = ParserInfo(MODULE, probe=probe, label="Darknet cfg", default_load=LoadPolicy("full"), partial_ok=False)


def register(registry: pparse.TypeRegistry) -> None:
    registry.register_parser(MODULE, configure_pparser, INFO)
    registry.register_type(DarknetCfgParsingState)
