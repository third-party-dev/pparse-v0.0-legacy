"""PaddlePaddle program + parameters group parser (docs/formats/FORMAT-paddle.md).

A group is a program (the anchor: a protobuf ``ProgramDesc`` or a PIR JSON) with the files saved beside it:
the parameters (a DenseTensor stream, see ``lazy/paddle/tensors``), an optional ``.pdiparams.info`` pickle, or one
tensor stream per variable (legacy ``__model__`` directories).

Value layout of the root (result key ``paddle``)::

    program_format: "protobuf" | "pir"
    program: Node          the program parse (lazy/protobuf ProgramDesc, or lazy/json)
    params: Node | None    the DenseTensor stream parse
    info: Node | None      the ``.pdiparams.info`` pickle parse
    vars: {name: Node}     per-variable streams (legacy directories); {} otherwise
    persistable: [{name, dtype, dims}] | None     sorted persistable variables of block 0 (the names of the records)

The name <-> record mapping is derived by ``view.paddle.PaddleModel`` from finished records (plan decision D6).
"""

from __future__ import annotations

from typing import Any, Iterator, Optional, Type

import thirdparty.pparse.lib as pparse
from thirdparty.pparse.lazy.paddle import program
from thirdparty.pparse.lazy.paddle.state import PaddleParsingState, PaddleSetup
from thirdparty.pparse.lib.identify import Claim, Listing, LoadPolicy, ParserInfo, Rank

MODULE = "thirdparty.pparse.lazy.paddle"
PROTOBUF = "thirdparty.pparse.lazy.protobuf"
JSON = "thirdparty.pparse.lazy.json"
TENSORS = "thirdparty.pparse.lazy.paddle.tensors"
PICKLE = "thirdparty.pparse.lazy.pickle"
MAX_PROGRAM_BYTES = 64 << 20


@pparse.parser_factory(MODULE)
def configure_pparser(**kwargs: Any) -> Type[pparse.Parser]:
    class Parser(pparse.Parser):
        @staticmethod
        def match_extension(fname: str) -> bool:
            return bool(fname) and fname.endswith(".pdmodel")

        @staticmethod
        def match_magic(cursor: pparse.Cursor) -> bool:
            return False  # a program has no signature; the claim pairs it with its parameters

        def make_root_node(
            self, parent: Optional[pparse.Node] = None, init_state: Type[PaddleParsingState] = PaddleSetup
        ) -> pparse.Node:
            init_state = self._init_state_as_cls(init_state)
            root = pparse.Node(self._source.open(), self, default_value={}, parent=parent)
            root.ctx()._next_state(init_state)
            return root

        def __init__(self, source: pparse.Extraction, id: str = "paddle") -> None:
            super().__init__(source, id, PaddleParsingState)

        @staticmethod
        def from_reader(reader: pparse.Reader, parent: Optional[Any] = None, name: str = "data.pdmodel") -> pparse.Parser:
            return Parser(pparse.BytesExtraction.for_reader(name, reader, parent=parent))

    return Parser


# ----- claims -----


def _program_kind(listing: Listing, entry: Any, names: Any) -> Optional[str]:
    """``"protobuf"`` or ``"pir"`` when ``entry`` is a program file, else ``None``."""
    from thirdparty.pparse.lazy.protobuf import _paddle_program_start

    name = entry.name
    if name.endswith(".json"):
        if name[: -len(".json")] + ".pdmodel" in names:
            return None  # the .pdmodel of the same stem is the program
        sample = listing.sample(entry.path)
        return "pir" if sample is not None and program.is_pir_head(sample.head) else None
    if name.endswith(".pdmodel") or name in ("__model__", "model"):
        sample = listing.sample(entry.path)
        if sample is not None and _paddle_program_start(sample.head, sample.size):
            return "protobuf"
    return None


def _is_stream(entry: Any, structure_only: bool = False) -> bool:
    match = entry.matches.get(TENSORS)
    return match is not None and match.rank >= (Rank.STRUCTURE if structure_only else Rank.EXTENSION)


def claim(listing: Listing) -> Iterator[Claim]:
    """Pair a program with its parameters (STRUCTURE).

    - ``<stem>.pdmodel`` or PIR ``<stem>.json`` + ``<stem>.pdiparams`` (+ ``<stem>.pdiparams.info``);
    - ``__model__``/``model`` + ``__params__``/``params``;
    - ``__model__`` + one stream per persistable variable, named after the variable (roles ``var:<name>``).

    A program without parameters is left to the protobuf parser.
    """
    entries = [e for e in listing.entries if not e.is_group]
    names = {e.name: e for e in entries}
    for entry in entries:
        kind = _program_kind(listing, entry, names)
        if kind is None:
            continue
        siblings = program.sibling_names(entry.name)
        members = {}
        params = next((names[n] for n in siblings["params"] if n in names and _is_stream(names[n])), None)
        if params is not None:
            members["params"] = params.path
            info = next((names[n] for n in siblings["info"] if n in names), None)
            if info is not None:
                members["info"] = info.path
            yield Claim(MODULE, entry.path, members, frozenset({"params"}), Rank.STRUCTURE)
            continue
        if kind == "protobuf" and entry.name == "__model__":
            variables = _variable_members(listing, entry, names)
            if variables:
                yield Claim(MODULE, entry.path, variables, frozenset(), Rank.STRUCTURE)


def _variable_members(listing: Listing, entry: Any, names: Any) -> dict:
    """Roles ``var:<name>`` for the persistable variables that have a stream file beside ``__model__``."""
    try:
        raw = listing.read(entry.path, MAX_PROGRAM_BYTES)
    except (OSError, ValueError):
        return {}
    found = {}
    for name in program.raw_persistable_names(raw):
        sibling = names.get(name)
        if sibling is not None and _is_stream(sibling, structure_only=True):
            found[f"var:{name}"] = sibling.path
    return found


INFO = ParserInfo(
    MODULE,
    label="Paddle program with parameters",
    default_load=LoadPolicy("full"),
    partial_ok=False,
    claim=claim,
)


def register(registry: pparse.TypeRegistry) -> None:
    registry.register_parser(MODULE, configure_pparser, INFO)
    registry.register_type(PaddleParsingState)
