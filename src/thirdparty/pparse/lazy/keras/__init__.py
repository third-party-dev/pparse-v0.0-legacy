"""Keras model and weights files (docs/formats/FORMAT-keras.md).

Keras is a composition of parsers that already exist, so this package reads no bytes of its own beyond the
signature. The root node picks the carrier and queues its parser as a required child:

- an HDF5 file (legacy ``.h5`` model or weights, Keras 3 ``.weights.h5``, a weights shard) -> ``hdf5``;
- a zip (the native ``.keras``) -> ``zip``, then the stored or deflated ``model.weights.h5`` member -> ``hdf5``;
- a JSON object (the ``.weights.json`` shard index) -> ``json``.

Value layout: ``{"kind": "hdf5" | "zip" | "index", "hdf5": node, "zip": node, "json": node, "members": {name: {...}}}``;
only the keys of the kind in use are present (a zip without ``model.weights.h5`` has ``hdf5`` of ``None``).
``members`` maps each zip member name to ``name``, ``child`` (index of its child extraction), ``compression`` and ``size``.

Layers, tensors, graph and provenance are read from this tree by ``view/keras.py``; nothing is executed.
"""

from __future__ import annotations

from typing import Any, Optional, Type

import thirdparty.pparse.lib as pparse
from thirdparty.pparse.lazy.keras import meta
from thirdparty.pparse.lazy.keras.state import KerasParsingStart, KerasParsingState
from thirdparty.pparse.lib.identify import LoadPolicy, Match, ParserInfo, ProbeInput, Rank

MODULE = "thirdparty.pparse.lazy.keras"
HDF5 = "thirdparty.pparse.lazy.hdf5"
ZIP = "thirdparty.pparse.lazy.zip"
JSON = "thirdparty.pparse.lazy.json"


@pparse.parser_factory(MODULE)
def configure_pparser(**kwargs: Any) -> Type[pparse.Parser]:

    class Parser(pparse.Parser):


        @staticmethod
        def match_extension(fname: str) -> bool:
            name = (fname or "").lower()
            return name.endswith((".keras", ".weights.h5", ".weights.json"))


        @staticmethod
        def match_magic(cursor: pparse.Cursor) -> bool:
            return False


        def make_root_node(
            self, parent: Optional[pparse.Node] = None, init_state: Type[KerasParsingState] = KerasParsingStart
        ) -> pparse.Node:
            return self.new_node(parent, reader=self.source().open(), state=init_state, value={})


        def __init__(self, source: pparse.Extraction, id: str = "keras") -> None:
            super().__init__(source, id, KerasParsingState)


        @staticmethod
        def from_reader(reader: pparse.Reader, parent: Optional[Any] = None, name: str = "data.keras") -> pparse.Parser:
            return Parser(pparse.BytesExtraction.for_reader(name, reader, parent=parent))

    return Parser


def probe(sample: ProbeInput) -> Optional[Match]:
    """Keras files, STRUCTURE when the carrier's own names say so.

    - zip: member names (central directory, else local headers) include ``config.json``, ``metadata.json`` and
      ``model.weights.h5``;
    - HDF5: the head holds the legacy attribute names (``keras_version`` with ``model_weights`` or ``layer_names``)
      or the Keras 3 root group names ``vars`` and ``layers``;
    - JSON: the head holds ``"weight_map"`` and ``"metadata"`` and the name ends in ``.weights.json``.
    """
    head = sample.head
    if head.startswith(meta.ZIP_SIGNATURE):
        from thirdparty.pparse.lazy.zip.container import central_directory_names, local_header_names

        names = central_directory_names(sample)
        if names is None:
            names = local_header_names(head) or None
        if meta.zip_is_keras(names):
            return Match(Rank.STRUCTURE, "zip with config.json, metadata.json, model.weights.h5", "Keras model")
        if names is None and sample.suffix == ".keras":
            return Match(Rank.MAGIC, "zip with extension .keras", "Keras model")
        return None
    if head.startswith(meta.HDF5_SIGNATURE):
        kind = meta.hdf5_kind(head)
        if kind == "legacy":
            return Match(Rank.STRUCTURE, "HDF5 with keras_version and model_weights/layer_names", "Keras HDF5 model")
        if kind == "weights":
            return Match(Rank.STRUCTURE, "HDF5 with root groups vars and layers", "Keras weights")
        return None
    if sample.name.lower().endswith(".weights.json") and meta.is_index(head):
        return Match(Rank.STRUCTURE, "weight_map and metadata", "Keras weights shard index")
    return None


INFO = ParserInfo(
    MODULE,
    probe=probe,
    label="Keras",
    supersedes=(ZIP, HDF5, JSON),
    default_load=LoadPolicy("depth", max_depth=16),
    partial_ok=True,
)


def register(registry: pparse.TypeRegistry) -> None:
    """Register the Keras parser and its states with ``registry``."""
    registry.register_parser(MODULE, configure_pparser, INFO)
    registry.register_type(KerasParsingState)
