#!/usr/bin/env python3
"""SentencePiece Lite ``.spm.fb`` files: one ``sentencepiece.lite.ModelProto`` FlatBuffer (docs/formats/FORMAT-sentencepiece.md).

``spm_to_fb`` / ``sentencepiece.convert_to_flatbuffer`` re-encode a ``.model`` for the Lite runtime: the vocabulary
becomes parallel vectors (``pieces``, ``scores`` or ``int_scores``, ``types``), the special ids move from
``TrainerSpec`` to the model, and three prebuilt double-array tries are added. The parse is the generic flatbuffers
reader with the shipped schema (``data/fbs/sentencepiece_lite``). There is no file identifier.
"""

from __future__ import annotations

from typing import Any, Dict, Iterator, List, Optional

import thirdparty.pparse.lib as pparse
from thirdparty.pparse.lazy.flatbuffers import SENTENCEPIECE_LITE_OPTIONS
from thirdparty.pparse.lazy.flatbuffers.state import FlatbuffersParsingBlob
from thirdparty.pparse.lib.derive import SourceWindow
from thirdparty.pparse.view import fbs
from thirdparty.pparse.view.base import View

# lite/sentencepiece_lite.fbs: ``PieceType`` and ``ModelType`` (both ``byte``).
PIECE_TYPES = {0: "DEFAULT", 1: "NORMAL", 2: "UNKNOWN", 3: "CONTROL", 4: "USER_DEFINED", 5: "UNUSED", 6: "BYTE"}
MODEL_TYPES = {1: "UNIGRAM", 2: "BPE", 3: "WORD", 4: "CHAR", 5: "MAXMATCH"}
# Schema defaults: a builder leaves a field out when it equals its default (the converter does not force defaults).
MODEL_DEFAULTS = {"unk_id": 0, "model_type": 1, "has_direct_mappings": False, "bos_id": -1, "eos_id": -1, "pad_id": -1}
NORMALIZER_DEFAULTS = {"add_dummy_prefix": True, "remove_extra_whitespaces": True, "escape_whitespaces": True,
                       "treat_whitespace_as_suffix": False}  # fmt: skip
BLOBS = ("pieces_trie_blob", "prefix_matcher_trie_blob", "char_bigram_trie_blob", "is_direct_mapping")


class SentencePieceLite(View):
    """SentencePiece Lite ``.spm.fb`` (flatbuffers with the shipped ``sentencepiece_lite`` schema)."""

    PARSER_MODULE = "thirdparty.pparse.lazy.flatbuffers"
    RESULT_KEY = "flatbuffers"
    DEFAULT_NAME = "unnamed.spm.fb"
    PARSER_OPTIONS = dict(SENTENCEPIECE_LITE_OPTIONS)

    # ----- helpers -----
    def _model(self) -> Dict[str, Any]:
        return fbs.root_table(self)

    def _field(self, key: str) -> Any:
        return fbs.get(self._model(), key, MODEL_DEFAULTS.get(key))

    def _vector(self, key: str) -> Optional[list]:
        value = fbs.get(self._model(), key)
        return None if value is None else [fbs.unwrap(item) for item in value]

    # ----- vocabulary -----
    def piece_count(self) -> int:
        return len(self._vector("pieces") or ())

    def pieces(self) -> Iterator[Dict[str, Any]]:
        """One entry per piece: ``id`` (position), ``piece``, ``score`` (float, or the BPE integer rank) and ``type``."""
        pieces = self._vector("pieces") or []
        scores = self._vector("scores") or self._vector("int_scores") or []
        types = self._vector("types") or []
        for index, piece in enumerate(pieces):
            kind = types[index] if index < len(types) else None
            yield dict(id=index, piece=piece, score=scores[index] if index < len(scores) else None,
                       type=PIECE_TYPES.get(kind, kind))  # fmt: skip

    def type_counts(self) -> Dict[str, Any]:
        counts: Dict[Any, int] = {}
        for entry in self.pieces():
            counts[entry["type"]] = counts.get(entry["type"], 0) + 1
        return counts

    # ----- settings -----
    def normalizer_spec(self) -> Dict[str, Any]:
        spec = fbs.unwrap(self._model().get("normalizer_spec"))
        if not isinstance(spec, dict):
            return {}
        out: Dict[str, Any] = {"name": fbs.get(spec, "name")}
        out.update({key: fbs.get(spec, key, default) for key, default in NORMALIZER_DEFAULTS.items()})
        charsmap = fbs.unwrap(spec.get("precompiled_charsmap"))
        out["precompiled_charsmap_bytes"] = None if charsmap is None else len(charsmap)
        return out

    def metadata(self) -> Dict[str, Any]:
        """Counts, model type, special ids (schema defaults applied), normalizer settings and trie sizes."""
        kind = self._field("model_type")
        out: Dict[str, Any] = {"piece_count": self.piece_count(), "types": self.type_counts(), "model_type": kind,
                               "model_type_name": MODEL_TYPES.get(kind, kind)}  # fmt: skip
        for key in ("unk_id", "bos_id", "eos_id", "pad_id", "has_direct_mappings"):
            out[key] = self._field(key)
        out["unk_surface"] = fbs.get(self._model(), "unk_surface")
        out["scores"] = "int_scores" if self._vector("int_scores") else "scores" if self._vector("scores") else None
        out["normalizer_spec"] = self.normalizer_spec()
        for key in BLOBS:
            out[key + "_bytes"] = self._blob_size(key)
        return out

    def _blob_size(self, key: str) -> Optional[int]:
        """Byte count of a ``[ubyte]`` field, without reading a deferred one."""
        node = self._model().get(key)
        if node is None:
            return None
        state = node.ctx().state() if isinstance(node, pparse.Node) and node.ctx() is not None else None
        if isinstance(state, FlatbuffersParsingBlob):
            return state.nbytes
        value = fbs.unwrap(node)
        return None if value is None else len(value)

    def problems(self) -> List[str]:
        """What the Lite runtime would refuse (sentencepiece_lite.fbs comments, ``ToFlatbuffer``): parallel vectors of
        unequal length, an id outside the vocabulary, or an unknown model type."""
        out: List[str] = []
        count = self.piece_count()
        if not 1 <= count <= 16_000_000:
            out.append(f"vocabulary size {count} is outside [1, 16000000]")
        for key in ("scores", "int_scores", "types"):
            vector = self._vector(key)
            if vector is not None and len(vector) != count:
                out.append(f"{key} has {len(vector)} entries for {count} pieces")
        if self._vector("scores") is None and self._vector("int_scores") is None:
            out.append("neither scores nor int_scores is present")
        for key in ("unk_id", "bos_id", "eos_id", "pad_id"):
            value = self._field(key)
            if not -1 <= value < count:
                out.append(f"{key} {value} is outside the vocabulary")
        if self._field("model_type") not in MODEL_TYPES:
            out.append(f"model_type {self._field('model_type')} is not in the schema")
        return out

    # ----- regions and coverage -----
    def file_map(self) -> List[Dict[str, Any]]:
        """Regions tiling the file: the root offset, flatbuffers objects (merged), the trie and charsmap bytes as
        ``data``, and alignment holes as ``padding`` (from ``view/fbs.extents``, which reads only structure)."""
        window = SourceWindow(self._extraction)
        found, _ = fbs.extents(window, self.root_node().ctx().parser().schema)
        root = dict(kind="structure", name="root offset", offset=0, length=4, evidence="E5")  # no file identifier
        return fbs.file_map(window, found, extra=[root], head=0)

    def coverage(self) -> Dict[str, Any]:
        return fbs.coverage(self.file_map())
