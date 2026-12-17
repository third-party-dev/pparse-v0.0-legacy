#!/usr/bin/env python3
"""SentencePiece ``.model`` files: one ``sentencepiece.ModelProto`` (docs/formats/FORMAT-sentencepiece.md).

The parse is the generic protobuf parser with the shipped schema (``data/proto/sentencepiece``). There are no
tensors and no graph: the view exposes the vocabulary (id = position in ``pieces``), the provenance carried by
``trainer_spec`` / ``normalizer_spec``, and the byte regions the schema does not explain (the precompiled
normalization trie, unknown fields) with a coverage figure.
"""

from __future__ import annotations

import struct
from typing import Any, Dict, Iterator, List, Optional

import thirdparty.pparse.lib as pparse
from thirdparty.pparse.lazy.protobuf.state import UNKNOWN_FIELDS
from thirdparty.pparse.lib.derive import SourceWindow
from thirdparty.pparse.view.base import View

# ModelProto.SentencePiece.Type (sentencepiece_model.proto); an absent ``type`` is NORMAL.
PIECE_TYPES = {1: "NORMAL", 2: "UNKNOWN", 3: "CONTROL", 4: "USER_DEFINED", 5: "UNUSED", 6: "BYTE"}
# TrainerSpec.ModelType.
MODEL_TYPES = {1: "UNIGRAM", 2: "BPE", 3: "WORD", 4: "CHAR"}
# ``TrainerSpec`` special ids and their proto2 defaults (sentencepiece_model.proto); -1 disables a piece.
SPECIAL_IDS = {"unk_id": 0, "bos_id": 1, "eos_id": 2, "pad_id": -1}
DEFAULT_MODEL_TYPE = 1  # UNIGRAM
# TrainerSpec fields copied into ``metadata()`` (scalars and short strings only).
TRAINER_KEYS = (
    "model_prefix", "model_type", "vocab_size", "character_coverage", "byte_fallback", "split_by_whitespace",
    "split_by_unicode_script", "split_by_number", "treat_whitespace_as_suffix", "hard_vocab_limit",
    "unk_piece", "bos_piece", "eos_piece", "pad_piece", "unk_surface",
)  # fmt: skip
NORMALIZER_KEYS = ("name", "add_dummy_prefix", "remove_extra_whitespaces", "escape_whitespaces")
CHARSMAP_ALIGN = 1024  # the trie size is a multiple of 1024 (normalizer.cc, FORMAT-sentencepiece.md, E3)


class SentencePiece(View):
    """SentencePiece ``.model`` (protobuf with the shipped ``sentencepiece_model.pb`` schema)."""

    PARSER_MODULE = "thirdparty.pparse.lazy.protobuf"
    RESULT_KEY = "protobuf"
    DEFAULT_NAME = "unnamed.model"
    PARSER_OPTIONS = {
        "ext_list": [".model"],
        "init_msgtype": ".sentencepiece.ModelProto",
        "pkg_namespace": "thirdparty.pparse.data",
        "relative_path": "proto/sentencepiece_model.pb",
    }

    # ----- helpers -----
    def _model(self) -> Dict[str, Any]:
        return self.root_node().value

    @staticmethod
    def _message(model: Dict[str, Any], key: str) -> Dict[str, Any]:
        node = model.get(key)
        return node.value if isinstance(node, pparse.Node) else {}

    def size(self) -> Optional[int]:
        from thirdparty.pparse.lib.derive import source_window

        return source_window(self._extraction)[2]

    # ----- vocabulary -----
    def piece_count(self) -> int:
        return len(self._model().get("pieces", []))

    def pieces(self) -> Iterator[Dict[str, Any]]:
        """One entry per piece: ``id`` (position), ``piece``, ``score`` (None when absent) and ``type`` name."""
        for index, node in enumerate(self._model().get("pieces", [])):
            value = node.value
            kind = value.get("type", 1)
            yield dict(id=index, piece=value.get("piece"), score=value.get("score"), type=PIECE_TYPES.get(kind, kind))

    def type_counts(self) -> Dict[str, int]:
        counts: Dict[str, int] = {}
        for entry in self.pieces():
            counts[entry["type"]] = counts.get(entry["type"], 0) + 1
        return counts

    # ----- provenance -----
    def trainer_spec(self) -> Dict[str, Any]:
        return self._message(self._model(), "trainer_spec")

    def normalizer_spec(self) -> Dict[str, Any]:
        return self._message(self._model(), "normalizer_spec")

    def metadata(self) -> Dict[str, Any]:
        """Provenance and settings: ``trainer_spec``, ``normalizer_spec`` and counts. Input paths are kept as stored."""
        model = self._model()
        trainer = self.trainer_spec()
        out: Dict[str, Any] = {"piece_count": self.piece_count(), "types": self.type_counts()}
        for key in TRAINER_KEYS:
            if key in trainer:
                out[key] = trainer[key]
        if trainer:  # a missing field means the proto2 default
            kind = trainer.get("model_type", DEFAULT_MODEL_TYPE)
            out["model_type_name"] = MODEL_TYPES.get(kind, kind)
            for key, default in SPECIAL_IDS.items():
                value = trainer.get(key, default)
                out[key] = value if value < 1 << 31 else value - (1 << 64)  # int32 stored as a 64-bit varint
        if "input" in trainer:
            out["input"] = list(trainer["input"])
        for name in ("normalizer_spec", "denormalizer_spec"):
            spec = self._message(model, name)
            if spec:
                out[name] = {key: spec[key] for key in NORMALIZER_KEYS if key in spec}
        sample = self._message(model, "self_test_data")
        if sample:
            out["self_test_samples"] = len(sample.get("samples", []))
        return out

    # ----- regions and coverage -----
    def _charsmaps(self) -> Iterator[tuple]:
        model = self._model()
        for name in ("normalizer_spec", "denormalizer_spec"):
            blob = self._message(model, name).get("precompiled_charsmap")
            if isinstance(blob, pparse.Node) and blob.has_length():
                yield name, blob

    def regions(self) -> List[Dict[str, Any]]:
        """Opaque ranges (extraction-relative): each charsmap's trie and string pool, and unknown fields."""
        window = SourceWindow(self._extraction)
        out: List[Dict[str, Any]] = []
        for name, blob in self._charsmaps():
            offset, length = blob.tell() - window.start, blob.length()
            head = window.read(blob.tell(), 4)
            trie = struct.unpack("<I", head)[0] if len(head) == 4 else None
            if trie is not None and trie % CHARSMAP_ALIGN == 0 and 0 < trie <= length - 4:
                out.append(dict(kind="opaque", name=f"{name}.charsmap trie", offset=offset + 4, length=trie,
                                evidence="E3: u32 trie_size, multiple of 1024, fits the blob"))  # fmt: skip
                out.append(dict(kind="opaque", name=f"{name}.charsmap string pool", offset=offset + 4 + trie,
                                length=length - 4 - trie, evidence="E3: remainder of the blob after the trie"))  # fmt: skip
            else:
                out.append(dict(kind="opaque", name=f"{name}.precompiled_charsmap", offset=offset, length=length,
                                evidence="E1: layout check failed"))  # fmt: skip
        stack = [self.root_node().value]
        while stack:
            value = stack.pop()
            for entry in value.get(UNKNOWN_FIELDS, []):
                out.append(dict(kind="opaque", name=f"unknown field {entry['number']}", offset=entry["offset"] - window.start,
                                length=entry["length"], evidence="E1: field number not in the schema"))  # fmt: skip
            stack.extend(v.value for v in value.values() if isinstance(v, pparse.Node) and v.is_complete() and isinstance(v.value, dict))
        size = self.size()
        if size is not None:  # a cut file: a declared length can run past the bytes there are
            for region in out:
                if region["offset"] + region["length"] > size:
                    region["length"] = max(0, size - region["offset"])
                    region["evidence"] += "; truncated by the end of the data"
            out = [region for region in out if region["length"] > 0]
        return sorted(out, key=lambda region: region["offset"])

    def coverage(self) -> Dict[str, Optional[int]]:
        """``size``, ``opaque`` bytes (the regions above), ``known`` = the rest, and ``fraction`` known."""
        size = self.size()
        opaque = sum(region["length"] for region in self.regions())
        known = None if size is None else size - opaque
        return dict(size=size, known=known, opaque=opaque, fraction=None if not size else known / size)
