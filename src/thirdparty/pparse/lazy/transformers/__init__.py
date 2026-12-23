"""Hugging Face Transformers JSON files. See docs/formats/FORMAT-transformers.md.

Transformers is a directory convention, not a container: ``config.json``, tokenizer files and a shard index
tie weight files together. Value layout of the root (result key ``transformers``): ``{json: Node, regions}``.
The view tells the kinds apart and routes tensors to the weight files beside them.
Safetensors shard indexes belong to ``lazy/safetensors/index``; msgpack indexes to ``lazy/flax``.
"""

from __future__ import annotations

from typing import Any, Optional, Type

import thirdparty.pparse.lib as pparse
from thirdparty.pparse.lib.identify import LoadPolicy, Match, ParserInfo, ProbeInput, Rank

from .state import Start, TransformersState

MODULE = "thirdparty.pparse.lazy.transformers"


def kind_of(head: bytes) -> Optional[str]:
    """The kind a JSON head's keys point to."""

    def has(*keys: str) -> bool:
        return all(f'"{key}"'.encode() in head for key in keys)

    if has("weight_map"):
        # Keras also indexes .h5 shards; only Transformers names them tf_model.
        return "index" if (b'.bin"' in head or b'"tf_model' in head) else None
    if has("architectures") and (has("model_type") or has("transformers_version")):
        return "config"
    if has("added_tokens", "model", "version") and (has("pre_tokenizer") or has("normalizer")):
        return "tokenizer"
    if has("tokenizer_class") or has("bos_token", "eos_token", "unk_token"):
        return "tokenizer_config"
    if has("transformers_version") and (has("eos_token_id") or has("do_sample") or has("_from_model_config")):
        return "generation_config"
    if has("model_type", "transformers_version"):
        return "config"
    return None


def probe(sample: ProbeInput) -> Optional[Match]:
    head = bytes(sample.head)
    if head.lstrip()[:1] != b"{":
        return None
    kind = kind_of(head)
    if kind is None:
        return None
    return Match(Rank.STRUCTURE, f"Transformers {kind} keys", f"Transformers {kind}")


@pparse.parser_factory(MODULE)
def configure_pparser(**kwargs: Any) -> Type[pparse.Parser]:
    class Parser(pparse.Parser):
        def __init__(self, source: pparse.Extraction, id: str = "transformers") -> None:
            super().__init__(source, id, TransformersState)

        @staticmethod
        def match_magic(cursor: pparse.Cursor) -> bool:
            return False

        @staticmethod
        def match_extension(fname: str) -> bool:
            return False  # ".json" says nothing; the keys do

        def make_root_node(self, parent: Optional[pparse.Node] = None) -> pparse.Node:
            return self.new_node(parent, reader=self.source().open(), value={}, state=Start)

    return Parser


def register(registry: pparse.TypeRegistry) -> None:
    registry.register_parser(
        MODULE,
        configure_pparser,
        ParserInfo(
            MODULE,
            probe=probe,
            label="Hugging Face Transformers",
            supersedes=("thirdparty.pparse.lazy.json",),
            default_load=LoadPolicy("depth", max_depth=64),
        ),
    )
    registry.register_type(TransformersState)
