"""Hugging Face Transformers JSON files. See docs/formats/FORMAT-transformers.md.

Transformers is a directory convention, not a container: ``config.json``, tokenizer files and a shard index
tie weight files together. Value layout of the root (result key ``transformers``): ``{json: Node, regions}``.
The view tells the kinds apart and routes tensors to the weight files beside them.
Safetensors shard indexes belong to ``lazy/safetensors/index``; msgpack indexes to ``lazy/flax``.

The scanner claims a whole model directory: ``config.json`` is the anchor, and the weight and description files
beside it are the members (role = file name). Each member is parsed by its own format's parser under this root
(``files``). A directory without a complete set of weights is not claimed.
"""

from __future__ import annotations

import json
from typing import Any, Dict, Iterator, Optional, Type

import thirdparty.pparse.lib as pparse
from thirdparty.pparse.lib.identify import Claim, Listing, LoadPolicy, Match, ParserInfo, ProbeInput, Rank

from .meta import DESCRIPTIONS, MAX_JSON, WEIGHTS, bare_name, member_format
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


def _member(listing: Listing, name: str) -> Optional[str]:
    """The path of file ``name`` when it is here and its format's own parser recognises it."""
    entry = listing.get(name)
    known = member_format(name)
    if entry is None or entry.is_group or entry.name != name or known is None:
        return None
    return entry.path if any(module in entry.matches for module in known.claimed_by) else None


def _shards(listing: Listing, path: str) -> Optional[Dict[str, str]]:
    """The shard files that index ``path`` names, or ``None`` unless every one is here."""
    try:
        names = list(dict.fromkeys(json.loads(listing.read(path, MAX_JSON))["weight_map"].values()))
    except (OSError, ValueError, AttributeError, KeyError, TypeError, RecursionError):
        return None
    members: Dict[str, str] = {}
    for name in names:
        found = _member(listing, name) if bare_name(name) else None
        if found is None:
            return None
        members[name] = found
    return members or None


def claim(listing: Listing) -> Iterator[Claim]:
    """``config.json`` with a complete set of weights: the directory is one model."""
    anchor = listing.get("config.json")
    if anchor is None or anchor.is_group or anchor.name != "config.json" or MODULE not in anchor.matches:
        return
    if anchor.matches[MODULE].label != "Transformers config":
        return
    members: Dict[str, str] = {}
    for name in WEIGHTS:
        path = _member(listing, name)
        if path is None:
            continue
        known = member_format(name)
        if known is not None and known.forms_group:
            # Its parser groups the index with the shards first; that group then joins this one.
            group = listing.get(f"{path}#group")
            if group is None:
                return
            members[name] = group.path
        elif name.endswith(".index.json"):
            shards = _shards(listing, path)
            if shards:
                members.update({name: path, **shards})
        else:
            members[name] = path
    if not members:
        return
    for name in DESCRIPTIONS:
        path = _member(listing, name) if name != "config.json" else None
        if path is not None:
            members[name] = path
    yield Claim(MODULE, anchor.path, members)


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
            claim=claim,
        ),
    )
    registry.register_type(TransformersState)
