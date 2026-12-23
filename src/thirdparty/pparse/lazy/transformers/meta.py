"""File names of a Transformers model directory and the parser of each."""

from __future__ import annotations

from typing import Any, NamedTuple, Optional, Tuple

# Loader order of ``from_pretrained``: the first present supplies the weights.
WEIGHTS = (
    "model.safetensors", "model.safetensors.index.json", "pytorch_model.bin", "pytorch_model.bin.index.json",
    "flax_model.msgpack", "flax_model.msgpack.index.json", "tf_model.h5", "tf_model.h5.index.json",
)
DESCRIPTIONS = (
    "config.json", "generation_config.json", "tokenizer_config.json", "tokenizer.json", "special_tokens_map.json",
    "added_tokens.json", "preprocessor_config.json", "processor_config.json",
)
MAX_JSON = 1 << 26

_LAZY = "thirdparty.pparse.lazy."


class MemberFormat(NamedTuple):
    """How a member file is parsed.

    Attributes:
        module: The parser run on it under the directory's root.
        claimed_by: The claim takes the file only if one of these parsers recognised it.
        forms_group: Whether that parser makes its own scanner group of a shard index and its shards.
    """

    module: str
    claimed_by: Tuple[str, ...]
    forms_group: bool = False


_FORMATS = (
    (".safetensors.index.json", "safetensors.index", (), True),
    (".msgpack.index.json", "flax", (), True),
    (".safetensors", "safetensors", (), False),
    (".bin", "pytorch", ("zip", "pickle"), False),
    (".msgpack", "flax", ("msgpack",), False),
    (".h5", "hdf5", ("keras",), False),
    (".json", "json", ("transformers",), False),
)


def bare_name(name: Any) -> bool:
    return isinstance(name, str) and name not in ("", ".", "..") and not any(c in name for c in "/\\\0")


def member_format(name: str) -> Optional[MemberFormat]:
    """The format of a member by its name (the convention fixes these names)."""
    for suffix, module, also, forms_group in _FORMATS:
        if name.endswith(suffix):
            return MemberFormat(_LAZY + module, tuple(_LAZY + item for item in (module, *also)), forms_group)
    return None
