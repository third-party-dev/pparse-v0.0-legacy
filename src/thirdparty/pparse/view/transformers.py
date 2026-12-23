"""Transformers: one JSON file, or a model directory with its configuration and weight routing."""

from __future__ import annotations

import json
import os
from typing import Any, Dict, List, Optional

import thirdparty.pparse.lib as pparse
from thirdparty.pparse.view.base import View
from thirdparty.pparse.view.espresso import _plain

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
READ_ERRORS = (OSError, ValueError, KeyError, pparse.UnsupportedFormatException, pparse.EndOfDataException)


def _bare(name: Any) -> bool:
    return isinstance(name, str) and name not in ("", ".", "..") and not any(c in name for c in "/\\\0")


class Transformers(View):
    """``open_fpath`` takes a model directory, ``config.json`` or a shard index."""

    PARSER_MODULE = "thirdparty.pparse.lazy.transformers"
    RESULT_KEY = "transformers"
    DEFAULT_NAME = "config.json"

    def __init__(self, tolerant: bool = True) -> None:
        super().__init__(tolerant=tolerant)
        self.directory: Optional[str] = None
        self._opened: Optional[str] = None
        self._files: Dict[str, Any] = {}
        self.problems: List[str] = []

    def open_fpath(self, fpath: str, recursion: Any = None) -> Any:
        if os.path.isdir(fpath):
            anchors = ("config.json", *[name for name in WEIGHTS if name.endswith(".json")])
            found = next((n for n in anchors if os.path.isfile(os.path.join(fpath, n))), None)
            if found is None:
                raise pparse.UnsupportedFormatException(f"no Transformers config or shard index in {fpath}")
            fpath = os.path.join(fpath, found)
        self.directory = os.path.dirname(os.path.abspath(fpath))
        self._opened = os.path.basename(fpath)
        return super().open_fpath(fpath, recursion=recursion)

    def document(self) -> Dict[str, Any]:
        found = _plain(self.root_node().value.get("json"))
        return found if isinstance(found, dict) else {}

    def regions(self) -> List[Dict[str, Any]]:
        return [dict(region) for region in self.root_node().value.get("regions", [])]

    def _read_json(self, name: str) -> Optional[Dict[str, Any]]:
        if name == self._opened:
            return self.document()
        path = self.directory and os.path.join(self.directory, name)
        if not path or not os.path.isfile(path):
            return None
        try:
            if os.path.getsize(path) > MAX_JSON:
                raise ValueError("larger than the 64 MiB limit")
            with open(path, "rb") as handle:
                found = json.load(handle)
        except (OSError, ValueError, RecursionError) as error:
            self.problems.append(f"{name}: {error}")
            return None
        return found if isinstance(found, dict) else None

    def files(self) -> Dict[str, str]:
        """Known files beside the opened one: name -> ``description`` or ``weights``."""
        if self.directory is None:
            return {}
        found = {}
        for names, role in ((DESCRIPTIONS, "description"), (WEIGHTS, "weights")):
            found.update({name: role for name in names if os.path.isfile(os.path.join(self.directory, name))})
        return found

    def weight_source(self) -> Optional[str]:
        """The file that routes the weights: the opened index, else loader precedence."""
        if self._opened in WEIGHTS:
            return self._opened
        return next((name for name in WEIGHTS if name in self.files()), None)

    def metadata(self) -> Dict[str, Any]:
        config = self._read_json("config.json") if self.directory else self.document()
        config = config or {}
        keys = (
            "architectures", "model_type", "transformers_version", "torch_dtype", "dtype", "_name_or_path",
            "quantization_config", "vocab_size", "hidden_size", "num_hidden_layers",
        )
        info: Dict[str, Any] = {key: config[key] for key in keys if key in config}
        if "auto_map" in config:
            info["custom_code"] = config["auto_map"]  # names Python files the loader would execute
        if self.directory is None:
            info["keys"] = sorted(self.document())
            return info
        tokenizer = self._read_json("tokenizer.json")
        if tokenizer:
            model = tokenizer.get("model") or {}
            vocabulary = model.get("vocab")
            info["tokenizer"] = dict(
                model=model.get("type"), added_tokens=len(tokenizer.get("added_tokens") or []),
                vocabulary_size=len(vocabulary) if isinstance(vocabulary, (dict, list)) else None,
            )
        settings = self._read_json("tokenizer_config.json")
        if settings:
            info["tokenizer_class"] = settings.get("tokenizer_class")
        info["files"] = self.files()
        info["weight_source"] = self.weight_source()
        return info

    def _shard_tensors(self, name: str) -> Dict[str, Dict[str, Any]]:
        """``tensor name -> record`` of one weight file, through that format's own view."""
        if name in self._files:
            return self._files[name]
        records: Dict[str, Dict[str, Any]] = {}
        path = os.path.join(self.directory or "", name)
        try:
            if not _bare(name) or not os.path.isfile(path):
                raise ValueError("file is missing")
            if name.endswith(".safetensors"):
                from thirdparty.pparse.view.safetensors import SafeTensors

                view = SafeTensors(tolerant=False).open_fpath(path)
                for tensor_name in view.tensor_names():
                    tensor = view.tensor(tensor_name)
                    offsets = tensor.get_offsets()
                    records[tensor_name] = dict(
                        type=tensor.get_type(), shape=list(tensor.get_shape()), nbytes=offsets[1] - offsets[0],
                        read=tensor.get_data_bytes,
                    )
            elif name.endswith(".bin"):
                from thirdparty.pparse.view.pytorch import PyTorch

                view = PyTorch(tolerant=False).open_fpath(path)
                for tensor_name in view.tensor_names():
                    tensor = view.tensor(tensor_name)
                    records[tensor_name] = dict(
                        type=tensor.get_type(), shape=list(tensor.get_shape()), nbytes=None,
                        read=lambda item=tensor: bytes(item.get_data_bytes().getbuffer()),
                    )
            elif name.endswith(".msgpack"):
                from thirdparty.pparse.view.flax import Flax

                view = Flax(tolerant=False).open_fpath(path)
                for found in view.tensors():
                    records[found["name"].replace("/", ".")] = dict(
                        type=found["type"], shape=found["shape"], nbytes=found["nbytes"],
                        read=lambda item=found, owner=view: owner.tensor_data(item),
                    )
            else:
                raise ValueError("this weight format is not read here")
        except READ_ERRORS as error:
            self.problems.append(f"{name}: {error}")
        self._files[name] = records
        return records

    def routes(self) -> Dict[str, str]:
        """``tensor name -> weight file``."""
        source = self.weight_source()
        if source is None:
            return {}
        if not source.endswith(".index.json"):
            return {name: source for name in self._shard_tensors(source)}
        mapping = (self._read_json(source) or {}).get("weight_map")
        return dict(mapping) if isinstance(mapping, dict) else {}

    def tensors(self) -> List[Dict[str, Any]]:
        records = []
        for name, shard in self.routes().items():
            found = self._shard_tensors(shard).get(name) if _bare(shard) else None
            record = dict(name=name, data_file=shard, type=None, shape=None, nbytes=None, errors=[])
            if found is None:
                record["errors"].append("shard file or tensor missing")
            else:
                record.update({key: value for key, value in found.items() if key != "read"})
            records.append(record)
        return records

    def tensor_data(self, tensor: Dict[str, Any]) -> Optional[bytes]:
        shard = tensor.get("data_file")
        found = self._shard_tensors(shard).get(tensor["name"]) if _bare(shard) else None
        return None if found is None else found["read"]()

    def validate(self) -> List[str]:
        """Disagreements between the index and its shards."""
        issues = []
        routes = self.routes()
        for shard in sorted({s for s in routes.values() if _bare(s)}):
            extra = [name for name in self._shard_tensors(shard) if routes.get(name) != shard]
            if extra:
                issues.append(f"{shard}: {len(extra)} tensors the index does not route here")
        missing = [t["name"] for t in self.tensors() if t["errors"]]
        if missing:
            issues.append(f"{len(missing)} indexed tensors are unavailable")
        source = self.weight_source()
        if source and source.endswith(".index.json"):
            total = ((self._read_json(source) or {}).get("metadata") or {}).get("total_size")
            sizes = [t["nbytes"] for t in self.tensors()]
            if total is not None and all(size is not None for size in sizes) and sum(sizes) != total:
                issues.append(f"metadata.total_size is {total}, the tensors hold {sum(sizes)} bytes")
        return issues + self.problems
