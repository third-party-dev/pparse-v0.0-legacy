import io
import json
import os
import struct

import pytest
from fixtures_batch import BATCH
from format_checks import check_probe, check_truncation
from pparse_fixtures import safetensors_bytes

from thirdparty.pparse.lazy.safetensors.index import probe as probe_safetensors_index
from thirdparty.pparse.lazy.transformers import probe
from thirdparty.pparse.lib.identify import ProbeInput
from thirdparty.pparse.view.transformers import Transformers

NAMES = {"transformers-config", "transformers-bin-index"}
CONFIG = BATCH["transformers-config"][3]
BIN_INDEX = BATCH["transformers-bin-index"][3]


def model_dir(tmp_path, weight_map=None, total=None):
    (tmp_path / "config.json").write_bytes(CONFIG)
    (tmp_path / "s1.safetensors").write_bytes(safetensors_bytes({"a": (2,)}, metadata={"format": "pt"}))
    index = dict(metadata={} if total is None else dict(total_size=total), weight_map=weight_map or {"a": "s1.safetensors"})
    (tmp_path / "model.safetensors.index.json").write_text(json.dumps(index))
    return tmp_path


def test_probe_and_no_false_positives():
    tokenizer = json.dumps(dict(version="1.0", added_tokens=[], normalizer=None, model=dict(type="BPE"))).encode()
    generation = json.dumps(dict(transformers_version="4", eos_token_id=1)).encode()
    check_probe(probe, NAMES, [CONFIG, BIN_INDEX, tokenizer, generation], name="x.json")


def test_safetensors_index_does_not_take_bin_shards():
    sample = ProbeInput("pytorch_model.bin.index.json", None, len(BIN_INDEX), BIN_INDEX, b"")
    assert probe_safetensors_index(sample) is None


def test_model_directory(tmp_path):
    view = Transformers(tolerant=False).open_fpath(str(model_dir(tmp_path)))
    metadata = view.metadata()
    assert metadata["model_type"] == "bert" and metadata["weight_source"] == "model.safetensors.index.json"
    (tensor,) = view.tensors()
    assert tensor["errors"] == [] and tensor["shape"] == [2]
    assert len(view.tensor_data(tensor)) == tensor["nbytes"]
    assert view.validate() == []


def test_bad_routes_are_reported(tmp_path):
    routes = {"a": "s1.safetensors", "b": "gone.safetensors", "c": "../up.safetensors"}
    view = Transformers(tolerant=False).open_fpath(str(model_dir(tmp_path, routes, total=1)))
    assert [bool(t["errors"]) for t in view.tensors()] == [False, True, True]
    assert any("unavailable" in issue for issue in view.validate())


def test_one_file_and_custom_code():
    raw = json.dumps(dict(architectures=["M"], model_type="m", auto_map={"AutoModel": "x.Y"})).encode()
    view = Transformers(tolerant=False).from_bytesio(io.BytesIO(raw), "config.json")
    assert view.metadata()["custom_code"] == {"AutoModel": "x.Y"} and view.tensors() == []
    check_truncation(Transformers, raw, "config.json", cuts=200)


def test_empty_directory(tmp_path):
    with pytest.raises(Exception, match="no Transformers"):
        Transformers().open_fpath(str(tmp_path))


@pytest.mark.skipif(not os.environ.get("TRANSFORMERS_SAMPLE_DIR"), reason="set TRANSFORMERS_SAMPLE_DIR to a model repo")
def test_public_repository():
    view = Transformers(tolerant=False).open_fpath(os.environ["TRANSFORMERS_SAMPLE_DIR"])
    assert view.tensors() and not any(t["errors"] for t in view.tensors())


def test_bin_shards_are_read(tmp_path):
    """A sharded ``.bin`` checkpoint: every tensor's dtype, shape and bytes come from its PyTorch shard."""
    from pparse_fixtures import pytorch_zip_bytes

    (tmp_path / "config.json").write_text('{"model_type": "bert", "architectures": ["BertModel"]}')
    (tmp_path / "pytorch_model-00001-of-00001.bin").write_bytes(pytorch_zip_bytes())
    shard = {name: "pytorch_model-00001-of-00001.bin" for name in ("layer.weight", "layer.bias")}
    (tmp_path / "pytorch_model.bin.index.json").write_text(json.dumps({"metadata": {"total_size": 24}, "weight_map": shard}))
    view = Transformers(tolerant=False).open_fpath(str(tmp_path / "config.json"))
    found = {item["name"]: item for item in view.tensors()}
    assert (found["layer.weight"]["type"], found["layer.weight"]["shape"], found["layer.weight"]["nbytes"]) == ("F32", [2, 2], 16)
    assert view.problems == [] and view.tensor_data(found["layer.weight"]) == struct.pack("<4f", 1, 2, 3, 4)
