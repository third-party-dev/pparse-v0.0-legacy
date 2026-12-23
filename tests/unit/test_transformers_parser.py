import io
import json
import os
import struct

import pytest
from fixtures_batch import BATCH, DATA
from format_checks import check_probe, check_truncation
from pparse_fixtures import safetensors_bytes

from thirdparty.pparse.lazy.safetensors.index import probe as probe_safetensors_index
from thirdparty.pparse.lazy.transformers import probe
from thirdparty.pparse.lib import save_xml_string
from thirdparty.pparse.lib.audit import audit
from thirdparty.pparse.lib.identify import ProbeInput
from thirdparty.pparse.scan import ScanConfig, Scanner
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


# ----- the scanner's claim on a model directory -----


def scan(path):
    result = Scanner(ScanConfig()).scan(str(path))
    return {g.claim.parser.split("lazy.")[1]: g for g in result.groups.values()}, result


def bin_dir(tmp_path, shards=("pytorch_model-00001-of-00001.bin",)):
    from pparse_fixtures import pytorch_zip_bytes

    (tmp_path / "config.json").write_bytes(CONFIG)
    (tmp_path / "pytorch_model-00001-of-00001.bin").write_bytes(pytorch_zip_bytes())
    weight_map = {f"t{i}": name for i, name in enumerate(shards)}
    (tmp_path / "pytorch_model.bin.index.json").write_text(json.dumps({"metadata": {}, "weight_map": weight_map}))
    return tmp_path


def test_claim_takes_the_shard_group_and_descriptions(tmp_path):
    model_dir(tmp_path)
    (tmp_path / "tokenizer_config.json").write_text('{"tokenizer_class": "BertTokenizer"}')
    (tmp_path / "README.md").write_text("not part of the model format")
    (tmp_path / "other.json").write_text('{"a": 1}')
    groups, result = scan(tmp_path)
    group = groups["transformers"]
    assert group.claim.anchor.endswith("/config.json") and group.result["status"] == "matched"
    assert set(group.claim.members) == {"model.safetensors.index.json", "tokenizer_config.json"}
    files = next(iter(group.extraction.results().values())).value["files"]
    # The shard group keeps its own parse, and the directory's root refers to it.
    shards = groups["safetensors.index"].extraction
    assert files["model.safetensors.index.json"] is shards.results()["safetensors_index"]
    assert files["tokenizer_config.json"].is_complete()
    rows = {r["path"].rsplit("/", 1)[-1]: r["status"] for r in result.report if r.get("kind") == "file"}
    assert rows["config.json"] == rows["s1.safetensors"] == "claimed" and rows["other.json"] == "matched"
    assert audit(group.extraction).ok, str(audit(group.extraction))


def test_claim_parses_bin_shards(tmp_path):
    groups, _ = scan(bin_dir(tmp_path))
    (group,) = groups.values()
    assert set(group.claim.members) == {"pytorch_model.bin.index.json", "pytorch_model-00001-of-00001.bin"}
    root = next(iter(group.extraction.results().values()))
    shard = root.value["files"]["pytorch_model-00001-of-00001.bin"]
    assert shard.is_complete() and shard.ctx().parser().module().endswith("lazy.pytorch")
    assert audit(group.extraction).ok, str(audit(group.extraction))
    save_xml_string(group.extraction, fidelity="index")


def test_claim_takes_single_weight_files(tmp_path):
    (tmp_path / "config.json").write_bytes(CONFIG)
    (tmp_path / "model.safetensors").write_bytes(safetensors_bytes({"a": (2,)}))
    (tmp_path / "tf_model.h5").write_bytes((DATA / "hdf5" / "compact.h5").read_bytes())
    groups, _ = scan(tmp_path)
    assert set(groups["transformers"].claim.members) == {"model.safetensors", "tf_model.h5"}
    assert groups["transformers"].result["status"] == "matched"


@pytest.mark.parametrize(
    "name", ["no weights", "missing bin shard", "missing safetensors shard", "outside path", "not a config", "bad weights"]
)
def test_directories_that_are_not_a_complete_model_are_not_claimed(name, tmp_path):
    if name == "no weights":
        (tmp_path / "config.json").write_bytes(CONFIG)
    elif name == "missing bin shard":
        bin_dir(tmp_path, ("pytorch_model-00001-of-00001.bin", "gone.bin"))
    elif name == "missing safetensors shard":
        model_dir(tmp_path, {"a": "s1.safetensors", "b": "gone.safetensors"})
    elif name == "outside path":
        bin_dir(tmp_path, ("../up.bin",))
    elif name == "not a config":
        bin_dir(tmp_path)
        (tmp_path / "config.json").write_text('{"port": 80}')
    else:
        (tmp_path / "config.json").write_bytes(CONFIG)
        (tmp_path / "pytorch_model.bin").write_bytes(b"not weights" * 10)
    assert "transformers" not in scan(tmp_path)[0]
