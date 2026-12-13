"""Generate tiny Zarr stores and verify their logical key/value bytes."""

import argparse
import hashlib
import importlib.metadata
import json
import shutil
import struct
import warnings
from pathlib import Path

import ml_dtypes
import numpy as np
import tensorstore as ts
import zarr

BYTES = {"name": "bytes", "configuration": {"endian": "little"}}
ABSENT = (2**64 - 1, 2**64 - 1)


def file_store(path):
    return {"driver": "file", "path": str(path) + "/"}


def ocdbt_store(path):
    return {"driver": "ocdbt", "base": file_store(path)}


def kv_values(store):
    return {key.decode(): store.read(key).result().value for key in sorted(store.list().result())}


def value_map(values):
    return {
        key: {
            "size": len(value),
            "sha256": hashlib.sha256(value).hexdigest(),
            **(
                {"json": json.loads(value)}
                if key.rsplit("/", 1)[-1] in (".zarray", ".zattrs", ".zgroup", ".zmetadata", "zarr.json")
                else {"hex": value.hex()}
            ),
        }
        for key, value in values.items()
    }


def tensorstore_array(path, driver, fmt, metadata, array, *, inline_limit=None):
    kv = file_store(path) if driver == "file" else ocdbt_store(path)
    if inline_limit is not None:
        kv["config"] = {"max_inline_value_bytes": inline_limit}
        # Removing a value file must leave the tree readable.
        kv["value_data_prefix"] = "values/"
        kv["btree_node_data_prefix"] = "nodes/"
        kv["version_tree_node_data_prefix"] = "versions/"
    spec = {"driver": fmt, "kvstore": kv}
    store = ts.open({**spec, "metadata": metadata, "create": True}).result()
    store.write(array).result()
    reopened = ts.open(spec, open=True).result()
    np.testing.assert_array_equal(reopened.read().result(), array)
    values = kv_values(reopened.kvstore)
    if driver == "file":
        assert values == {key: (path / key).read_bytes() for key in values}
    return values


def ocdbt_entries(path, values):
    store = ts.KvStore.open(ocdbt_store(path)).result()
    manifest = ts.ocdbt.dump(store.base).result()
    root = manifest["versions"][-1]["root"]["location"]
    node = ts.ocdbt.dump(store.base, root).result()
    assert node["height"] == 0
    entries = {}
    for entry in node["entries"]:
        key = entry["key"].decode()
        if "inline_value" in entry:
            assert entry["inline_value"] == values[key]
            entries[key] = None
            continue
        kind, base, relative, offset, size = entry["indirect_value"].split(":")
        assert kind == "value"
        companion = Path(base) / relative
        with (path / companion).open("rb") as stream:
            stream.seek(int(offset))
            assert stream.read(int(size)) == values[key]
        entries[key] = companion
    assert entries.keys() == values.keys()
    return entries


def check_missing_chunk(path):
    spec = ocdbt_store(path)
    context = ts.Context()
    store = ts.KvStore.open(spec, context=context).result()
    assert store.read("0/1").result().state == "missing"
    assert b"0/0" in store.list().result()
    assert store.read(".zarray").result().state == "value"
    unreadable = store.read("0/0").result()
    assert unreadable.state == "value" and len(unreadable.value) == 0
    array = ts.open({"driver": "zarr", "kvstore": spec}, open=True, context=context).result()
    try:
        array.read().result()
    except ValueError as error:
        assert "Not enough data" in str(error)
    else:
        raise AssertionError("Expected the typed read to fail for the missing companion")
    return {
        "absent_key": "missing",
        "listed_key": "value",
        "listed_key_returned_bytes": len(unreadable.value),
        "typed_read": "ValueError: Not enough data",
    }


def crc32c(data):
    crc = 0xFFFFFFFF
    for value in data:
        crc ^= value
        for _ in range(8):
            crc = (crc >> 1) ^ (0x82F63B78 if crc & 1 else 0)
    return crc ^ 0xFFFFFFFF


def inspect_shard(value, location, chunks_per_shard):
    index_size = 16 * chunks_per_shard + 4
    start = 0 if location == "start" else len(value) - index_size
    end = start + index_size
    assert 0 <= start <= end <= len(value)
    entries = value[start : end - 4]
    checksum = crc32c(entries)
    assert struct.unpack_from("<I", value, end - 4)[0] == checksum
    pairs = list(struct.iter_unpack("<QQ", entries))
    spans = []
    for offset, size in pairs:
        if (offset, size) != ABSENT:
            limit = offset + size
            assert 0 <= offset <= limit <= len(value)
            assert limit <= start or offset >= end
            spans.append((offset, limit))
    # These writer outputs tile the value exactly. This is a specimen check.
    cursor = 0
    for low, high in sorted([*spans, (start, end)]):
        assert low == cursor
        cursor = high
    assert cursor == len(value)
    return pairs, {"index": [start, end], "crc32c": f"{checksum:08x}", "entries": pairs}


def zarr_python_group(path, version, array):
    group = zarr.open_group(path, mode="w", zarr_format=version)
    group.attrs["purpose"] = "research"
    child = group.create_array("weights", shape=array.shape, chunks=(2, 3), dtype="i2", fill_value=-7, compressors=None)
    child[:] = array
    with warnings.catch_warnings():
        # Zarr-Python's v3 consolidation representation is experimental.
        warnings.simplefilter("ignore", category=UserWarning)
        consolidated = zarr.consolidate_metadata(path)
    np.testing.assert_array_equal(consolidated["weights"][:], array)
    values = {str(p.relative_to(path)): p.read_bytes() for p in sorted(path.rglob("*")) if p.is_file()}
    if version == 2:
        metadata = json.loads(values[".zmetadata"])["metadata"]
        assert metadata["weights/.zarray"] == json.loads(values["weights/.zarray"])
        assert metadata[".zattrs"] == {"purpose": "research"}
    else:
        metadata = json.loads(values["zarr.json"])
        assert metadata["attributes"] == {"purpose": "research"}
        assert metadata["consolidated_metadata"]["metadata"]["weights"] == json.loads(values["weights/zarr.json"])
    return values


def check_v31_declarations(output, array):
    source = output / "v3-default.zarr"
    results = {}
    for name in ("required-codec", "shorthand-key-encoding"):
        path = output / f"v31-{name}.zarr"
        shutil.copytree(source, path)
        entry = path / "zarr.json"
        metadata = json.loads(entry.read_bytes())
        if name == "required-codec":
            metadata["codecs"][0]["must_understand"] = True
        else:
            metadata["chunk_key_encoding"] = "default"
        entry.write_text(json.dumps(metadata, sort_keys=True), encoding="utf-8")

        if name == "required-codec":
            np.testing.assert_array_equal(zarr.open_array(path, mode="r")[:], array)
            zarr_outcome = "restored expected values"
            tensorstore_error = 'Object includes extra members: "must_understand"'
        else:
            try:
                zarr.open_array(path, mode="r")
            except TypeError as error:
                assert "Expected dict" in str(error)
            else:
                raise AssertionError("Expected Zarr-Python to reject shorthand chunk key encoding")
            zarr_outcome = "expected an object for chunk_key_encoding"
            tensorstore_error = 'Expected object, but received: "default"'

        try:
            ts.open({"driver": "zarr3", "kvstore": file_store(path)}).result()
        except ValueError as error:
            assert tensorstore_error in str(error)
        else:
            raise AssertionError(f"Expected TensorStore to reject {name}")
        values = {str(p.relative_to(path)): p.read_bytes() for p in sorted(path.rglob("*")) if p.is_file()}
        results[name] = {"values": value_map(values), "zarr_python": zarr_outcome, "tensorstore": tensorstore_error}
    return results


def orbax_array(path):
    from compression import zstd

    import orbax.checkpoint as ocp

    array = np.arange(24, dtype=np.int16).reshape(4, 6)
    handler = ocp.PyTreeCheckpointHandler(use_ocdbt=True, use_zarr3=True)
    with ocp.Checkpointer(handler) as checkpointer:
        save_args = {"weights": ocp.SaveArgs(chunk_byte_size=12)}
        checkpointer.save(path, args=ocp.args.PyTreeSave({"weights": array}, save_args=save_args))
        np.testing.assert_array_equal(checkpointer.restore(path)["weights"], array)

    values = kv_values(ts.KvStore.open(ocdbt_store(path)).result())
    metadata = json.loads(values["weights/zarr.json"])
    assert metadata["zarr_format"] == 3 and metadata["data_type"] == "int16"
    assert metadata["shape"] == [4, 6]
    assert metadata["chunk_grid"]["configuration"]["chunk_shape"] == [2, 3]
    assert metadata["chunk_key_encoding"]["name"] == "default"
    (sharding,) = metadata["codecs"]
    assert sharding["name"] == "sharding_indexed"
    config = sharding["configuration"]
    assert config["index_codecs"] == [BYTES, {"name": "crc32c"}]
    assert config["chunk_shape"] == [2, 3]
    assert config["codecs"][0] == BYTES and config["codecs"][1]["name"] == "zstd"

    shards = {}
    for row, column in ((0, 0), (0, 1), (1, 0), (1, 1)):
        key = f"weights/c/{row}/{column}"
        shard = values[key]
        pairs, index = inspect_shard(shard, config.get("index_location", "end"), 1)
        [(offset, size)] = pairs
        expected = array[2 * row : 2 * row + 2, 3 * column : 3 * column + 3]
        assert zstd.decompress(shard[offset : offset + size]) == struct.pack("<6h", *expected.flat)
        shards[key] = index
    assert set(values) == {*shards, "weights/zarr.json"}
    assert all(companion is None for companion in ocdbt_entries(path, values).values())
    assert json.loads((path / "_METADATA").read_bytes())["use_zarr3"] is True
    return {
        "values": value_map(values),
        "shards": shards,
        "restored": array.tolist(),
        "item_entries": sorted(entry.name for entry in path.iterdir()),
        "all_values_inline": True,
    }


def run(output, include_orbax):
    array = np.array([[1, 2, 3, -7, -7], [4, 5, 6, -7, -7], [-7, -7, -7, 9, 10]], dtype=np.int16)
    raw_v2 = {"chunks": [2, 3], "dtype": ">i2", "compressor": None, "filters": None, "order": "F"}
    raw_v3 = {
        "chunk_grid": {"name": "regular", "configuration": {"chunk_shape": [2, 3]}},
        "data_type": "int16",
        "codecs": [BYTES],
    }
    examples = {
        "v2-slash": ("zarr", {**raw_v2, "dimension_separator": "/"}, ("0/0", "1/1")),
        "v2-dot": ("zarr", raw_v2, ("0.0", "1.1")),
        "v3-default": ("zarr3", raw_v3, ("c/0/0", "c/1/1")),
        "v3-v2-key": ("zarr3", {**raw_v3, "chunk_key_encoding": {"name": "v2"}}, ("0.0", "1.1")),
    }
    versions = ["tensorstore", "zarr", "numpy", "ml_dtypes"]
    result = {"producer_versions": {}, "expected": array.tolist(), "regular": {}, "sharded": {}, "consolidated": {}}
    for name, (fmt, layout, keys) in examples.items():
        metadata = {"shape": [3, 5], "fill_value": -7, **layout}
        raw = tensorstore_array(output / f"{name}.zarr", "file", fmt, metadata, array)
        backed = tensorstore_array(output / f"{name}.ocdbt", "ocdbt", fmt, metadata, array)
        assert raw == backed
        assert set(raw) == {*keys, "zarr.json" if fmt == "zarr3" else ".zarray"}
        if fmt == "zarr3":
            assert raw[keys[0]] == struct.pack("<6h", 1, 2, 3, 4, 5, 6)
            assert raw[keys[1]] == struct.pack("<6h", 9, 10, -7, -7, -7, -7)
        else:
            assert raw[keys[0]] == struct.pack(">6h", 1, 4, 2, 5, 3, 6)
            assert raw[keys[1]] == struct.pack(">6h", 9, -7, 10, -7, -7, -7)
        result["regular"][name] = {"backends": ["file", "ocdbt"], "values": value_map(raw)}

    result["v3_1_declarations"] = check_v31_declarations(output, array)

    path = output / "indirect.ocdbt"
    values = tensorstore_array(
        path,
        "ocdbt",
        "zarr",
        {"shape": [3, 5], "fill_value": -7, **raw_v2, "dimension_separator": "/"},
        array,
        inline_limit=0,
    )
    entries = ocdbt_entries(path, values)
    assert all(companion is not None for companion in entries.values())
    chunk = entries["0/0"]
    assert chunk.parent == Path("values")
    assert chunk != entries[".zarray"]
    broken = output / "missing-companion.ocdbt"
    shutil.copytree(path, broken)
    (broken / chunk).unlink()
    result["missing_companion"] = check_missing_chunk(broken)

    for location in ("start", "end"):
        sharding = {
            "name": "sharding_indexed",
            "configuration": {
                "chunk_shape": [2, 3],
                "codecs": [BYTES],
                "index_codecs": [BYTES, {"name": "crc32c"}],
                "index_location": location,
            },
        }
        metadata = {
            **raw_v3,
            "shape": [3, 5],
            "fill_value": -7,
            "codecs": [sharding],
            "chunk_grid": {"name": "regular", "configuration": {"chunk_shape": [4, 6]}},
        }
        values = tensorstore_array(output / f"shard-{location}.zarr", "file", "zarr3", metadata, array)
        assert set(values) == {"c/0/0", "zarr.json"}
        shard = values["c/0/0"]
        pairs, index = inspect_shard(shard, location, 4)
        first, middle1, middle2, last = pairs
        assert middle1 == middle2 == ABSENT
        assert first[1] == last[1] == 12
        assert shard[first[0] : first[0] + first[1]] == struct.pack("<6h", 1, 2, 3, 4, 5, 6)
        assert shard[last[0] : last[0] + last[1]] == struct.pack("<6h", 9, 10, -7, -7, -7, -7)
        result["sharded"][location] = {"values": value_map(values), **index}

    for version in (2, 3):
        values = zarr_python_group(output / f"consolidated-v{version}.zarr", version, array)
        result["consolidated"][str(version)] = value_map(values)

    values = tensorstore_array(
        output / "bf16.zarr",
        "file",
        "zarr3",
        {
            "shape": [3],
            "data_type": "bfloat16",
            "codecs": [BYTES],
            "chunk_grid": {"name": "regular", "configuration": {"chunk_shape": [3]}},
        },
        np.array([1.0, -2.0, 0.5], dtype=ml_dtypes.bfloat16),
    )
    assert values["c/0"] == struct.pack("<3H", 0x3F80, 0xC000, 0x3F00)
    result["bfloat16"] = value_map(values)
    if include_orbax:
        result["orbax"] = orbax_array(output / "orbax")
        versions += ["orbax-checkpoint", "jax", "jaxlib"]
    result["producer_versions"] = {name: importlib.metadata.version(name) for name in versions}
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    parser.add_argument("--orbax", action="store_true")
    args = parser.parse_args()
    output = args.output.resolve()
    output.mkdir()
    assert crc32c(b"123456789") == 0xE3069283
    print(json.dumps(run(output, args.orbax), indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
