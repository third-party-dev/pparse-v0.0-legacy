"""Generate and inspect small stores using the upstream TensorStore wheel."""

import argparse
import importlib.metadata
import json
from pathlib import Path

import tensorstore as ts


def open_store(path, *, context=None, **config):
    return ts.KvStore.open(
        {
            "driver": "ocdbt",
            "base": {"driver": "file", "path": str(path) + "/"},
            "config": config,
        },
        context=context,
    ).result()


def write_many(store, pairs):
    with ts.Transaction() as txn:
        batch = store.with_transaction(txn)
        for key, value in pairs:
            batch.write(key, value)


def produce(output):
    settings = dict(max_inline_value_bytes=8, version_tree_arity_log2=1)
    values = [(b"array/config", b"inline"), (b"array/weights", bytes(range(64)))]
    for name, compression in (("raw", None), ("zstd", {"id": "zstd", "level": 3})):
        store = open_store(output / name, compression=compression, **settings)
        write_many(store, values)

    history = open_store(output / "history", compression=None, max_decoded_node_bytes=128, **settings)
    write_many(history, [(f"batch/{index:02d}/params/weights".encode(), bytes([index]) * 64) for index in range(18)])
    for index in range(10):
        history.write(b"batch/revision", str(index).encode()).result()

    numbered = open_store(output / "numbered", compression=None, manifest_kind="numbered", **settings)
    for index in range(4):
        numbered.write(b"key", bytes([index]) * 32).result()

    context = ts.Context()
    target = open_store(output / "merged", context=context, compression=None, **settings)
    process = open_store(output / "merged" / "ocdbt.process_0", context=context, compression=None, **settings)
    write_many(process, values)
    process.experimental_copy_range_to(target).result()


def dump_store(path):
    store = ts.KvStore.open({"driver": "ocdbt", "base": {"driver": "file", "path": str(path) + "/"}}).result()
    nodes = {}
    manifest = ts.ocdbt.dump(store.base).result()

    def visit(obj):
        if isinstance(obj, dict):
            for value in obj.values():
                visit(value)
        elif isinstance(obj, list):
            for value in obj:
                visit(value)
        elif isinstance(obj, str) and obj.startswith(("btreenode:", "versionnode:", "value:")):
            if obj not in nodes:
                node = ts.ocdbt.dump(store.base, obj).result()
                nodes[obj] = node
                visit(node)

    visit(manifest)
    values = {key.hex(): store.read(key).result().value.hex() for key in store.list().result()}
    return {"manifest": manifest, "nodes": nodes, "values": values}


def as_json(value):
    if isinstance(value, bytes):
        return {"hex": value.hex()}
    raise TypeError(type(value))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path)
    args = parser.parse_args()
    output = args.directory.resolve()
    output.mkdir()
    produce(output)
    for name in ("raw", "zstd", "history", "numbered", "merged"):
        result = dump_store(output / name)
        result["producer"] = importlib.metadata.version("tensorstore")
        (output / f"{name}.oracle.json").write_text(json.dumps(result, default=as_json, indent=2) + "\n")


if __name__ == "__main__":
    main()
