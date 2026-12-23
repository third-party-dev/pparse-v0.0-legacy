"""Extract verified ML.NET fixture facts with ZIP and struct alone."""

import hashlib
import json
import struct
import sys
from pathlib import Path
from zipfile import ZipFile


# loader -> (first, last) version with the default-value arrays; categorical splits from the last
# (Microsoft.ML.FastTree e33e0ef VerDefaultValueSerialized / VerCategoricalSplitSerialized).
TREES = {
    "FastTreeRegressionExec": (0x10004, 0x10005),
    "FastTreeBinaryExec": (0x10004, 0x10005),
    "FastTreeRankerExec": (0x10004, 0x10005),
    "FastTreeTweedieExec": (0x10002, 0x10003),
    "FastForestBinaryExec": (0x10005, 0x10006),
    "FastForestRegressionExec": (0x10005, 0x10006),
}
TREE_ARRAYS = (
    ("thresholds", 4),
    ("raw_thresholds", 4),
    ("default_values", 4),
    ("leaf_values", 8),
    ("split_gain", 8),
    ("gain_pvalue", 8),
    ("previous_leaf_value", 8),
)


def inspect(path):
    tensors = {}
    models = {}

    def add(key, shape, payload):
        tensors[key] = {"shape": shape, "sha256": hashlib.sha256(payload).hexdigest()}
    with ZipFile(path) as package:
        for name in package.namelist():
            data = package.read(name)
            name = name.replace("\\", "/")
            if not data.startswith(b"ML\0MODEL"):
                continue
            offset, length = struct.unpack_from("<qq", data, 16)
            tail, limit = struct.unpack_from("<qq", data, 128)
            assert data[tail:limit] == b"LEDOM\0LM" and limit == len(data)
            loader = data[80:104].split(b"\0")[0].decode()
            (version,) = struct.unpack_from("<I", data, 72)
            models[name] = loader
            body = data[offset : offset + length]
            if loader == "MulticlassLinear":
                size, features, classes = struct.unpack_from("<iii", body)
                first_weight = 24 + 4 * classes
                assert size == 4 and len(body) - first_weight == features * classes * 4
                for key, shape, payload in (
                    ("bias", [classes], body[12 : 12 + 4 * classes]),
                    ("weights", [classes, features], body[first_weight:]),
                ):
                    tensors[f"{name}:{key}"] = {"shape": shape, "sha256": hashlib.sha256(payload).hexdigest()}
            elif loader == "LinearRegressionExec":
                size, _, features, indices, count = struct.unpack_from("<ifiii", body)
                assert size == 4 and indices == 0 and count == features and len(body) == 20 + 4 * features
                tensors[f"{name}:weights"] = {"shape": [features], "sha256": hashlib.sha256(body[20:]).hexdigest()}
            elif loader in TREES and TREES[loader][0] <= version <= TREES[loader][1]:
                categorical = version >= TREES[loader][1]
                size, count = struct.unpack_from("<ii", body)
                assert size == 4
                at = 8
                for index in range(count):
                    kind, leaves = struct.unpack_from("<Bi", body, at)
                    assert kind in (0, 2) and leaves > 0
                    at += 21
                    for _ in range(3):
                        (n,) = struct.unpack_from("<i", body, at)
                        at += 4 + 4 * n
                    if categorical:
                        (nodes,) = struct.unpack_from("<i", body, at)
                        at += 4 + 4 * nodes
                        for _ in range(nodes):
                            (n,) = struct.unpack_from("<i", body, at)
                            at += 4 + 4 * n + 8
                    fields = list(TREE_ARRAYS) + ([("label_distribution", 8), ("instance_weights", 8)] if kind == 2 else [])
                    for field, width in fields:
                        (n,) = struct.unpack_from("<i", body, at)
                        at += 4
                        if field == "leaf_values":
                            assert n >= leaves
                        if field in ("leaf_values", "label_distribution") and n:
                            add(f"{name}:tree_{index}/{field}", [n], body[at : at + n * width])
                        at += n * width
                at += 20  # bias, init string id, options string id, feature count
                if loader == "FastForestRegressionExec":
                    at += 5
                assert at == len(body), (name, at, len(body))
            elif loader == "AffineNormExec":
                width, features, morph = struct.unpack_from("<iii", body)
                at = 12 + 4 * max(morph, 0)
                (n,) = struct.unpack_from("<i", body, at)
                add(f"{name}:scale", [n], body[at + 4 : at + 4 + width * n])
                at += 4 + width * n
                (m,) = struct.unpack_from("<i", body, at)
                if m:
                    add(f"{name}:offset", [m], body[at + 4 : at + 4 + width * m])
                assert at + 4 + width * m == len(body)
            elif loader == "TermManager":
                (maps,) = struct.unpack_from("<i", body)
                at = 4
                for index in range(maps):
                    kind = body[at]
                    at += 1
                    if kind == 0:
                        (n,) = struct.unpack_from("<i", body, at)
                        at += 4 + 4 * n
                        continue
                    length = body[at]  # one-byte LEB128 codec name length and parameter length
                    codec = body[at + 1 : at + 1 + length].decode()
                    at += 1 + length
                    assert body[at] == 0 and codec in ("Single", "Int32")
                    (n,) = struct.unpack_from("<i", body, at + 1)
                    at += 5
                    add(f"{name}:terms_{index}", [n], body[at : at + 4 * n])
                    at += 4 * n
                assert at == len(body)
    return {"models": models, "tensors": tensors}


if __name__ == "__main__":
    directory = Path(sys.argv[1])
    results = {path.name: inspect(path) for path in sorted(directory.glob("*.zip"))}
    (directory / "mlnet.oracle.json").write_text(json.dumps(results, indent=2) + "\n")
