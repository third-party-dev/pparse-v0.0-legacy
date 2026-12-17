"""Extract verified ML.NET fixture facts with ZIP and struct alone."""

import hashlib
import json
import struct
import sys
from pathlib import Path
from zipfile import ZipFile


def inspect(path):
    tensors = {}
    models = {}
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
            elif loader == "FastTreeRegressionExec":
                size, count = struct.unpack_from("<ii", body)
                assert size == 4
                at = 8
                for index in range(count):
                    kind, leaves = struct.unpack_from("<Bi", body, at)
                    assert kind == 0 and leaves > 0
                    at += 21
                    for width in (4, 4, 4):
                        (n,) = struct.unpack_from("<i", body, at)
                        at += 4 + width * n
                    (categorical,) = struct.unpack_from("<i", body, at)
                    assert categorical == 0
                    at += 4
                    for field, width in (
                        ("thresholds", 4),
                        ("raw_thresholds", 4),
                        ("default_values", 4),
                        ("leaf_values", 8),
                        ("split_gain", 8),
                        ("gain_pvalue", 8),
                        ("previous_leaf_value", 8),
                    ):
                        (n,) = struct.unpack_from("<i", body, at)
                        at += 4
                        if field == "leaf_values":
                            payload = body[at : at + n * width]
                            assert n >= leaves and len(payload) == n * width
                            tensors[f"{name}:tree_{index}/{field}"] = {
                                "shape": [n],
                                "sha256": hashlib.sha256(payload).hexdigest(),
                            }
                        at += n * width
                assert at + 20 == len(body)
    return {"models": models, "tensors": tensors}


if __name__ == "__main__":
    directory = Path(sys.argv[1])
    results = {path.name: inspect(path) for path in sorted(directory.glob("*.zip"))}
    (directory / "mlnet.oracle.json").write_text(json.dumps(results, indent=2) + "\n")
