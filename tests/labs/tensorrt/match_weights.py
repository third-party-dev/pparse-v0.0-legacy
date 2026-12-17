"""Compare public MobileSAM ONNX initializer bytes with its THGW section."""

import argparse
import hashlib
import json
from pathlib import Path
import struct

import onnx


def match_weights(onnx_path, ngne_path, thgw_path):
    source = onnx_path.read_bytes()
    model = onnx.load_model_from_string(source)
    weights = thgw_path.read_bytes()
    engine = ngne_path.read_bytes()
    leading = struct.unpack_from("<Q", engine, 222)[0]
    table_size = struct.unpack_from("<Q", engine, 238)[0]
    slots = {leading + offset: slot for slot, offset in
             struct.iter_unpack("<QQ", engine[246:246 + table_size - 32])}
    matches = []
    for tensor in model.graph.initializer:
        raw = tensor.raw_data
        if len(raw) < 32 or not any(raw):
            continue
        offset = weights.find(raw)
        if offset < 0 or weights.find(raw, offset + 1) >= 0:
            continue
        matches.append({
            "name": tensor.name, "shape": list(tensor.dims), "onnx_dtype": tensor.data_type,
            "offset": offset, "length": len(raw), "slot": slots.get(offset),
            "sha256": hashlib.sha256(raw).hexdigest(),
        })
    matches.sort(key=lambda tensor: tensor["offset"])
    return {
        "onnx_sha256": hashlib.sha256(source).hexdigest(),
        "thgw_sha256": hashlib.sha256(weights).hexdigest(),
        "thgw_length": len(weights),
        "onnx_node_count": len(model.graph.node),
        "onnx_initializer_count": len(model.graph.initializer),
        "matches": matches,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("onnx", type=Path)
    parser.add_argument("ngne", type=Path)
    parser.add_argument("thgw", type=Path)
    args = parser.parse_args()
    print(json.dumps(match_weights(args.onnx, args.ngne, args.thgw), indent=2))


if __name__ == "__main__":
    main()
