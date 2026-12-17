#!/usr/bin/env python3
"""Out-of-tree oracle for the Paddle formats (FORMAT-paddle.md). Never imported by pparse or its tests.

Writes ``<sample>.oracle.json`` next to every recognised sample under SAMPLE_DIR (expected output for
pparse comparison tests) and prints a one-line summary per file.

Requirements (lab only): ``protoc`` and the ``protobuf`` Python package; ``flatc`` for Paddle Lite
``.nb`` parameter checks (optional). Paddle itself is not needed.

    python -I oracle.py --proto-dir DIR SAMPLE_DIR

DIR holds ``framework_pb2.py`` generated from Paddle's ``framework.proto``
(``protoc --python_out=DIR framework.proto``). Samples are untrusted: run with ``python -I`` from a
directory that is not the sample directory. Pickles are disassembled with ``pickletools`` and never
loaded.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import pickletools
import struct
import sys

SIZES = {
    "BOOL": 1, "UINT8": 1, "INT8": 1, "FP8_E4M3FN": 1, "FP8_E5M2": 1,
    "INT16": 2, "UINT16": 2, "FP16": 2, "BF16": 2,
    "INT32": 4, "UINT32": 4, "FP32": 4,
    "INT64": 8, "UINT64": 8, "FP64": 8, "COMPLEX64": 8, "SIZE_T": 8,
    "COMPLEX128": 16,
}
NON_TENSOR = ("FEED_MINIBATCH", "FETCH_LIST", "RAW")


def sha(b: bytes) -> str:
    return hashlib.sha256(b).hexdigest()


def walk_stream(fw, b: bytes) -> tuple[list, int]:
    """Walk concatenated DenseTensor records (P2) from offset 0; return (records, end offset)."""
    vt = fw.VarType
    off, recs = 0, []
    while off < len(b):
        start = off
        version, = struct.unpack_from("<I", b, off)
        lod_level, = struct.unpack_from("<Q", b, off + 4)
        off += 12
        lod = []
        for _ in range(lod_level):
            n, = struct.unpack_from("<Q", b, off)
            lod.append(list(struct.unpack_from("<%dQ" % (n // 8), b, off + 8)))
            off += 8 + n
        tensor_version, desc_size = struct.unpack_from("<Ii", b, off)
        off += 8
        desc = vt.TensorDesc()
        desc.ParseFromString(b[off:off + desc_size])
        desc_off = off
        off += desc_size
        dtype = vt.Type.Name(desc.data_type)
        numel = 1
        for d in desc.dims:
            numel *= d
        nbytes = numel * SIZES[dtype]
        recs.append({"index": len(recs), "offset": start, "version": version, "lod_level": lod_level, "lod": lod,
                     "tensor_version": tensor_version, "desc_offset": desc_off, "desc_size": desc_size,
                     "dtype": dtype, "dims": list(desc.dims), "data_offset": off, "nbytes": nbytes,
                     "sha256": sha(b[off:off + nbytes])})
        off += nbytes
    return recs, off


def persistable_names(fw, prog) -> list:
    """Sorted persistable, non-feed/fetch/raw variable names of block 0 (save_combine order)."""
    vt = fw.VarType
    return sorted(v.name for v in prog.blocks[0].vars
                  if v.persistable and vt.Type.Name(v.type.type) not in NON_TENSOR)


def program(fw, b: bytes) -> dict:
    prog = fw.ProgramDesc()
    prog.ParseFromString(b)
    unknown = [(f.field_number, f.wire_type) for f in prog.UnknownFields()]
    blocks = []
    for blk in prog.blocks:
        blocks.append({"idx": blk.idx, "parent_idx": blk.parent_idx, "vars": len(blk.vars), "ops": len(blk.ops),
                       "op_types": sorted({o.type for o in blk.ops})})
    return {"kind": "P1 ProgramDesc", "size": len(b), "reserialised_equal": prog.SerializeToString() == b,
            "root_unknown_fields": unknown,
            "version": prog.version.version if prog.HasField("version") else None,
            "op_version_map_pairs": len(prog.op_version_map.pair) if prog.HasField("op_version_map") else None,
            "blocks": blocks, "persistable_sorted": persistable_names(fw, prog)}, prog


def mapping(fw, prog, recs: list) -> dict:
    names = persistable_names(fw, prog)
    byname = {v.name: v for v in prog.blocks[0].vars}
    mism = [i for i, (n, r) in enumerate(zip(names, recs))
            if fw.VarType.Type.Name(byname[n].type.dense_tensor.tensor.data_type) != r["dtype"]
            or list(byname[n].type.dense_tensor.tensor.dims) != r["dims"]]
    return {"names": len(names), "records": len(recs), "sorted_rule_mismatches": mism,
            "pairs": [[n, r["index"]] for n, r in zip(names, recs)]}


def pir(b: bytes) -> dict:
    d = json.loads(b)
    params, ops = [], 0

    def walk(x):
        nonlocal ops
        if isinstance(x, dict):
            if isinstance(x.get("#"), str) and "O" in x:
                ops += 1
                if x["#"] == "p":
                    t = x["O"]["TT"]["D"]
                    params.append({"name": x["A"][3], "attrs": x["A"][:3], "dtype": t[0]["#"], "dims": t[1]})
            for v in x.values():
                walk(v)
        elif isinstance(x, list):
            for v in x:
                walk(v)

    walk(d)
    return {"kind": "P4 PIR JSON", "size": len(b), "base_code": d.get("base_code"), "ops": ops,
            "parameters": params, "parameters_sorted": sorted(p["name"] for p in params)}


def pickle_summary(b: bytes) -> dict:
    ops = list(pickletools.genops(b))
    strs = [a for o, a, _ in ops if "UNICODE" in o.name]
    globs = sorted({f"{strs[i]} {strs[i + 1]}" for i in range(len(strs) - 1)
                    if strs[i].startswith(("numpy", "_codecs"))} | {str(a) for o, a, _ in ops if o.name == "GLOBAL"})
    payload = [(o.name, p, len(a)) for o, a, p in ops if o.name in ("BINBYTES", "BINBYTES8", "SHORT_BINBYTES", "BYTEARRAY8")]
    return {"kind": "P3 pickle", "size": len(b), "protocol": ops[0][1] if ops[0][0].name == "PROTO" else None,
            "stop_offset": ops[-1][2], "ends_at_eof": ops[-1][2] == len(b) - 1, "globals": globs,
            "payload_ops": len(payload), "payload_bytes": sum(n for _, _, n in payload),
            "marker_keys": [s for s in strs if s.endswith("@@")]}


def lite(b: bytes) -> dict:
    meta_version, = struct.unpack_from("<H", b, 0)
    out = {"kind": "P5 Paddle Lite .nb", "size": len(b), "meta_version": meta_version}
    if meta_version not in (1, 2):
        out["note"] = "not a meta_version 1/2 header"
        return out
    topo_size, = struct.unpack_from("<Q", b, 18)
    out.update(opt_version=b[2:18].rstrip(b"\0").decode("latin-1"), topo_offset=26, topo_size=topo_size)
    off = 26 + topo_size
    if meta_version == 2:
        version, meta_size, header_size, count, max_tensor = struct.unpack_from("<HHHHI", b, off)
        out["params_header"] = {"offset": off, "version": version, "meta_size": meta_size,
                                "header_size": header_size, "count": count, "max_tensor_size": max_tensor}
        off += 12
        recs = []
        while off + 8 <= len(b) and len(recs) < count:
            total, inner = struct.unpack_from("<II", b, off)
            recs.append({"offset": off, "total_size": total, "fb_offset": off + 4 + inner, "fb_size": total - inner})
            off += 4 + total
        out.update(param_records=recs, end=off, tiles=off == len(b))
    return out


def classify(path: str, head: bytes) -> str:
    name = os.path.basename(path)
    if head[:1] == b"\x80" and head[1:2] in (b"\x02", b"\x03", b"\x04", b"\x05"):
        return "pickle"
    if name.endswith(".json") and b'"pir"' in head:
        return "pir"
    if name.endswith(".nb"):
        return "lite"
    if head[:4] == b"\0\0\0\0" and len(head) >= 20:
        return "stream"
    if head[:1] == b"\x0a" and (name.endswith(".pdmodel") or name in ("__model__", "model")):
        return "program"
    return ""


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--proto-dir", required=True)
    ap.add_argument("sample_dir")
    args = ap.parse_args()
    sys.path.insert(0, args.proto_dir)
    import framework_pb2 as fw  # noqa: E402  (lab only)

    programs = {}
    results = {}
    for root, _, files in os.walk(args.sample_dir):
        for f in sorted(files):
            if f.endswith(".oracle.json"):
                continue
            path = os.path.join(root, f)
            b = open(path, "rb").read()
            kind = classify(path, b[:4096])
            if kind == "program":
                res, prog = program(fw, b)
                programs[path] = prog
            elif kind == "stream":
                try:
                    recs, end = walk_stream(fw, b)
                    res = {"kind": "P2 DenseTensor stream", "size": len(b), "records": recs, "end": end, "tiles": end == len(b)}
                except Exception as e:  # not a stream after all
                    res = {"kind": "unknown", "error": repr(e)}
            elif kind == "pir":
                res = pir(b)
            elif kind == "pickle":
                res = pickle_summary(b)
            elif kind == "lite":
                res = lite(b)
            else:
                continue
            res["sha256"] = sha(b)
            results[path] = res
    # Program + params pairs: <stem>.pdmodel/<stem>.pdiparams and __model__/__params__.
    for path, prog in programs.items():
        d, f = os.path.split(path)
        stem = f[:-len(".pdmodel")] if f.endswith(".pdmodel") else None
        cand = [os.path.join(d, stem + ".pdiparams")] if stem else [os.path.join(d, "__params__"), os.path.join(d, "params")]
        for c in cand:
            if c in results and results[c].get("records"):
                results[path]["mapping"] = mapping(fw, prog, results[c]["records"])
    for path, res in results.items():
        if res.get("kind", "").startswith("P4"):
            stem = path[:-len(".json")]
            p = results.get(stem + ".pdiparams")
            if p and p.get("records"):
                recs = p["records"]
                srt = sorted(res["parameters"], key=lambda x: x["name"])
                res["mapping"] = {"names": len(srt), "records": len(recs),
                                  "sorted_rule_mismatches": [i for i, (q, r) in enumerate(zip(srt, recs)) if q["dims"] != r["dims"]]}
    for path, res in sorted(results.items()):
        with open(path + ".oracle.json", "w") as fh:
            json.dump(res, fh, indent=1, sort_keys=True)
        brief = {k: res[k] for k in ("kind", "size", "tiles", "reserialised_equal", "protocol", "meta_version") if k in res}
        if "mapping" in res:
            brief["mapping_mismatches"] = len(res["mapping"]["sorted_rule_mismatches"])
        print(os.path.relpath(path, args.sample_dir), json.dumps(brief))


if __name__ == "__main__":
    main()
