"""BigDL model, companion and graph commands."""

from __future__ import annotations

import json
from typing import Any

from thirdparty.pparse.cli.formats import register_format


def register_pparse_bigdl(subparsers: Any) -> None:
    formats = register_format(subparsers, "bigdl")
    graph = formats.add_parser("graph", help="export graph scopes and edges as JSON")
    graph.add_argument("path")
    graph.set_defaults(func=bigdl_graph)
    tensors = formats.add_parser("tensors", help="list tensor descriptors and storage references as JSON")
    tensors.add_argument("--weights", help="optional external BigDL weight file")
    tensors.add_argument("path")
    tensors.set_defaults(func=bigdl_tensors)
    verify = formats.add_parser("verify-weights", help="verify a companion file's stored MD5")
    verify.add_argument("path")
    verify.set_defaults(func=bigdl_verify_weights)


def bigdl_graph(args: Any) -> None:
    from thirdparty.pparse.view.bigdl import BigDL

    print(json.dumps(BigDL(tolerant=False).open_fpath(args.path).graph(), indent=2))


def bigdl_tensors(args: Any) -> None:
    from thirdparty.pparse.view.bigdl import BigDL

    model = BigDL(weights=args.weights, tolerant=False).open_fpath(args.path)
    print(json.dumps([tensor.metadata for tensor in model.tensors()], indent=2))


def bigdl_verify_weights(args: Any) -> None:
    from thirdparty.pparse.view.bigdl import BigDLWeights

    if not BigDLWeights(tolerant=False).open_fpath(args.path).verify_checksum():
        raise SystemExit("BigDL weight checksum mismatch")
    print("BigDL weight checksum matches")
