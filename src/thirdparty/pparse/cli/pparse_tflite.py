from __future__ import annotations

import logging

log = logging.getLogger(__name__)

from typing import Any

from thirdparty.pparse.cli.formats import register_format, run_view, view_command


def register_pparse_tflite(subparsers: Any) -> None:
    tflite_subparser = register_format(subparsers, "tflite")

    summary_parser = tflite_subparser.add_parser("summary", help="tflite summary: version, subgraphs, metadata, file map")
    summary_parser.add_argument("path")
    summary_parser.set_defaults(func=tflite_summary)

    graph_parser = tflite_subparser.add_parser("graph", help="tflite graph as JSON (nodes, edges, subgraphs, signatures)")
    graph_parser.add_argument("path")
    graph_parser.set_defaults(func=tflite_graph)


def tflite_view(args: Any) -> None:
    """`pparse tflite view` (generated; see thirdparty.pparse.cli.formats)."""
    run_view(view_command("tflite", "view"), args)


def _open(args: Any) -> Any:
    from thirdparty.pparse.utils import activate_logging
    from thirdparty.pparse.view.tflite import TFLite

    activate_logging(args)
    obj = TFLite().open_fpath(args.path)
    obj.print_errors()
    return obj


def tflite_summary(args: Any) -> None:
    """`pparse tflite summary PATH`."""
    obj = _open(args)
    meta = obj.metadata()
    print(f"TFLite schema version {meta['version']}: {meta['description']!r}")
    for sg in obj.subgraphs():
        print(f"  subgraph {sg.index} {sg.name!r}: {len(sg.tensors)} tensors, {len(sg.operators)} operators, inputs {sg.inputs} outputs {sg.outputs}")
    for name, entry in meta["entries"].items():
        print(f"  metadata {name}: {entry['size']} bytes" + (f" = {entry['text']!r}" if "text" in entry else ""))
    for sig in meta["signatures"]:
        print(f"  signature {sig['key']!r} -> subgraph {sig['subgraph']}")
    problems = obj.check_graph()
    print(f"  graph checks: {'ok' if not problems else f'{len(problems)} problem(s)'}")
    for problem in problems[:20]:
        print(f"    {problem}")
    cov = obj.coverage()
    print(f"  file map ({cov['total']} bytes, {cov['fraction']:.1%} understood): {cov['by_kind']}")
    for r in obj.file_map():
        if r["kind"] not in ("data", "structure") and not (r["kind"] == "padding" and r["length"] < 16):  # skip alignment
            print(f"    {r['offset']:>12} +{r['length']:<10} {r['kind']:<9} {r['name']}")


def tflite_graph(args: Any) -> None:
    """`pparse tflite graph PATH`: the Graph export as JSON."""
    import json

    obj = _open(args)
    print(json.dumps(obj.graph(), indent=1))
