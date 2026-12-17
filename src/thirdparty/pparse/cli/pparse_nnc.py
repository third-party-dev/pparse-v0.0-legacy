from __future__ import annotations

from typing import Any

from thirdparty.pparse.cli.formats import register_format, run_view, view_command


def register_pparse_nnc(subparsers: Any) -> None:
    nnc_subparser = register_format(subparsers, "nnc")

    for name, func, text in (
        ("summary", nnc_summary, "nnc summary: versions, graph, provenance, regions"),
        ("graph", nnc_graph, "nnc graph as JSON (nodes, edges)"),
    ):
        parser = nnc_subparser.add_parser(name, help=text)
        parser.add_argument("path")
        parser.set_defaults(func=func)


def nnc_view(args: Any) -> None:
    """`pparse nnc view` (generated; see thirdparty.pparse.cli.formats)."""
    run_view(view_command("nnc", "view"), args)


def _open(args: Any) -> Any:
    from thirdparty.pparse.utils import activate_logging
    from thirdparty.pparse.view.nnc import NNC

    activate_logging(args)
    obj = NNC().open_fpath(args.path)
    obj.print_errors()
    return obj


def nnc_summary(args: Any) -> None:
    """`pparse nnc summary PATH`."""
    obj = _open(args)
    meta = obj.metadata()
    wrapper = f"NNC3 {meta['wrapper_version']}" if meta["wrapper_version"] else "bare ENNC"
    print(f"Samsung NNC ({wrapper}), model version {meta['version']}: {meta['description']!r}")
    for sg in obj.subgraphs():
        print(f"  subgraph {sg.name!r}: {len(sg.tensors)} tensors, operators {[op.op_type for op in sg.operators]}")
        for t in sg.tensors:
            print(f"    {t.index:>3} {t.type_name:<8} {t.get_shape()} {t.name}")
    print(f"  NCP v{meta['ncp_version']} {meta['ncp_model_name']!r} {meta['ncp_build']}")
    if meta["npu"]:
        for key, value in meta["npu"]["info"].items():
            if key in meta["npu"]["encrypted"]:
                value = "(encrypted)"
            print(f"  {key}: {value}")
    problems = obj.problems() + obj.check_graph()
    print(f"  checks: {'ok' if not problems else f'{len(problems)} problem(s)'}")
    for problem in problems[:20]:
        print(f"    {problem}")
    cov = obj.coverage()
    print(f"  regions ({cov['total']} bytes): {cov['by_kind']}")
    for r in obj.regions():
        print(f"    {r['offset']:>12} +{r['length']:<10} {r['kind']:<9} {r['name']}")


def nnc_graph(args: Any) -> None:
    """`pparse nnc graph PATH`."""
    import json

    print(json.dumps(_open(args).graph(), indent=1))
