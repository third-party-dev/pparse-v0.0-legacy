from __future__ import annotations

from typing import Any

from thirdparty.pparse.cli.formats import register_format, run_view, view_command


def register_pparse_nnr(subparsers: Any) -> None:
    nnr_subparser = register_format(subparsers, "nnr")

    parser = nnr_subparser.add_parser("summary", help="nnr summary: units, tensors, regions")
    parser.add_argument("path")
    parser.set_defaults(func=nnr_summary)


def nnr_view(args: Any) -> None:
    """`pparse nnr view` (generated; see thirdparty.pparse.cli.formats)."""
    run_view(view_command("nnr", "view"), args)


def nnr_summary(args: Any) -> None:
    """`pparse nnr summary PATH`."""
    from thirdparty.pparse.utils import activate_logging
    from thirdparty.pparse.view.nnr import NNR

    activate_logging(args)
    obj = NNR().open_fpath(args.path)
    obj.print_errors()
    meta = obj.metadata()
    print(f"MPEG NNR, profile {meta['profile']}: qp_density {meta['qp_density']}, qp {meta['quantization_parameter']}")
    for unit in obj.units():
        note = f"  ({unit['opaque_reason']})" if "opaque_reason" in unit else ""
        print(f"  {unit['offset']:>10} +{unit['length']:<9} {unit['type_name']}{note}")
    print(f"  tensors: {len(obj.tensors())}")
    for t in obj.tensors():
        print(f"    {t['type']:<4} {t['shape']} {t['name']}")
    for problem in obj.problems()[:20]:
        print(f"  problem: {problem}")
    cov = obj.coverage()
    print(f"  regions ({cov['total']} bytes): {cov['by_kind']}")
