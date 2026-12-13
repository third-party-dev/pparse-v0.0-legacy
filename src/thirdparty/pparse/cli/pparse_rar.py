from __future__ import annotations

import logging
import sys
from typing import Any

log = logging.getLogger(__name__)

from thirdparty.pparse.cli.formats import register_format, run_view, view_command


def register_pparse_rar(subparsers: Any) -> None:
    rar_subparser = register_format(subparsers, "rar")

    list_parser = rar_subparser.add_parser("list", help="list rar entries")
    list_parser.add_argument("path")
    list_parser.add_argument("--long", action="store_true", help="show size, packed size, method and status")
    list_parser.add_argument("--all", action="store_true", help="include service blocks")
    list_parser.add_argument("--runs", action="store_true", help="list the decode runs of compressed files")
    list_parser.add_argument("--volumes", nargs="+", metavar="PATH", help="the later volumes of a set, in order")
    list_parser.add_argument("--single", action="store_true", help="do not look for the other volumes of a set")
    list_parser.add_argument("--recover", action="store_true", help="go on after a damaged header (a guess; see the docs)")
    list_parser.set_defaults(func=rar_list)

    cat_parser = rar_subparser.add_parser("cat", help="write one stored member")
    cat_parser.add_argument("path")
    cat_parser.add_argument("member")
    cat_parser.add_argument("-o", "--output", default=None)
    cat_parser.add_argument("--volumes", nargs="+", metavar="PATH", help="the later volumes of a set, in order")
    cat_parser.add_argument("--single", action="store_true", help="do not look for the other volumes of a set")
    cat_parser.add_argument("--recover", action="store_true", help="go on after a damaged header (a guess; see the docs)")
    cat_parser.set_defaults(func=rar_cat)


def rar_view(args: Any) -> None:
    """`pparse rar view` (generated; see thirdparty.pparse.cli.formats)."""
    run_view(view_command("rar", "view"), args)


def _open(args: Any) -> Any:
    from thirdparty.pparse.utils import activate_logging
    from thirdparty.pparse.view.rar import Rar

    activate_logging(args)
    view = Rar(recover=getattr(args, "recover", False))
    if getattr(args, "volumes", None):
        return view.open_volumes([args.path, *args.volumes])
    return view.open_fpath(args.path, volumes=not getattr(args, "single", False))


def rar_list(args: Any) -> None:
    obj = _open(args)
    for e in [*obj.files(), *(x for x in obj.entries() if x["kind"] == "service")] if args.all else obj.files():
        if args.long:
            size = "?" if e["size"] is None else e["size"]
            print(f"{e['kind']:8} {size:>12} {e['packed_size']:>12} m{e['method']} {e['status']:11} {e['name']}")
        else:
            print(e["name"])
    if args.runs:
        for run in obj.runs():
            state = "decodable" if run["supported"] is True else run["supported"]
            print(f"run {run['index']}: {run['codec']} files={len(run['entries'])} solid={run['solid']} {state}")
    status = obj.status()
    for r in status["recovered"]:
        print(f"# recovered: damaged header at {r['offset']}, {r['skipped']} bytes skipped ({r['reason']})", file=sys.stderr)
    if not status["complete"] or status["headers_encrypted"]:
        print(
            f"# incomplete: truncated={status['truncated']} headers_encrypted={status['headers_encrypted']}"
            f" missing_volumes={status['missing_volumes']}",
            file=sys.stderr,
        )
    obj.print_errors()


def rar_cat(args: Any) -> None:
    obj = _open(args)
    out = open(args.output, "wb") if args.output else sys.stdout.buffer
    try:
        if len(obj.file(args.member)["pieces"]) > 1:
            out.write(obj.read(args.member))  # a stored file split over volumes: the pieces joined
            return
        reader = obj.open(args.member)
        while True:
            chunk = reader.read(1 << 20)
            if not chunk:
                break
            out.write(chunk)
    finally:
        if args.output:
            out.close()
