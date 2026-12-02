from __future__ import annotations

import logging
import sys
from typing import Any

log = logging.getLogger(__name__)

from thirdparty.pparse.cli.formats import register_format, run_view, view_command


def register_pparse_tar(subparsers: Any) -> None:
    tar_subparser = register_format(subparsers, "tar")

    list_parser = tar_subparser.add_parser("list", help="list tar entries")
    list_parser.add_argument("path")
    list_parser.add_argument("--long", action="store_true")
    list_parser.set_defaults(func=tar_list)

    cat_parser = tar_subparser.add_parser("cat", help="write one member")
    cat_parser.add_argument("path")
    cat_parser.add_argument("member")
    cat_parser.add_argument("-o", "--output", default=None)
    cat_parser.set_defaults(func=tar_cat)


def tar_view(args: Any) -> None:
    """`pparse tar view` (generated; see thirdparty.pparse.cli.formats)."""
    run_view(view_command("tar", "view"), args)


def tar_list(args: Any) -> None:
    from thirdparty.pparse.utils import activate_logging
    from thirdparty.pparse.view.tar import Tar

    activate_logging(args)
    obj = Tar().open_compressed(args.path)
    for e in obj.entries():
        if e["type"] in ("pax", "pax-global", "gnu-longname", "gnu-longlink"):
            continue
        if args.long:
            print(f"{e['typeflag']} {e['mode']:o} {e['uid']}/{e['gid']} {e['size']:>12} {e['mtime']:.0f} {e['path']}")
        else:
            print(e["path"])
    obj.print_errors()


def tar_cat(args: Any) -> None:
    from thirdparty.pparse.utils import activate_logging
    from thirdparty.pparse.view.tar import Tar

    activate_logging(args)
    obj = Tar().open_compressed(args.path)
    reader = obj.open(args.member)
    out = open(args.output, "wb") if args.output else sys.stdout.buffer
    try:
        while True:
            chunk = reader.read(1 << 20)
            if not chunk:
                break
            out.write(chunk)
    finally:
        if args.output:
            out.close()
