from __future__ import annotations

import logging
import sys
from typing import Any

log = logging.getLogger(__name__)

from thirdparty.pparse.cli.formats import register_format, run_view, view_command


def register_pparse_7z(subparsers: Any) -> None:
    sub = register_format(subparsers, "7z")

    lst = sub.add_parser("list", help="list 7z entries")
    lst.add_argument("path")
    lst.add_argument("--folders", action="store_true", help="also list folders and their coders")
    lst.set_defaults(func=sevenzip_list)

    cat = sub.add_parser("cat", help="write one member")
    cat.add_argument("path")
    cat.add_argument("member")
    cat.add_argument("-o", "--output", default=None)
    cat.set_defaults(func=sevenzip_cat)

    rec = sub.add_parser("recover", help="decode the packed data of a cut archive (heuristic: no names)")
    rec.add_argument("path")
    rec.add_argument("-o", "--output", default=None)
    rec.set_defaults(func=sevenzip_recover)


def sevenzip_view(args: Any) -> None:
    """`pparse 7z view` (generated; see thirdparty.pparse.cli.formats)."""
    run_view(view_command("7z", "view"), args)


def sevenzip_list(args: Any) -> None:
    from thirdparty.pparse.utils import activate_logging
    from thirdparty.pparse.view.sevenzip import SevenZip

    activate_logging(args)
    obj = SevenZip().open_fpath(args.path)
    if args.folders:
        for i, f in enumerate(obj.folders()):
            chain = " + ".join(c["name"] for c in f["coders"])
            print(f"folder {i}: {chain} unpack={f['unpack_size']} files={f['solid_files']} supported={f['supported']}")
    for f in obj.files():
        print(f"{f['status']:<11} {f['size']:>12} {f['name']}")
    obj.print_errors()


def sevenzip_recover(args: Any) -> None:
    from thirdparty.pparse.utils import activate_logging
    from thirdparty.pparse.view.sevenzip import SevenZip

    activate_logging(args)
    obj = SevenZip().open_fpath(args.path)
    status = obj.status()
    if status["recovered"] is None:
        print("nothing to recover: the archive is complete or too short", file=sys.stderr)
        sys.exit(1)
    print(f"recovering as {status['recovered']} (a guess; no file names or sizes)", file=sys.stderr)
    out = open(args.output, "wb") if args.output else sys.stdout.buffer
    try:
        for chunk in obj.recovered_chunks():
            out.write(chunk)
    finally:
        if args.output:
            out.close()


def sevenzip_cat(args: Any) -> None:
    from thirdparty.pparse.utils import activate_logging
    from thirdparty.pparse.view.sevenzip import SevenZip

    activate_logging(args)
    reader = SevenZip().open_fpath(args.path).open(args.member)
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
