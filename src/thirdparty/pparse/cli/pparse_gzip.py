from __future__ import annotations

import logging
import sys
from typing import Any

log = logging.getLogger(__name__)

from thirdparty.pparse.cli.formats import register_format, run_view, view_command


def register_pparse_gzip(subparsers: Any) -> None:
    gzip_subparser = register_format(subparsers, "gzip")

    members_parser = gzip_subparser.add_parser("members", help="gzip members command")
    members_parser.add_argument("path")
    members_parser.set_defaults(func=gzip_members)

    cat_parser = gzip_subparser.add_parser("cat", help="write (part of) the decompressed payload")
    cat_parser.add_argument("path")
    cat_parser.add_argument("--offset", type=int, default=0)
    cat_parser.add_argument("--length", type=int, default=None)
    cat_parser.add_argument("-o", "--output", default=None)
    cat_parser.set_defaults(func=gzip_cat)


def gzip_view(args: Any) -> None:
    """`pparse gzip view` (generated; see thirdparty.pparse.cli.formats)."""
    run_view(view_command("gzip", "view"), args)


def gzip_members(args: Any) -> None:
    from thirdparty.pparse.utils import activate_logging
    from thirdparty.pparse.view.gzip import Gzip

    activate_logging(args)
    obj = Gzip().open_fpath(args.path)
    for m in obj.members():
        print(
            f"#{m['index']} offset={m['offset']} name={m['name']!r} mtime={m['mtime']} os={m['os_name']} "
            f"comp={m['comp_length']} out={m['out_length']} crc_ok={m['crc_ok']} bgzf={m['bsize'] is not None}"
        )
    obj.print_errors()


def gzip_cat(args: Any) -> None:
    from thirdparty.pparse.utils import activate_logging
    from thirdparty.pparse.view.gzip import Gzip

    activate_logging(args)
    obj = Gzip().open_fpath(args.path)
    reader = obj.payload()
    reader.seek(reader.start() + args.offset)
    out = open(args.output, "wb") if args.output else sys.stdout.buffer
    try:
        remaining = args.length
        while remaining is None or remaining > 0:
            chunk = reader.read(1 << 20 if remaining is None else min(1 << 20, remaining))
            if not chunk:
                break
            out.write(chunk)
            if remaining is not None:
                remaining -= len(chunk)
    except Exception as e:  # EndOfDataException on a truncated file: what was decoded is written
        log.warning("stopped: %s", e)
    finally:
        if args.output:
            out.close()
