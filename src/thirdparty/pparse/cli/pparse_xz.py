from __future__ import annotations

import logging
import os
import sys
from typing import Any

log = logging.getLogger(__name__)

from thirdparty.pparse.cli.formats import register_format, run_view, view_command


def register_pparse_xz(subparsers: Any) -> None:
    sub = register_format(subparsers, "xz")

    blocks = sub.add_parser("blocks", help="list xz blocks")
    blocks.add_argument("path")
    blocks.add_argument("--verify", action="store_true", help="decode each block and check it")
    blocks.set_defaults(func=xz_blocks)

    cat = sub.add_parser("cat", help="write (part of) the decompressed payload")
    cat.add_argument("path")
    cat.add_argument("--offset", type=int, default=0)
    cat.add_argument("--length", type=int, default=None)
    cat.set_defaults(func=xz_cat)

    recover = sub.add_parser("recover", help="write every good block as a numbered piece")
    recover.add_argument("path")
    recover.add_argument("-o", "--output", required=True, help="output directory")
    recover.set_defaults(func=xz_recover)


def xz_view(args: Any) -> None:
    """`pparse xz view` (generated; see thirdparty.pparse.cli.formats)."""
    run_view(view_command("xz", "view"), args)


def xz_blocks(args: Any) -> None:
    from thirdparty.pparse.utils import activate_logging
    from thirdparty.pparse.view.xz import Xz

    activate_logging(args)
    obj = Xz().open_fpath(args.path)
    for b in obj.blocks():
        e = b.entry
        line = f"#{e['index']} offset={e['offset']} comp={e['comp_size']} out={e['uncomp_size']} filters={[f['name'] for f in e['filters']]} status={e['status']}"
        if args.verify:
            line += f" ok={b.verify()}"
        print(line)
    obj.print_errors()


def xz_cat(args: Any) -> None:
    from thirdparty.pparse.utils import activate_logging
    from thirdparty.pparse.view.xz import Xz

    activate_logging(args)
    reader = Xz().open_fpath(args.path).payload()
    reader.seek(reader.start() + args.offset)
    remaining = args.length
    try:
        while remaining is None or remaining > 0:
            chunk = reader.read(1 << 20 if remaining is None else min(1 << 20, remaining))
            if not chunk:
                break
            sys.stdout.buffer.write(chunk)
            if remaining is not None:
                remaining -= len(chunk)
    except Exception as e:  # a truncated file: what was decoded is written
        log.warning("stopped: %s", e)


def xz_recover(args: Any) -> None:
    from thirdparty.pparse.utils import activate_logging
    from thirdparty.pparse.view.xz import Xz

    activate_logging(args)
    os.makedirs(args.output, exist_ok=True)
    for i, result in Xz().open_fpath(args.path).recover_blocks():
        if isinstance(result, bytes):
            with open(os.path.join(args.output, f"block{i:05d}.out"), "wb") as f:
                f.write(result)
        else:
            print(f"block {i}: {result}", file=sys.stderr)
