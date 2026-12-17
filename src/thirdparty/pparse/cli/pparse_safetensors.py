from __future__ import annotations

import logging

log = logging.getLogger(__name__)

import traceback
from pprint import pprint
from typing import Any

from thirdparty.pparse.cli.formats import register_format, run_view, view_command


def register_pparse_safetensors(subparsers: Any) -> None:
    safetensors_subparser = register_format(subparsers, "safetensors")

    safetensors_header_parser = safetensors_subparser.add_parser("header", help="safetensors header command")
    safetensors_header_parser.add_argument("path")
    safetensors_header_parser.set_defaults(func=raw_header)

    safetensors_pheader_parser = safetensors_subparser.add_parser("pheader", help="safetensors header command")
    safetensors_pheader_parser.add_argument("path")
    safetensors_pheader_parser.set_defaults(func=pparse_pheader)

    safetensors_hash_parser = safetensors_subparser.add_parser("hash", help="safetensors hash command")
    # debug argument
    safetensors_hash_parser.add_argument(
        "--hashed_data_path", dest="hashed_data_path", action="store", help="hashed data output", default=None
    )
    safetensors_hash_parser.add_argument("path")
    safetensors_hash_parser.set_defaults(func=safetensors_hash)


def safetensors_index_view(args: Any) -> None:
    """`pparse safetensors index` (generated; see thirdparty.pparse.cli.formats)."""
    run_view(view_command("safetensors", "index"), args)


def safetensors_view(args: Any) -> None:
    """`pparse safetensors view` (generated; see thirdparty.pparse.cli.formats)."""
    run_view(view_command("safetensors", "view"), args)


def raw_header(args: Any) -> None:
    from thirdparty.pparse.utils import activate_logging

    activate_logging(args)

    import json
    from thirdparty.pparse.view.safetensors import SafeTensors

    log.info(f"Parsing header from: {args.path}")

    obj = SafeTensors().open_fpath(args.path)
    try:
        header = obj.header()
    except ValueError:
        if obj.errors:
            raise obj.errors[0] from None
        raise
    print(json.dumps(header, default=lambda node: node.value, indent=4))

    if hasattr(args, "breakpoint") and args.breakpoint:
        print(f"Locals: {list(locals().keys())}")
        breakpoint()


def pparse_pheader(args: Any) -> None:
    from thirdparty.pparse.utils import activate_logging

    activate_logging(args)

    from thirdparty.pparse.view.safetensors import SafeTensors

    # TODO: This needs some UX work.
    log.info(f"Parsing header from: {args.path}")

    obj = SafeTensors().open_fpath(args.path)

    obj.print_errors()
    pprint(obj.header())

    if hasattr(args, "breakpoint") and args.breakpoint:
        print(f"Locals: {list(locals().keys())}")
        breakpoint()


def safetensors_hash(args: Any) -> None:
    from thirdparty.pparse.utils import activate_logging

    activate_logging(args)

    from thirdparty.pparse.view.safetensors import SafeTensors

    log.info(f"Hashing safetensors from: {args.path} with: arc")

    try:
        obj = SafeTensors().open_fpath(args.path)
        obj.print_errors()
        print(obj.as_arc_hash(hashed_data_path=args.hashed_data_path))

    except Exception as e:
        print(e)
        traceback.print_exc()

    if hasattr(args, "breakpoint") and args.breakpoint:
        print(f"Locals: {list(locals().keys())}")
        breakpoint()
