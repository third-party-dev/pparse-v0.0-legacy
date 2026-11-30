from __future__ import annotations

import logging

log = logging.getLogger(__name__)

from typing import Any

from thirdparty.pparse.cli.xmlstate import add_save_xml_args, save_xml_from_args


def register_pparse_mnn(subparsers: Any) -> None:
    mnn_parser = subparsers.add_parser("mnn", help="mnn command")
    mnn_subparser = mnn_parser.add_subparsers(dest="mnn_command", required=True)

    mnn_view_parser = mnn_subparser.add_parser("view", help="mnn view command")
    mnn_view_parser.add_argument("--print", action="store_true", help="print to stdout")
    mnn_view_parser.add_argument("path")
    add_save_xml_args(mnn_view_parser)
    mnn_view_parser.set_defaults(func=mnn_view)


def mnn_view(args: Any) -> None:
    from thirdparty.pparse.utils import activate_logging

    activate_logging(args)

    from thirdparty.pparse.view.mnn import MNN

    print(f"Parsing mnn from: {args.path}")

    try:
        obj = MNN().open_fpath(args.path)
        save_xml_from_args(args, obj)
        mnn = obj._extraction._result['flatbuffers'].value

        if args.print:
            obj.root_node().dump()

    except Exception as e:
        print(e)
        import traceback

        traceback.print_exc()

    if hasattr(args, "breakpoint") and args.breakpoint:
        print(f"Locals: {list(locals().keys())}")
        breakpoint()
