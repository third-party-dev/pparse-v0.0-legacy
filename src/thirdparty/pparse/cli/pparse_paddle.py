"""Register the Paddle commands: view (program + parameters), tensors, program and map."""

from __future__ import annotations

from typing import Any

from thirdparty.pparse.cli.formats import register_format


def register_pparse_paddle(subparsers: Any) -> None:
    paddle = register_format(subparsers, "paddle")
    mapping = paddle.add_parser("map", help="parameter names for the records of a .pdiparams: verified/partial/unverified")
    mapping.add_argument("path", help="the program (.pdmodel, __model__, model, .json); its parameters are found beside it")
    mapping.set_defaults(func=paddle_map)


def paddle_map(args: Any) -> None:
    from thirdparty.pparse.utils import activate_logging
    from thirdparty.pparse.view.paddle import PaddleModel

    activate_logging(args)
    obj = PaddleModel().open_fpath(args.path)
    obj.print_errors()
    try:
        mapping = obj.mapping()
        for name, item in mapping["tensors"].items():
            record = "-" if item["record"] is None else item["record"]
            print(f"{name:<40} record {record!s:<6} {item['status']}")
        for error in mapping["mapping_errors"]:
            print(f"mismatch: {error}")
        print(obj.status())
    except Exception as error:  # a partial parse may not have the program yet
        print(error)
