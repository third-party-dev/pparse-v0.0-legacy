"""Register the vnnmodel view command."""

from typing import Any

from thirdparty.pparse.cli.formats import register_format


def register_pparse_vnnmodel(subparsers: Any) -> None:
    register_format(subparsers, "vnnmodel")
