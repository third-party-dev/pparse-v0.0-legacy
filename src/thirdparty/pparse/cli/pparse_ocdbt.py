"""Register the TensorStore OCDBT view command."""

from typing import Any

from thirdparty.pparse.cli.formats import register_format


def register_pparse_ocdbt(subparsers: Any) -> None:
    register_format(subparsers, "ocdbt")
