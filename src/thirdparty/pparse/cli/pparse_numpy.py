"""Register the NumPy view command."""

from typing import Any

from thirdparty.pparse.cli.formats import register_format


def register_pparse_numpy(subparsers: Any) -> None:
    register_format(subparsers, "numpy")
