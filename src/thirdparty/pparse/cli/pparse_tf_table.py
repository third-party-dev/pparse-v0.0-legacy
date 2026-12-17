"""Register the sorted-string table view command."""

from typing import Any

from thirdparty.pparse.cli.formats import register_format


def register_pparse_tf_table(subparsers: Any) -> None:
    register_format(subparsers, "tf-table")
