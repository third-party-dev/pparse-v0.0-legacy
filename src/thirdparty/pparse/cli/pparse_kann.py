"""Register the kann view command."""

from thirdparty.pparse.cli.formats import register_format


def register_pparse_kann(subparsers):
    return register_format(subparsers, "kann")
