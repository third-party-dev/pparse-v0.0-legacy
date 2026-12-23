"""Register the barracuda view command."""

from thirdparty.pparse.cli.formats import register_format


def register_pparse_barracuda(subparsers):
    return register_format(subparsers, "barracuda")
