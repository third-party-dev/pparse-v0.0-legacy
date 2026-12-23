"""Register the espdl view command."""

from thirdparty.pparse.cli.formats import register_format


def register_pparse_espdl(subparsers):
    return register_format(subparsers, "espdl")
