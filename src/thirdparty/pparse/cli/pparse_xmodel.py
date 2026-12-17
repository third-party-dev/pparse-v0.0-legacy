"""Register the xmodel view command."""

from thirdparty.pparse.cli.formats import register_format


def register_pparse_xmodel(subparsers):
    return register_format(subparsers, "xmodel")
