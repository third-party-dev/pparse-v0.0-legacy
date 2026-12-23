"""Register the Torch7 view commands."""

from thirdparty.pparse.cli.formats import register_format


def register_pparse_torch7(subparsers):
    return register_format(subparsers, "torch7")
