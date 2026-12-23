"""Register the dlc view command."""

from thirdparty.pparse.cli.formats import register_format


def register_pparse_dlc(subparsers):
    return register_format(subparsers, "dlc")
