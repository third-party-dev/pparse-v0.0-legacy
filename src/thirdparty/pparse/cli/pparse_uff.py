"""Register the uff view command."""

from thirdparty.pparse.cli.formats import register_format


def register_pparse_uff(subparsers):
    return register_format(subparsers, "uff")
