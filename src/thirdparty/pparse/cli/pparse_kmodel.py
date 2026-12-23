"""Register the kmodel view command."""

from thirdparty.pparse.cli.formats import register_format


def register_pparse_kmodel(subparsers):
    return register_format(subparsers, "kmodel")
