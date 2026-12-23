"""Register the lasagne view command."""

from thirdparty.pparse.cli.formats import register_format


def register_pparse_lasagne(subparsers):
    return register_format(subparsers, "lasagne")
