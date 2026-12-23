"""Register the catboost view command."""

from thirdparty.pparse.cli.formats import register_format


def register_pparse_catboost(subparsers):
    return register_format(subparsers, "catboost")
