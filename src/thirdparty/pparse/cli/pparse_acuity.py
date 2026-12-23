"""Register the Acuity view command."""

from thirdparty.pparse.cli.formats import register_format


def register_pparse_acuity(subparsers):
    return register_format(subparsers, 'acuity')
