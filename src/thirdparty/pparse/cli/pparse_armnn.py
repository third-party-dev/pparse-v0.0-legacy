"""Register the Arm NN view command."""

from thirdparty.pparse.cli.formats import register_format


def register_pparse_armnn(subparsers):
    return register_format(subparsers, 'armnn')
