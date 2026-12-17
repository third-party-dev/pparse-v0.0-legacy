"""Register the ML.NET view command."""

from thirdparty.pparse.cli.formats import register_format


def register_pparse_mlnet(subparsers):
    register_format(subparsers, "mlnet")
