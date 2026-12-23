"""Register the tengine view command."""

from thirdparty.pparse.cli.formats import register_format


def register_pparse_tengine(subparsers):
    return register_format(subparsers, "tengine")
