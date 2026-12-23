"""Register the megengine view command."""

from thirdparty.pparse.cli.formats import register_format


def register_pparse_megengine(subparsers):
    return register_format(subparsers, "megengine")
