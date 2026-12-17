"""Register the hailo view command."""

from thirdparty.pparse.cli.formats import register_format


def register_pparse_hailo(subparsers):
    return register_format(subparsers, "hailo")
