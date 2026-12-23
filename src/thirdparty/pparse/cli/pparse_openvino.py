"""Register the openvino view command."""

from thirdparty.pparse.cli.formats import register_format


def register_pparse_openvino(subparsers):
    return register_format(subparsers, "openvino")
