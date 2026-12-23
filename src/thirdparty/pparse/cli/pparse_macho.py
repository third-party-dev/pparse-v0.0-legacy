"""Mach-O image command."""

from thirdparty.pparse.cli.formats import register_format


def register_pparse_macho(subparsers):
    register_format(subparsers, "macho")
