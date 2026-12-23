"""Portable Executable image command."""

from thirdparty.pparse.cli.formats import register_format


def register_pparse_pe(subparsers):
    register_format(subparsers, "pe")
