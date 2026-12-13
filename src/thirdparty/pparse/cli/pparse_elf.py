from __future__ import annotations

from typing import Any

from thirdparty.pparse.cli.formats import register_format, run_view, view_command


def register_pparse_elf(subparsers: Any) -> None:
    register_format(subparsers, "elf")


def elf_view(args: Any) -> None:
    run_view(view_command("elf", "view"), args)
