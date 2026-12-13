"""``pparse scan PATH``: scan a directory, archive or file (PLAN-scanner §10)."""

from __future__ import annotations

import json
import logging
import sys
from typing import Any, Dict, Optional

import thirdparty.pparse.lib as pparse

_NOT_GIVEN: Any = object()


def _indent_limit(text: str) -> Optional[int]:
    """Parse ``--xml-indent-max``: a count, ``0`` (no indentation) or ``none`` (no limit)."""
    if text.strip().lower() == "none":
        return None
    try:
        value = int(text)
    except ValueError:
        value = -1
    if value < 0:
        raise ValueError(f"expected a number (0 or more) or 'none', got {text!r}")
    return value


def _xml_indent_options(args: Any) -> Dict[str, Any]:
    value = getattr(args, "xml_indent_max", _NOT_GIVEN)
    return {} if value is _NOT_GIVEN else {"indent_max": value}

log = logging.getLogger(__name__)


def register_pparse_scan(subparsers: Any) -> None:
    parser = subparsers.add_parser("scan", help="identify and parse everything under a path")
    parser.add_argument("path", help="directory, archive or file to scan")
    parser.add_argument("--config", help="scan configuration file (.json, or .toml with tomli)")
    parser.add_argument(
        "--parsers", help="comma separated parsers to run (default: all), e.g. 'pytorch,zip,safetensors'"
    )
    parser.add_argument("--include", action="append", default=None, metavar="GLOB", help="only entries matching GLOB")
    parser.add_argument("--exclude", action="append", default=None, metavar="GLOB", help="skip entries matching GLOB")
    parser.add_argument("--max-container-depth", type=int, default=None)
    parser.add_argument("--memory-limit", default=None, help="hard memory limit, e.g. 12G")
    parser.add_argument("--no-groups", action="store_true", help="do not form companion groups")
    parser.add_argument("--report", metavar="PATH", help="write the JSONL report here")
    parser.add_argument("--save-xml", metavar="PATH", help="save the scan tree as pparse XML (.gz compresses)")
    parser.add_argument("--fidelity", choices=["index", "values", "resume"], default="index")
    parser.add_argument(
        "--xml-indent-max",
        metavar="N",
        type=_indent_limit,
        default=_NOT_GIVEN,
        help="--save-xml: stop indenting deeper than N levels; 0 = no indentation, none = no limit (default: %d)"
        % pparse.XML_INDENT_MAX,
    )
    parser.add_argument("--print", action="store_true", help="print every report record")
    parser.set_defaults(func=scan_command)


def _config(args: Any) -> Any:
    from thirdparty.pparse.scan.config import ScanConfig

    data = {}
    if args.config:
        data = vars(ScanConfig.from_file(args.config))
    overrides = {
        "parsers": [p.strip() for p in args.parsers.split(",") if p.strip()] if args.parsers else None,
        "include": args.include,
        "exclude": args.exclude,
        "max_container_depth": args.max_container_depth,
        "memory_limit": args.memory_limit,
        "report": args.report,
    }
    data.update({k: v for k, v in overrides.items() if v is not None})
    if args.no_groups:
        data["groups"] = False
    return ScanConfig.from_dict(data)


def scan_command(args: Any) -> None:
    from thirdparty.pparse.scan.scanner import Scanner

    if getattr(args, "verbose", 0):
        logging.basicConfig(level=logging.DEBUG if args.verbose > 1 else logging.INFO)

    result = Scanner(_config(args)).scan(args.path)
    if args.print:
        for record in result.report:
            print(json.dumps(record, default=str, sort_keys=True))
    if args.save_xml:
        result.save_xml(args.save_xml, fidelity=args.fidelity, **_xml_indent_options(args))
        print(f"Saved {args.fidelity} scan to {args.save_xml}", file=sys.stderr)
    print(json.dumps(result.summary(), indent=2, sort_keys=True))

    if getattr(args, "breakpoint", False):
        root = result.root  # noqa: F841 (for pdb)
        print("Locals: result, root")
        breakpoint()
