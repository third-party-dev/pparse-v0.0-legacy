"""XML state CLI support.

- ``add_save_xml_args(parser)`` / ``save_xml_from_args(args, obj)``: the
  ``--save-xml PATH`` option shared by the format ``view`` commands.
- ``pparse xmlstate info DOC``: summarize a saved document.
- ``pparse xmlstate load DOC``: import a document (optionally resume parsing,
  dump, or drop into pdb with the tree loaded).
"""

from __future__ import annotations

import logging
from typing import Any, Dict, List

log = logging.getLogger(__name__)


def add_save_xml_args(parser: Any) -> None:
    """Add ``--save-xml``/``--fidelity``/``--hash`` to a ``view`` subcommand."""
    parser.add_argument("--save-xml", metavar="PATH", help="save the parse state as pparse XML (.gz compresses)")
    parser.add_argument(
        "--fidelity",
        choices=["index", "values", "resume"],
        default="values",
        help="what --save-xml records (default: values)",
    )
    parser.add_argument(
        "--hash", choices=["sampled", "full"], default="sampled", help="data hash for --save-xml (default: sampled)"
    )


def save_xml_from_args(args: Any, obj: Any) -> None:
    """Save ``obj``'s extraction tree when ``--save-xml`` was given.

    Args:
        args: Parsed CLI arguments.
        obj: A view object (with ``_extraction``) or an ``Extraction``.
    """
    path = getattr(args, "save_xml", None)
    if not path:
        return
    import thirdparty.pparse.lib as pparse

    extraction = getattr(obj, "_extraction", obj)
    if extraction is None:
        print("Nothing to save: the parse did not create an extraction.")
        return
    pparse.save_xml(extraction, path, fidelity=args.fidelity, verify=args.hash)
    print(f"Saved {args.fidelity} state to {path}")


def register_pparse_xmlstate(subparsers: Any) -> None:
    xmlstate_parser = subparsers.add_parser("xmlstate", help="saved pparse XML state commands")
    sub = xmlstate_parser.add_subparsers(dest="xmlstate_command", required=True)

    info_parser = sub.add_parser("info", help="summarize a saved document")
    info_parser.add_argument("path")
    info_parser.set_defaults(func=xmlstate_info)

    load_parser = sub.add_parser("load", help="import a saved document")
    load_parser.add_argument("path")
    load_parser.add_argument(
        "--path-map", metavar="OLD=NEW", action="append", default=[], help="rewrite a recorded path prefix"
    )
    load_parser.add_argument(
        "--search-dir", metavar="DIR", action="append", default=[], help="extra directory to search"
    )
    load_parser.add_argument("--verify", choices=["hash", "length", "none"], default="hash")
    load_parser.add_argument("--allow-append", action="store_true", help="accept data that grew since the save")
    load_parser.add_argument("--resume", action="store_true", help="continue loading every result after import")
    load_parser.add_argument("--print", action="store_true", help="dump the result trees to stdout")
    load_parser.set_defaults(func=xmlstate_load)


def _path_map(items: List[str]) -> Dict[str, str]:
    out = {}
    for item in items:
        old, sep, new = item.partition("=")
        if not sep:
            raise SystemExit(f"--path-map expects OLD=NEW, got {item!r}")
        out[old] = new
    return out


def xmlstate_info(args: Any) -> None:
    from thirdparty.pparse.lib.xmlio import iter_document_summary

    depth = 0
    for tag, attrs in iter_document_summary(args.path):
        if tag == "pparse":
            print(f"pparse document version {attrs.get('version')}")
        elif tag == "extraction":
            depth += 1
            print(f"extraction {attrs.get('id')}: {attrs.get('name')}")
        elif tag == "datasource":
            detail = {k: v for k, v in attrs.items() if k != "type"}
            print(f"  datasource {attrs.get('type')} {detail}")
        elif tag == "parser":
            print(f"  parser {attrs.get('id')} {attrs.get('key')!r}: {attrs.get('module')}")
        elif tag == "result":
            print(f"result {attrs.get('extraction')}[{attrs.get('key')!r}]")
        elif tag == "nodes":
            print(f"nodes: {attrs.get('count')}")


def xmlstate_load(args: Any) -> None:
    from thirdparty.pparse.utils import activate_logging

    activate_logging(args)

    import thirdparty.pparse.lib as pparse

    extraction = pparse.load_xml(
        args.path,
        path_map=_path_map(args.path_map),
        search_dirs=args.search_dir,
        verify=args.verify,
        allow_append=args.allow_append,
    )
    results = extraction.results()
    print(f"Loaded {extraction.name()!r}: results {list(results)}")

    if args.resume:
        for key, node in results.items():
            try:
                node.load()
            except pparse.EndOfDataException as e:
                print(f"{key}: stopped again: {e}")

    if args.print:
        for node in results.values():
            node.dump()

    if hasattr(args, "breakpoint") and args.breakpoint:
        print(f"Locals: {list(locals().keys())}")
        breakpoint()
