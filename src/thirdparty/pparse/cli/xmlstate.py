"""XML state CLI support.

- ``add_save_xml_args(parser)`` / ``save_xml_from_args(args, obj)``: the
  ``--save-xml PATH`` option shared by the format ``view`` commands.
- ``pparse xmlstate info DOC``: summarize a saved document.
- ``pparse xmlstate load DOC``: import a document (optionally resume parsing,
  dump, or drop into pdb with the tree loaded).
- ``pparse xmlstate locate DOC NODE``: a node's range through its transforms
  (steps, label, cost); ``fetch`` reads it without running any parser; ``pin``
  adds checkpoints for it and re-saves the document (PLAN-checkpoints-3-paths §2).
  ``NODE`` is a document id (``n12``; ``e3`` for a whole extraction).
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

    def doc_args(p: Any) -> None:
        p.add_argument("path")
        p.add_argument("node", help="document id of a node (n12) or extraction (e3)")
        p.add_argument("--path-map", metavar="OLD=NEW", action="append", default=[], help="rewrite a recorded path prefix")
        p.add_argument("--search-dir", metavar="DIR", action="append", default=[], help="extra directory to search")
        p.add_argument("--verify", choices=["hash", "length", "none"], default="hash")

    locate_parser = sub.add_parser("locate", help="show a node's range through its transforms, and the cost to read it")
    doc_args(locate_parser)
    locate_parser.set_defaults(func=xmlstate_locate)

    fetch_parser = sub.add_parser("fetch", help="read a node's bytes from the saved state (no parser runs)")
    doc_args(fetch_parser)
    fetch_parser.add_argument("-o", "--output", help="write here (default: stdout)")
    fetch_parser.add_argument("--offset", type=int, default=0, help="offset within the node's range")
    fetch_parser.add_argument("--length", type=int, default=None, help="bytes to read (default: to the end)")
    fetch_parser.set_defaults(func=xmlstate_fetch)

    pin_parser = sub.add_parser("pin", help="add checkpoints for a node's range and re-save the document")
    doc_args(pin_parser)
    pin_parser.add_argument(
        "--fidelity", choices=["index", "values", "resume"], default="values",
        help="fidelity of the re-save; use the document's own (default: values)",
    )
    pin_parser.set_defaults(func=xmlstate_pin)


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


def _located(args: Any) -> Any:
    """``(root, locator)`` for ``args.path``/``args.node``."""
    import thirdparty.pparse.lib as pparse

    root, ids = pparse.load_xml_with_ids(
        args.path, path_map=_path_map(args.path_map), search_dirs=args.search_dir, verify=args.verify
    )
    target = ids.get(args.node)
    if target is None or not isinstance(target, (pparse.Node, pparse.Extraction)):
        raise SystemExit(f"{args.node!r} is not a node or extraction id in {args.path}")
    return root, pparse.locate(target, root)


def xmlstate_locate(args: Any) -> None:
    _root, loc = _located(args)
    print(loc.text())
    for step in loc.steps:
        if step.kind == "transform":
            print(f"  transform {step.codec}")
        elif step.kind == "root":
            print(f"  root {step.name or type(step.data).__name__}")
        else:
            length = "pending" if step.length is None else step.length
            print(f"  {step.kind} offset={step.offset} length={length}" + (f" ({step.name})" if step.name else ""))
    for cost in loc.cost():
        print(
            f"  cost {cost['codec']} ({cost['resume_class']}): decode {cost['decode']} bytes "
            f"from output {cost['from_out']} ({cost['checkpoints']} restore points)"
        )


def xmlstate_fetch(args: Any) -> None:
    import sys

    _root, loc = _located(args)
    data = loc.read(args.offset, args.length)
    if args.output:
        with open(args.output, "wb") as f:
            f.write(data)
        print(f"Wrote {len(data)} bytes to {args.output}")
    else:
        sys.stdout.buffer.write(data)


def xmlstate_pin(args: Any) -> None:
    import thirdparty.pparse.lib as pparse

    root, loc = _located(args)
    loc.pin()
    pparse.save_xml(root, args.path, fidelity=args.fidelity)
    print(f"Pinned {loc.text()}; re-saved {args.path}")
