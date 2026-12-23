"""The ``pparse`` command line: parse a file with discovered plugins and print the tree, dump the store,
record the plugin steps, or replay a recording against a plugin. Same commands, options, output and exit
codes as the Rust CLI (``pparse-host``)."""

from __future__ import annotations

import base64
import math
import os
import sys
from dataclasses import replace
from typing import List, Optional

from . import cbor
from .discovery import Discovery
from .driver import DONE, FAILED, IDLE, WAITING, Config, Driver, DriverError
from .record import RecordingPlugins, replay as replay_recording
from . import xmlproj
from .probe import PluginProber
from .scanner import Sample, ScanPolicy
from .sources import SourceSet
from .store import Store
from .unipath import Resolver, UnipathError

USAGE = """\
usage:
  pparse parse FILE [--plugins DIR]... [--parser NAME] [--dump diag|json|bin|xml] [--fidelity index|values|resume]
                    [--budget N]
                    [--depth N] [--order breadth|depth] [--fresh-contexts] [--record DIR] [-v]
  pparse get UNIPATH... [--plugins DIR]... [--bytes | --dump FORMAT] [the other options of parse]
  pparse replay RECORDING --plugin ID [--plugins DIR]...
  pparse xml FILE [--fidelity index|values|resume]   (a binary dump to XML; FILE.xml to the binary dump)
  pparse plugins [--plugins DIR]...

Plugin directories come from --plugins, or PPARSE_PLUGINS (colon separated).
parse prints the tree; --dump prints the whole store instead. --budget N is the substeps a plugin
gets per step. --order picks which unloaded node loads next (default breadth). --record DIR writes DIR/<plugin>.steps for every plugin that ran; replay checks a
recording against a plugin.
get opens the one object a unipath leads to (FILE#ns+zip:/name#ns+json:/key; spec/unipath.md) and prints
its tree, loading only that object and what the path goes through. Several UNIPATHs are the parts of one.
--bytes writes the object's bytes instead."""


class CliError(Exception):
    pass


class Options:
    def __init__(self):
        self.positional: List[str] = []
        self.plugins: List[str] = []
        self.parser: Optional[str] = None
        self.plugin: Optional[str] = None
        self.dump: Optional[str] = None
        self.fidelity: Optional[str] = None
        self.budget: Optional[int] = None
        self.depth: Optional[int] = None
        self.order: Optional[str] = None
        self.fresh = False
        self.record: Optional[str] = None
        self.verbose = False
        self.bytes = False


def _number(name: str, text: str) -> int:
    if not text.isascii() or not text.isdigit():
        raise CliError("%s takes a number" % name)
    return int(text)


def parse_args(args: List[str], environ=None) -> Options:
    environ = os.environ if environ is None else environ
    o = Options()
    it = iter(args)
    for a in it:
        def value(name: str) -> str:
            try:
                return next(it)
            except StopIteration:
                raise CliError("%s needs a value" % name) from None

        if a == "--plugins":
            o.plugins.append(value(a))
        elif a == "--parser":
            o.parser = value(a)
        elif a == "--plugin":
            o.plugin = value(a)
        elif a == "--dump":
            f = value(a)
            if f not in ("diag", "json", "bin", "xml"):
                raise CliError("--dump takes diag, json, bin or xml, not %s" % f)
            o.dump = f
        elif a == "--fidelity":
            f = value(a)
            if f not in ("index", "values", "resume"):
                raise CliError("--fidelity takes index, values or resume, not %s" % f)
            o.fidelity = f
        elif a == "--budget":
            o.budget = _number(a, value(a))
        elif a == "--depth":
            o.depth = _number(a, value(a))
        elif a == "--order":
            f = value(a)
            if f not in ("breadth", "depth"):
                raise CliError("--order takes breadth or depth, not %s" % f)
            o.order = f
        elif a == "--fresh-contexts":
            o.fresh = True
        elif a == "--record":
            o.record = value(a)
        elif a == "--bytes":
            o.bytes = True
        elif a in ("-v", "--verbose"):
            o.verbose = True
        elif a in ("-h", "--help"):
            o.positional.append("help")
        elif a.startswith("--"):
            raise CliError("unknown option %s\n%s" % (a, USAGE))
        else:
            o.positional.append(a)
    if not o.plugins and environ.get("PPARSE_PLUGINS"):
        o.plugins = [d for d in environ["PPARSE_PLUGINS"].split(":") if d]
    return o


def _discover(o: Options):
    if not o.plugins:
        raise CliError("no plugin directory: use --plugins DIR or set PPARSE_PLUGINS")
    d = Discovery()
    for p in o.plugins:
        d.add_directory(p)
    reg = d.scan()
    if o.verbose:
        for s in reg.skipped:
            print("skipped %s: %s" % (s.path, s.reason), file=sys.stderr)
    return reg


def _plugins(o: Options, out) -> int:
    reg = _discover(o)
    for p in reg.plugins():
        print("%s %s %s" % (p.id, p.version, p.kind), file=out)
    for p in reg.profiles():
        print("profile %s (%s)" % (p.name, p.plugin), file=out)
    return 0


def _parse(o: Options, out) -> int:
    if len(o.positional) != 1:
        raise CliError("parse takes one FILE\n" + USAGE)
    file = o.positional[0]
    reg = _discover(o)
    scanner = reg.scanner()

    try:
        with open(file, "rb") as f:
            head = f.read(min(max(scanner.sample_len(), 16), 1 << 16))
    except OSError as e:
        raise CliError("%s: %s" % (file, e.strerror)) from None
    plugins, failed = reg.plugin_set()
    for pid, why in failed:
        print("plugin %s unavailable: %s" % (pid, why), file=sys.stderr)
    store = Store()
    sources = SourceSet()
    try:
        src = sources.add_file(store, file)
    except OSError as e:
        raise CliError("%s: %s" % (file, e.strerror)) from None
    span = cbor.Span(src, 0, sources.length(src))

    def bundle_file(entry) -> Optional[bytes]:
        """The bytes of the bundle file that a scanner entry or a match opens with."""
        profile = reg.profile(entry.name)
        try:
            with open(profile.data_file, "rb") as f:
                return f.read()
        except (AttributeError, OSError, TypeError):
            return None

    name = os.path.basename(file)
    if o.parser is not None:
        chosen = scanner.match_for(o.parser)
        if chosen is None:
            raise CliError("no parser or profile named %s" % o.parser)
    else:
        winners = scanner.identify(Sample(name, head), PluginProber(plugins, sources.read_up_to, span, bundle_file))
        if not winners:
            raise CliError("no plugin identifies %s; name one with --parser" % name)
        if len(winners) > 1:
            raise CliError("%s is identified by several parsers (%s); choose one with --parser" % (name, ", ".join(m.name for m in winners)))
        chosen = winners[0]
    if o.verbose:
        print("parser %s (plugin %s) confidence %s" % (chosen.name, chosen.plugin, _confidence(chosen.confidence)), file=sys.stderr)

    recording = plugins = _recorded(o, plugins)
    driver = Driver(store, plugins, sources, ScanPolicy(), _config(o))
    try:
        try:
            root, state = scanner.open(driver, chosen, span, lambda _: bundle_file(chosen))
        except DriverError as e:
            raise CliError("cannot open %s: %s" % (chosen.name, e)) from None
        if state == IDLE:
            # The command line asks for the tree: load it, to the depth given or all of it.
            driver.policy.depth = o.depth
            try:
                state = driver.load_all(root)
            except DriverError as e:
                raise CliError("load failed: %s" % e) from None
        if state == WAITING:
            print("pparse: the parse is waiting for more of the source", file=sys.stderr)
    finally:
        if o.record is not None:
            recording.close()

    _show(o, out, store, root)
    return 0 if state == DONE else 1 if state == FAILED else 3


def _config(o: Options) -> Config:
    config = Config(reuse_contexts=not o.fresh, order=o.order or "breadth")
    if o.budget is not None:
        config = replace(config, budget=replace(config.budget, substeps=o.budget))
    return config


def _recorded(o: Options, plugins):
    if o.record is None:
        return plugins
    try:
        return RecordingPlugins(plugins, o.record)
    except OSError as e:
        raise CliError("%s: %s" % (o.record, e.strerror)) from None


def _get(o: Options, out) -> int:
    if not o.positional:
        raise CliError("get takes a UNIPATH\n" + USAGE)
    if o.bytes and o.dump is not None:
        raise CliError("--bytes and --dump exclude each other")
    plugins, failed = _discover(o).plugin_set()
    for pid, why in failed:
        print("plugin %s unavailable: %s" % (pid, why), file=sys.stderr)
    plugins = _recorded(o, plugins)
    store, sources = Store(), SourceSet()
    driver = Driver(store, plugins, sources, ScanPolicy(), _config(o))

    def open_file(path):
        sid = sources.add_file(store, path)
        return sid, sources.length(sid)

    resolver = Resolver(driver, open_file)
    try:
        if o.bytes:
            span = resolver.data(resolver.resolve(*o.positional))
            out.flush()
            done = 0
            for piece in resolver.pieces(span):
                out.buffer.write(piece)
                done += len(piece)
            out.buffer.flush()
            if done != span.length:
                raise CliError("only %d of %d bytes are there" % (done, span.length))
            _unchecked(resolver)
            return 0
        node = resolver.node(*o.positional)
        _unchecked(resolver)
        driver.policy.depth = o.depth
        state = driver.load_all(node)
    except UnipathError as e:
        raise CliError(str(e)) from None
    except DriverError as e:
        raise CliError("load failed: %s" % e) from None
    finally:
        if o.record is not None:
            plugins.close()
    if state == WAITING:
        print("pparse: the parse is waiting for more of the source", file=sys.stderr)
    _show(o, out, store, node)
    # A node that a parser made while it built another one has no run of its own.
    return 0 if state == DONE or store.thunk(node) is None else 1 if state == FAILED else 3


def _unchecked(resolver: Resolver) -> None:
    if resolver.unchecked:
        print("pparse: not checked: %s" % ", ".join(resolver.unchecked), file=sys.stderr)


def _show(o: Options, out, store: Store, root) -> None:
    if o.dump is None:
        _print_tree(out, store, root)
    else:
        raw = store.dump()
        if o.dump == "bin":
            out.flush()
            out.buffer.write(raw)
            out.buffer.flush()
        elif o.dump == "xml":
            out.flush()
            for chunk in xmlproj.iter_xml(raw, o.fidelity or "resume"):
                out.buffer.write(chunk.encode("utf-8"))
            out.buffer.flush()
        else:
            r = cbor.Reader(raw)
            items = []
            while r.pos < len(raw):
                items.append(r.value())
            if o.dump == "diag":
                for item in items:
                    print(cbor.diagnostic(item), file=out)
            else:
                print(to_json(items), file=out)


def _confidence(c: int) -> str:
    from .scanner import CONFIDENCE_NAMES

    return CONFIDENCE_NAMES[c].capitalize()


def _print_tree(out, store: Store, root) -> None:
    def visit(n, depth: int) -> bool:
        v = store.node(n)
        span = "" if v.span is None else " @%d:%d+%d" % (v.span.source, v.span.offset, v.span.length)
        flags = (" [failed]" if v.failed else "") + (" [truncated]" if v.truncated else "")
        value = "" if v.value is None else " = " + cbor.diagnostic(v.value)
        print("%s%s%s%s%s" % ("  " * depth, v.kind, span, value, flags), file=out)
        for _, e in store.errors(n):
            print("%s  ! %s: %s" % ("  " * depth, e.code, e.message), file=out)
        return True

    store.walk(root, visit)


def _replay(o: Options, out) -> int:
    if len(o.positional) != 1:
        raise CliError("replay takes one RECORDING\n" + USAGE)
    file = o.positional[0]
    pid = o.plugin
    if pid is None:
        pid = os.path.splitext(os.path.basename(file))[0] or None
        if pid is None:
            raise CliError("name the plugin with --plugin ID")
    reg = _discover(o)
    plugins, failed = reg.plugin_set()
    for fid, why in failed:
        if fid == pid:
            raise CliError("plugin %s unavailable: %s" % (pid, why))
    if plugins.version(pid) is None:
        raise CliError("no plugin %s found" % pid)
    try:
        steps, contexts, problems = replay_recording(file, pid, plugins)
    except OSError as e:
        raise CliError("%s: %s" % (file, e.strerror)) from None
    except ValueError as e:
        raise CliError(str(e)) from None
    print("%d step(s) in %d context(s) replayed against %s" % (steps, contexts, pid), file=out)
    for p in problems:
        print(p, file=out)
    return 0 if not problems else 1


# ---------- the JSON projection of a Value (spec/cbor-profile.md) ----------


def to_json(v) -> str:
    out: List[str] = []
    _json(out, v)
    return "".join(out)


def _b64(raw: bytes) -> str:
    return base64.urlsafe_b64encode(bytes(raw)).decode().rstrip("=")


def _jstr(s: str) -> str:
    esc = {'"': '\\"', "\\": "\\\\", "\n": "\\n", "\r": "\\r", "\t": "\\t"}
    return '"' + "".join(esc.get(c, c if ord(c) >= 0x20 else "\\u%04x" % ord(c)) for c in s) + '"'


def _jfloat(f: float) -> str:
    if math.isnan(f) or math.isinf(f):
        return "null"
    if f == int(f) and abs(f) < 1e16:
        return str(int(f))  # Rust prints 1.0 as 1
    return repr(f)


def _json(out: List[str], v) -> None:
    if v is None:
        out.append("null")
    elif v is True or v is False:
        out.append("true" if v else "false")
    elif isinstance(v, int):
        out.append(str(v))
    elif isinstance(v, cbor.Float):
        out.append(_jfloat(v.value))
    elif isinstance(v, str):
        out.append(_jstr(v))
    elif isinstance(v, (bytes, bytearray)):
        out.append('"%s"' % _b64(v))
    elif isinstance(v, cbor.EncodedText):
        out.append('"%s"' % _b64(v.raw))
    elif isinstance(v, cbor.Span):
        out.append("[%d,%d,%d]" % (v.source, v.offset, v.length))
    elif isinstance(v, cbor.NodeRef):
        out.append("[%d,%d]" % (v.id, v.generation))
    elif isinstance(v, (list, tuple)):
        out.append("[")
        for i, x in enumerate(v):
            if i:
                out.append(",")
            _json(out, x)
        out.append("]")
    elif isinstance(v, cbor.PairMap):
        keys = [k for k, _ in v.pairs if isinstance(k, str)]
        if len(keys) == len(v.pairs) and len(set(keys)) == len(keys):
            out.append("{")
            for i, (k, x) in enumerate(v.pairs):
                if i:
                    out.append(",")
                _json(out, k)
                out.append(":")
                _json(out, x)
            out.append("}")
        else:
            out.append("[")
            for i, (k, x) in enumerate(v.pairs):
                if i:
                    out.append(",")
                out.append("[")
                _json(out, k)
                out.append(",")
                _json(out, x)
                out.append("]")
            out.append("]")
    else:
        raise cbor.CborError("not a Value: %s" % type(v).__name__)


def _xml(o: Options, out) -> int:
    """`pparse xml FILE`: a binary dump becomes XML (at --fidelity, default resume); an XML document becomes the binary dump."""
    if len(o.positional) != 1:
        raise CliError("xml takes one FILE\n%s" % USAGE)
    try:
        with open(o.positional[0], "rb") as f:
            data = f.read()
    except OSError as e:
        raise CliError("%s: %s" % (o.positional[0], e.strerror)) from None
    try:
        out.flush()
        if data[:1] == b"<":
            out.buffer.write(xmlproj.read_dump(data))
        else:
            for chunk in xmlproj.iter_xml(data, o.fidelity or "resume"):
                out.buffer.write(chunk.encode("utf-8"))
        out.buffer.flush()
    except (xmlproj.XmlError, cbor.CborError) as e:
        raise CliError(str(e)) from None
    return 0


def main(argv: Optional[List[str]] = None, out=None) -> int:
    out = out or sys.stdout
    args = sys.argv[1:] if argv is None else argv
    try:
        o = parse_args(args)
        if not o.positional or o.positional[0] == "help":
            print(USAGE, file=out)
            return 0
        command = o.positional.pop(0)
        if command == "parse":
            return _parse(o, out)
        if command == "get":
            return _get(o, out)
        if command == "replay":
            return _replay(o, out)
        if command == "plugins":
            return _plugins(o, out)
        if command == "xml":
            return _xml(o, out)
        raise CliError("unknown command %s\n%s" % (command, USAGE))
    except CliError as e:
        print("pparse: %s" % e, file=sys.stderr)
        return 2
    except BrokenPipeError:
        return 0
