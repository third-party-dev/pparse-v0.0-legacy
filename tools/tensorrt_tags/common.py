"""What the tools of the TensorRT tag tables share (docs/processes/tensorrt-tags.md): the version key of a plan and its layers, read
with ppnxt and yanntnxt (PYTHONPATH with both python folders, PPARSE_PLUGINS set), and the index file of yanntnxt."""

import json
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
INDEX = os.path.normpath(os.path.join(HERE, "..", "..", "..", "yanntnxt", "python", "thirdparty", "yanntnxt", "data", "tensorrt-tags.json"))


def session():
    from thirdparty.yanntnxt.session import Session

    return Session()


class NoGraph(Exception):
    pass


GRAMMAR = "the stream of the layers is read up to what its grammar explains"


def graph(path):
    """The first graph of a file as yanntnxt reads it, or NoGraph with the reason."""
    r = session().want(path, "mlmodel:graph")
    if r["status"] == "unavailable" or "result" not in r:
        problems = [p["message"] for p in r.get("problems", [])]
        raise NoGraph(r.get("reason") or "; ".join(problems) or "no graph")
    return r


def layers(path):
    """(layer name, tag, origins) of each layer of a plan, in the order they run; and whether the walk reached the trailer."""
    r = graph(path)
    g = r["result"]["graphs"][0]
    ops = [n for n in g["nodes"] if n["kind"] == "operator"]
    # The weights may not be divided into tensors (a partial result); what matters is that the stream was read to its trailer.
    whole = not any(p["message"].startswith(GRAMMAR) for p in r.get("problems", []))
    return [(n["name"], int(n["format_op"], 16), n["attributes"].get("origins") or []) for n in ops], whole


def version(path):
    """(producer, revision) of a plan, as the analytic keys the index."""
    from thirdparty.yanntnxt.analytics import tensorrt

    class A:
        pass

    found = {}

    def build(a, net):
        parts = list(a.model.nodes())
        found["key"] = tensorrt.version(a.model.root_node(), parts)
        net.no_graph = "only the version was asked for"

    from thirdparty.yanntnxt.analytics.nets import pair
    from thirdparty.yanntnxt.session import Registry, Session

    analytics = pair("tensorrt_version_probe", ["tensorrt"], "tensorrt", build)
    Session(Registry(list(analytics))).want(path, "mlmodel:graph")
    return found.get("key")


def load(path):
    with open(path, encoding="utf-8") as f:
        return json.load(f)


def save(path, data):
    text = json.dumps(data, indent=1, ensure_ascii=False) + "\n"
    with open(path + ".tmp", "w", encoding="utf-8") as f:
        f.write(text)
    os.replace(path + ".tmp", path)


def tag(n):
    return "%#06x" % n


def fail(message):
    print(message, file=sys.stderr)
    raise SystemExit(1)
