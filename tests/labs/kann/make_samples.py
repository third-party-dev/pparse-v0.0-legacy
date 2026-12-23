"""A small KaNN graph built by ``flatc`` from JSON, and ``flatc``'s own decoding of any ``.kgraph``.

``python make_samples.py tests/data/kann``; ``python make_samples.py OUT FILE.kgraph`` writes only the oracle.
"""

import json
import subprocess
import sys
import tempfile
from pathlib import Path

SCHEMA = Path(__file__).parents[3] / "src/thirdparty/pparse/data/fbs/kann/schema.fbs"


def attr(name, kind, **value):
    return dict(name=name, type=kind, value=dict(type=kind, **value))


MODEL = dict(graph=[dict(
    arcs=[dict(name="x", type="subview", attributes=[attr("dim_0", "string[]", list_string=["0"])]),
          dict(name="h", type="subview"), dict(name="y", type="subview")],
    nodes=[
        dict(name="conv", type="ConvolutionCV2", inputs=["x"], outputs=["h"], relu=True,
             attributes=[attr("kernel size", "int[]", list_int=[1, 1]), attr("order", "int", value_int=0),
                         dict(name="tiles", type="attributes", attributes=[attr("c0", "string", value_string="1")])],
             params=[dict(name="weights", type="int8", shape=[2, 2, 1, 1],
                          value=dict(type="int8[]", list_int=[1, -2, 3, -4]),
                          scale=dict(type="float32", value_float=0.5), zero_point=dict(type="int8", value_int=0)),
                     dict(name="biases", type="int32", shape=[2])]),
        dict(name="out", type="Softmax", inputs=["h"], outputs=["y"]),
    ],
    inputs=[], outputs=["y"])])


def flatc_json(path: Path) -> dict:
    with tempfile.TemporaryDirectory() as work:
        subprocess.run(["flatc", "--strict-json", "--json", "--raw-binary", "-o", work, str(SCHEMA), "--", str(path)], check=True)
        return json.loads(next(Path(work).glob("*.json")).read_text())


def oracle(path: Path) -> dict:
    graphs = flatc_json(path)["graph"]
    return dict(
        nodes=[[n.get("name"), n.get("type")] for g in graphs for n in g.get("nodes", [])],
        params=[[f"{n.get('name')}/{p.get('name')}", p.get("type"), p.get("shape", [])]
                for g in graphs for n in g.get("nodes", []) for p in n.get("params", [])],
    )


if __name__ == "__main__":
    out = Path(sys.argv[1])
    if len(sys.argv) > 2:
        for name in sys.argv[2:]:
            (out / (Path(name).name + ".oracle.json")).write_text(json.dumps(oracle(Path(name))))
    else:
        with tempfile.TemporaryDirectory() as work:
            (Path(work) / "tiny.json").write_text(json.dumps(MODEL))
            subprocess.run(["flatc", "-b", "-o", str(out), str(SCHEMA), str(Path(work) / "tiny.json")], check=True)
        (out / "tiny.bin").replace(out / "tiny.kgraph") if (out / "tiny.bin").exists() else None
        (out / "tiny.kgraph.oracle.json").write_text(json.dumps(oracle(out / "tiny.kgraph")))
