"""XGBoost models: JSON, UBJSON, the binary format of releases before 3.1, and text dumps.

See docs/formats/FORMAT-xgboost.md. Value layout of the root (result key ``xgboost``)::

    format: "json" | "ubjson" | "binary" | "bs64" | "text"
    document: Node                         # json, ubjson: a parse of the whole file
    param, objective, booster, gbtree_param, tree_info, weight_drop, weights, attributes     # binary
    trees: [{num_nodes, num_deleted, num_feature, size_leaf_vector, nodes_offset, stats_offset}]   # binary
    trees: [{nodes: [{id, ...}]}]          # text
    regions: [{kind, name, offset, length, evidence}]     # binary, bs64

Offsets are relative to the start of the file.
"""

from __future__ import annotations

from typing import Any, Optional, Type

import thirdparty.pparse.lib as pparse
from thirdparty.pparse.lib.identify import LoadPolicy, Match, ParserInfo, ProbeInput, Rank

from .state import Start, XgboostState, classify

MODULE = "thirdparty.pparse.lazy.xgboost"
LABELS = {
    "json": "XGBoost model (JSON)", "ubjson": "XGBoost model (UBJSON)", "binary": "XGBoost model (binary, before 3.1)",
    "bs64": "XGBoost model (base64)", "text": "XGBoost text dump",
}  # fmt: skip


def probe(sample: ProbeInput) -> Optional[Match]:
    head = bytes(sample.head)
    kind = classify(head)
    if kind is None:
        return None
    if kind == "json" and b'"gradient_booster"' not in head and b'"learner_model_param"' not in head:
        # {"learner": ...} alone is weak; the version closes the file.
        if b'"version"' not in (sample.tail or head)[-64:]:
            return None
    if kind == "binary" and head[:4] == b"binf" and classify(head[4:]) != "binary":
        return Match(Rank.MAGIC, "magic binf", LABELS[kind])
    reasons = dict(
        json="learner object", ubjson="first key learner or Config", binary="parameter block and objective", bs64="magic bs64",
        text="booster[0] and a node line",
    )  # fmt: skip
    return Match(Rank.MAGIC if kind == "bs64" else Rank.STRUCTURE, reasons[kind], LABELS[kind])


@pparse.parser_factory(MODULE)
def configure_pparser(**kwargs: Any) -> Type[pparse.Parser]:
    class Parser(pparse.Parser):
        def __init__(self, source: pparse.Extraction, id: str = "xgboost") -> None:
            super().__init__(source, id, XgboostState)

        @staticmethod
        def match_magic(cursor: pparse.Cursor) -> bool:
            return classify(bytes(cursor.peek(256))) not in (None, "json")

        @staticmethod
        def match_extension(fname: str) -> bool:
            return bool(fname) and fname.lower().endswith((".xgb", ".xgboost"))

        def make_root_node(self, parent: Optional[pparse.Node] = None) -> pparse.Node:
            return self.new_node(parent, reader=self.source().open(), value={}, state=Start)

    return Parser


def register(registry: pparse.TypeRegistry) -> None:
    registry.register_parser(
        MODULE,
        configure_pparser,
        ParserInfo(
            MODULE,
            probe=probe,
            label="XGBoost model",
            supersedes=("thirdparty.pparse.lazy.json", "thirdparty.pparse.lazy.ubjson"),
            default_load=LoadPolicy("depth", max_depth=64),
            expansion=120,
        ),
    )
    registry.register_type(XgboostState)
